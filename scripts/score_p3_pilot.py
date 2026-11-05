"""Offline dev-only scoring, paired uncertainty and actual pilot acceptance."""
import collections
import csv
import json
from pathlib import Path
import random
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'src'),str(ROOT/'scripts')]
from fa_exp.io import read_json,read_jsonl,write_json,write_jsonl,sha256_file,digest
from fa_exp.eval.score import score_pair,summary
from p2_common import public_actor,body_hash
from p3_common import p3_source_hash

ARMS=['zs_merged_reference','zs_unmerged_matched','pilot_ft_unmerged']


def paired_interval(base,ft,groups,cluster=False):
    result={};ids=list(base);unique=sorted(set(groups[i] for i in ids))
    members={g:[i for i in ids if groups[i]==g] for g in unique}
    for axis in ['agent','step','joint']:
        rng=random.Random(42);delta={i:int(ft[i][axis+'_correct'])-int(base[i][axis+'_correct']) for i in ids};draws=[]
        for _ in range(2000):
            selected=[i for g in rng.choices(unique,k=len(unique)) for i in members[g]] if cluster else rng.choices(ids,k=len(ids))
            draws.append(sum(delta[i] for i in selected)/len(selected))
        draws.sort();result[axis]=dict(delta=sum(delta.values())/len(ids),low=draws[50],high=draws[1950],seed=42,resamples=2000)
    return result


def main():
    out=ROOT/'results/p3_pilot';freeze=read_json(ROOT/'data/splits/p3_pilot_freeze.json');ids=freeze['dev_ids']
    assert read_json(out/'status.json')['status']=='completed_actual_small_pilot'
    assert p3_source_hash()==freeze['p3_source_hash']
    assert read_json(out/'native_contract.json')['freeze_hash']==digest(freeze)
    assert sha256_file(ROOT/'data/splits/frozen_manifest.json')==freeze['original_frozen_manifest_sha256']
    original=read_json(ROOT/'data/splits/frozen_manifest.json')
    public=list(read_jsonl(ROOT/'data/processed/traces.jsonl'));assert digest(public)==original['public_hash']
    for entry in original['ww_files']:assert sha256_file(ROOT/entry['path'])==entry['sha256']
    assert digest({p.relative_to(ROOT/'src').as_posix():sha256_file(p) for p in sorted((ROOT/'src/fa_exp').rglob('*.py'))})==freeze['p1_source_hash']
    for historical_manifest in ['results/delivery_files.json','results/p2_delivery_files.json']:
        for entry in read_json(ROOT/historical_manifest)['files']:
            if entry['path'].endswith('/predictions.jsonl'):assert sha256_file(ROOT/entry['path'])==entry['sha256']
    labelpath=ROOT/'data/private_labels/p3_pilot/dev_labels.jsonl'
    assert sha256_file(labelpath)==freeze['dev_labels_sha256']
    labels={r['trace_id']:r for r in read_jsonl(labelpath)};assert set(labels)==set(ids)
    traces={r['trace_id']:r for r in public if r['trace_id'] in set(ids)}
    groups={r['trace_id']:r['group_id'] for r in read_jsonl(ROOT/'data/splits/groups.jsonl') if r['trace_id'] in set(ids)}
    audits=list(read_jsonl(out/'input_audit.jsonl'));assert digest(audits)==freeze['input_audit_hash']
    audit={r['trace_id']:r for r in audits if r['split']=='dev'}
    scored={};metrics={}
    for arm in ARMS:
        rows=list(read_jsonl(out/arm/'predictions.jsonl'));assert [r['trace_id'] for r in rows]==ids
        assert all(r['valid_output'] and not r['error'] for r in rows)
        assert read_json(out/arm/'run_manifest.json')['protocol_hash']==digest(freeze)
        metadata=read_json(out/arm/'service_metadata.json')['models'][0]
        assert metadata['temperature']==1.0 and metadata['dtype']=='bfloat16' and not metadata['truncate_states']
        for r in rows:
            label=labels[r['trace_id']];normalized={**label,'gold_agent_ids':[public_actor(a) for a in label['gold_agent_ids']]}
            r.update(score_pair(r,normalized),gold_agent_ids=normalized['gold_agent_ids'],gold_step_ids=label['gold_step_ids'],
                subset=traces[r['trace_id']]['subset'],truncated=audit[r['trace_id']]['truncated'],group_id=groups[r['trace_id']])
        scored[arm]={r['trace_id']:r for r in rows}
        by_subset={f:summary([r for r in rows if r['subset']==f]) for f in sorted({r['subset'] for r in rows})}
        metrics[arm]=dict(overall=summary(rows),by_subset=by_subset,
            subset_macro={a:sum(m[a+'_accuracy'] for m in by_subset.values())/len(by_subset) for a in ['agent','step','joint']},
            by_length={str(v):summary([r for r in rows if r['truncated']==v]) for v in [False,True]},
            peak_reserved_mib=max(r['peak_reserved_mib'] for r in rows))
        metrics[arm]['selected_position']=dict(
            first_candidate_n=sum(r['pred_step_id']==r['candidate_order'][0] for r in rows),
            last_candidate_n=sum(r['pred_step_id']==r['candidate_order'][-1] for r in rows),
            by_framework={f:dict(first_candidate_n=sum(r['pred_step_id']==r['candidate_order'][0] for r in rows if r['subset']==f),
                last_candidate_n=sum(r['pred_step_id']==r['candidate_order'][-1] for r in rows if r['subset']==f)) for f in by_subset})
        write_jsonl(out/arm/'scored_predictions.jsonl',rows)
        write_json(out/arm/'metrics.json',metrics[arm])
        with (out/arm/'errors.csv').open('w',encoding='utf-8-sig',newline='') as stream:
            fields=['trace_id','subset','pred_agent_id','pred_step_id','gold_agent_ids','gold_step_ids','agent_correct','step_correct','joint_correct','truncated']
            writer=csv.DictWriter(stream,fieldnames=fields,extrasaction='ignore');writer.writeheader();writer.writerows(r for r in rows if not r['joint_correct'])
    base=scored[ARMS[1]];ft=scored[ARMS[2]];pairs=[]
    for i in ids:
        reference=scored[ARMS[0]][i]
        request=read_json(ROOT/f'data/processed/p3_pilot/dev/{i}.json')
        assert digest(request)==audit[i]['prompt_hash'] and body_hash(request)==reference['public_request_sha256']
        assert len({scored[a][i]['public_request_sha256'] for a in ARMS})==1
        assert all(scored[a][i]['candidate_order']==reference['candidate_order'] and scored[a][i]['input_tokens']==reference['input_tokens'] for a in ARMS)
        for a in ARMS:
            identity=scored[a][i]['response']['provenance']['checkpoint_identity']
            assert identity['merge']==(a==ARMS[0]) and identity['temperature']==1.
        assert digest(base[i]['response']['provenance']['kernel_environment'])==digest(ft[i]['response']['provenance']['kernel_environment'])
        pairs.append(dict(trace_id=i,subset=ft[i]['subset'],group_id=groups[i],baseline_correct=base[i]['joint_correct'],ft_correct=ft[i]['joint_correct'],
            transition='improved' if ft[i]['joint_correct'] and not base[i]['joint_correct'] else 'regressed' if base[i]['joint_correct'] and not ft[i]['joint_correct'] else 'both_correct' if ft[i]['joint_correct'] else 'both_wrong'))
    write_jsonl(out/'paired_dev_cases.jsonl',pairs)
    init=ROOT/'.cache/huggingface/hub/models--jaredpalmer--kev-4b/snapshots/6cfce5c2fa4b4bd64026336ab649c5ca78857d52'
    # Original artifacts are also available in the local delivery; remote cache check is mandatory there.
    if init.exists():
        assert sha256_file(init/'adapter_model.safetensors')=='90e817356246e7f18bfa7ca3d31794cd4fbeb3332a66a84cb51d9ceae925f2b2'
        assert sha256_file(init/'head.pt')=='dd633435998ecc751ac538717a3742e32149500fabf7d7276287dbf0693f347c'
    train={k:read_json(out/f'{k}_training.json') for k in ['smoke','pilot']}
    for kind,n in [('smoke',8),('pilot',128)]:
        assert train[kind]['status']=='completed_actual_native_training' and train[kind]['records_seen']==n
        assert train[kind]['isolation'].startswith('landlock_abi_')
        assert train[kind]['adapter_sha256']!='90e817356246e7f18bfa7ca3d31794cd4fbeb3332a66a84cb51d9ceae925f2b2'
        for filename in ['adapter_model.safetensors','head.pt']:
            path=ROOT/f'runs/p3_pilot_v1_{kind}'/filename
            if not path.exists():path=out/f'checkpoints/{kind}'/filename
            assert sha256_file(path)==train[kind]['adapter_sha256' if filename.startswith('adapter') else 'head_sha256']
    for a in ARMS:
        for r in scored[a].values():
            identity=r['response']['provenance']['checkpoint_identity']
            assert identity['adapter_sha256']==(train['pilot']['adapter_sha256'] if a==ARMS[2] else '90e817356246e7f18bfa7ca3d31794cd4fbeb3332a66a84cb51d9ceae925f2b2')
            assert identity['head_sha256']==(train['pilot']['head_sha256'] if a==ARMS[2] else 'dd633435998ecc751ac538717a3742e32149500fabf7d7276287dbf0693f347c')
            assert r['response']['provenance']['kernel_environment']['isolation'].startswith('landlock_abi_')
    gpu=read_json(ROOT/'results/environment/p3_gpu_after.json');assert not gpu['own_live_children']
    result=dict(status='completed_actual_dev_only_pilot',dev_records=140,dev_task_groups=len(set(groups.values())),metrics=metrics,
        ft_minus_matched_zs_trace_bootstrap=paired_interval(base,ft,groups),ft_minus_matched_zs_group_bootstrap=paired_interval(base,ft,groups,True),
        paired_joint_transitions=dict(collections.Counter(r['transition'] for r in pairs)),training=train,
        merge_path_step_disagreements=sum(scored[ARMS[0]][i]['pred_step_id']!=base[i]['pred_step_id'] for i in ids),
        code_hash=freeze['p3_source_hash'],protocol_hash=digest(freeze),formal_p3_completed=False,independent_test_evaluated=False,
        training_labels_used_only_as_loss_targets=True,own_model_processes_released=True)
    write_json(out/'comparison.json',result)
    with (out/'metrics.csv').open('w',encoding='utf-8-sig',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=['arm','n','agent_accuracy','step_accuracy','joint_accuracy','latency_p50_ms','latency_p95_ms','peak_allocated_mib','peak_reserved_mib'])
        writer.writeheader()
        for arm in ARMS:
            m=metrics[arm];s=m['overall'];writer.writerow(dict(arm=arm,n=s['n'],agent_accuracy=s['agent_accuracy'],step_accuracy=s['step_accuracy'],
                joint_accuracy=s['joint_accuracy'],latency_p50_ms=s['latency_ms']['p50'],latency_p95_ms=s['latency_ms']['p95'],
                peak_allocated_mib=s['peak_vram_mb'],peak_reserved_mib=m['peak_reserved_mib']))
    write_json(out/'acceptance.json',dict(status='passed_actual_small_pilot_acceptance',actual_training_records=[8,128],actual_dev_predictions=420,
        same_public_requests_and_candidate_order_and_token_budget=True,labels_absent_from_model_input=True,
        original_checkpoint_unchanged=True,historical_p1_p2_predictions_unchanged=True,original_public_data_and_who_files_unchanged=True,
        own_model_processes_released=True,formal_p3_completed=False,heldout_predictions=0,p4_p5_executed=False))
    print(json.dumps({k:v for k,v in result.items() if k not in ['metrics','training']},ensure_ascii=False,indent=2))


if __name__=='__main__':main()
