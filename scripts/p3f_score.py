"""Dev-only selection, then separately gated, offline held-out reporting."""
import argparse
import collections
import csv
import json
from pathlib import Path
import random
import statistics
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'src'),str(ROOT/'scripts')]
from p3f_common import frozen,OUT,PRIVATE,PUBLIC,INIT,run_tag,checkpoint,heldout_gate
from fa_exp.io import read_json,read_jsonl,write_json,write_jsonl,sha256_file,digest
from fa_exp.eval.score import score_pair,summary
from p2_common import public_actor,body_hash
from prepare_p3_pilot import selected_labels

AXES=['agent','step','joint']


def choose_learning_rate(scores,learning_rates):
    return max(learning_rates,key=lambda x:(scores[str(x)]['mean_macro_joint'],scores[str(x)]['mean_micro_joint'],-x))


def score_rows(tag,split,labels,f):
    dest=OUT/'evaluation'/tag/split;rows=list(read_jsonl(dest/'predictions.jsonl'));ids=f['splits'][split]
    assert [r['trace_id'] for r in rows]==ids
    assert read_json(dest/'completed.json')['attempted']==len(ids)
    assert read_json(dest/'run_manifest.json')['protocol_hash']==digest(f)
    audit={r['trace_id']:r for r in read_jsonl(OUT/'input_audit.jsonl') if r['split']==split}
    for row in rows:
        i=row['trace_id'];label=labels[i];label={**label,'gold_agent_ids':[public_actor(x) for x in label['gold_agent_ids']]}
        req=read_json(PUBLIC/split/f'{i}.json');assert row['public_request_sha256']==audit[i]['request_sha256']==body_hash(req)
        assert row['candidate_order']==audit[i]['candidate_order']
        if row['valid_output']:
            prov=row['response']['provenance'];identity=prov['checkpoint_identity']
            assert identity['protocol_hash']==digest(f) and identity['tag']==tag
            assert row['input_tokens']==audit[i]['input_tokens'] and identity['temperature']==1 and not identity['merge']
            trained=read_json(OUT/'training'/tag/'completed.json') if tag!='zs_unmerged' else dict(adapter_sha256=sha256_file(INIT/'adapter_model.safetensors'),head_sha256=sha256_file(INIT/'head.pt'))
            assert all(identity[k]==trained[k] for k in ['adapter_sha256','head_sha256'])
        row.update(score_pair(row,label),subset=audit[i]['subset'],group_id=audit[i]['group_id'],truncated=audit[i]['truncated'],
            gold_agent_ids=label['gold_agent_ids'],gold_step_ids=label['gold_step_ids'])
    by_subset={s:summary([r for r in rows if r['subset']==s]) for s in sorted({r['subset'] for r in rows})}
    result=dict(overall=summary(rows),by_subset=by_subset,framework_macro={a:statistics.mean(m[a+'_accuracy'] for m in by_subset.values()) for a in AXES},
        by_length={str(v):summary([r for r in rows if r['truncated']==v]) for v in [False,True]},
        peak_reserved_mib=max((r.get('peak_reserved_mib',0) for r in rows),default=0))
    write_jsonl(dest/'scored_predictions.jsonl',rows);write_json(dest/'metrics.json',result)
    with (dest/'errors.csv').open('w',encoding='utf-8-sig',newline='') as stream:
        fields=['trace_id','subset','pred_agent_id','pred_step_id','gold_agent_ids','gold_step_ids','agent_correct','step_correct','joint_correct','error']
        w=csv.DictWriter(stream,fieldnames=fields,extrasaction='ignore');w.writeheader();w.writerows(r for r in rows if not r['joint_correct'])
    return result,rows


def select():
    f=frozen();cfg=f['config'];assert not (OUT/'heldout_gate.json').exists() and not (OUT/'selection.json').exists()
    assert sha256_file(PRIVATE/'dev_labels.jsonl')==f['dev_labels_sha256']
    labels={r['trace_id']:r for r in read_jsonl(PRIVATE/'dev_labels.jsonl')};assert set(labels)==set(f['splits']['dev'])
    scores={};all_metrics={}
    for lr in cfg['learning_rates']:
        metrics=[]
        for seed in cfg['seeds']:
            tag=run_tag(lr,seed);trained=read_json(OUT/'training'/tag/'completed.json')
            assert trained['records_seen']==1181 and trained['optimizer_steps']==148
            m,_=score_rows(tag,'dev',labels,f);metrics.append(m);all_metrics[tag]=m
        scores[str(lr)]=dict(mean_macro_joint=statistics.mean(m['framework_macro']['joint'] for m in metrics),
            mean_micro_joint=statistics.mean(m['overall']['joint_accuracy'] for m in metrics))
    lr=choose_learning_rate(scores,cfg['learning_rates'])
    tags=[run_tag(lr,s) for s in cfg['seeds']]
    selection=dict(status='selected_only_on_dev_before_heldout',selected_lr=lr,selected_tags=tags,seeds=cfg['seeds'],
        rule=cfg['selection'],tie_break=cfg['selection_tie_break'],dev_scores=scores,protocol_hash=digest(f),
        checkpoints={t:{k:read_json(OUT/'training'/t/'completed.json')[k] for k in ['adapter_sha256','head_sha256']} for t in tags},
        heldout_labels_read=False,heldout_predictions_used=False,seed_selection=False)
    write_json(OUT/'dev_comparison.json',all_metrics);write_json(OUT/'selection.json',selection)
    write_json(OUT/'heldout_gate.json',dict(protocol_hash=digest(f),selection_sha256=sha256_file(OUT/'selection.json'),
        dev_scores_sha256=sha256_file(OUT/'dev_comparison.json'),selected_tags=tags,heldout_predictions_before_gate=0))
    print(json.dumps(selection,indent=2))


def paired(base,others,cluster=False):
    ids=list(base);groups=collections.defaultdict(list)
    for i in ids:groups[base[i]['group_id']].append(i)
    keys=sorted(groups);result={}
    for axis in AXES:
        vals={i:statistics.mean(int(model[i][axis+'_correct']) for model in others)-int(base[i][axis+'_correct']) for i in ids}
        rng=random.Random(42);draws=[]
        for _ in range(2000):
            sample=[i for g in rng.choices(keys,k=len(keys)) for i in groups[g]] if cluster else rng.choices(ids,k=len(ids))
            draws.append(statistics.mean(vals[i] for i in sample))
        draws.sort();result[axis]=dict(delta=statistics.mean(vals.values()),low=draws[50],high=draws[1950],resamples=2000,seed=42,
            conditional_on_observed_three_training_seeds=True)
    return result


def final():
    f=frozen();c=f['config'];selected=heldout_gate('zs_unmerged');tags=['zs_unmerged',*selected['selected_tags']]
    assert not read_json(OUT/'resource_after_models.json')['own_live_children']
    assert sha256_file(ROOT/'data/splits/frozen_manifest.json')==f['original_manifest_sha256']
    original=read_json(ROOT/'data/splits/frozen_manifest.json')
    assert digest(list(read_jsonl(ROOT/'data/processed/traces.jsonl')))==original['public_hash']
    for entry in original['ww_files']:assert sha256_file(ROOT/entry['path'])==entry['sha256']
    for name in ['results/delivery_files.json','results/p2_delivery_files.json']:
        for entry in read_json(ROOT/name)['files']:
            if entry['path'].endswith('/predictions.jsonl'):assert sha256_file(ROOT/entry['path'])==entry['sha256']
    # This gate precedes decoding any held-out label row.
    for tag in tags:
        for split in c['test_splits']:
            dest=OUT/'evaluation'/tag/split
            assert read_json(dest/'completed.json')['attempted']==len(f['splits'][split])
            assert len(list(read_jsonl(dest/'predictions.jsonl')))==len(f['splits'][split])
    wanted=set(sum([f['splits'][s] for s in c['test_splits']],[]));labels=selected_labels(wanted)
    output=OUT/'final';output.mkdir(exist_ok=True);results={};cases=[]
    traces={r['trace_id']:r for r in read_jsonl(ROOT/'data/processed/traces.jsonl') if r['trace_id'] in wanted}
    for split in c['test_splits']:
        per_tag={};scored={}
        for tag in tags:per_tag[tag],rows=score_rows(tag,split,labels,f);scored[tag]={r['trace_id']:r for r in rows}
        base=scored['zs_unmerged'];ft=[scored[t] for t in tags[1:]]
        for i in f['splits'][split]:
            assert len({scored[t][i]['public_request_sha256'] for t in tags})==1
            kernels=[scored[t][i]['response']['provenance']['kernel_environment'] for t in tags if scored[t][i]['valid_output']]
            assert len({digest(k) for k in kernels})<=1
        aggregate={axis:dict(mean=statistics.mean(per_tag[t]['overall'][axis+'_accuracy'] for t in tags[1:]),
            std=statistics.stdev(per_tag[t]['overall'][axis+'_accuracy'] for t in tags[1:])) for axis in AXES}
        transition={}
        for tag in tags[1:]:
            counts=collections.Counter()
            for i in f['splits'][split]:
                b=base[i]['joint_correct'];v=scored[tag][i]['joint_correct']
                kind='improved' if v and not b else 'regressed' if b and not v else 'both_correct' if v else 'both_wrong'
                counts[kind]+=1
                cases.append(dict(trace_id=i,split=split,tag=tag,transition=kind,baseline_step=base[i]['pred_step_id'],ft_step=scored[tag][i]['pred_step_id'],
                    gold_agent_ids=labels[i]['gold_agent_ids'],gold_step_ids=labels[i]['gold_step_ids']))
            transition[tag]=dict(counts)
        results[split]=dict(n=len(base),task_groups=len({r['group_id'] for r in base.values()}),per_run=per_tag,ft_mean_std=aggregate,
            mean_seed_ft_minus_zs_trace_ci=paired(base,ft),mean_seed_ft_minus_zs_group_ci=paired(base,ft,True),paired_joint_transitions=transition)
    write_json(output/'metrics.json',dict(status='completed_actual_formal_p3',selected_lr=selected['selected_lr'],selected_tags=tags[1:],
        splits=results,protocol_hash=digest(f),test_labels_used_only_for_final_offline_scoring=True,p4_p5_executed=False))
    write_jsonl(output/'paired_cases.jsonl',cases)
    with (output/'metrics.csv').open('w',encoding='utf-8-sig',newline='') as stream:
        fields=['split','tag','n','agent_accuracy','step_accuracy','joint_accuracy','p50_ms','p95_ms','peak_allocated_mib','peak_reserved_mib']
        writer=csv.DictWriter(stream,fieldnames=fields);writer.writeheader()
        for split,result in results.items():
            for tag,m in result['per_run'].items():
                s=m['overall'];writer.writerow(dict(split=split,tag=tag,n=s['n'],**{a+'_accuracy':s[a+'_accuracy'] for a in AXES},
                    p50_ms=s['latency_ms']['p50'],p95_ms=s['latency_ms']['p95'],peak_allocated_mib=s['peak_vram_mb'],peak_reserved_mib=m['peak_reserved_mib']))
    lines=['# P3 正式多随机种子实验实际结果','',f"Status: completed_actual_formal_p3. 训练 1181条 × 6 runs；1 epoch，seed42/43/44。",'',
        f"仅依 dev 四框架 macro Joint 的三种子均值选择 lr={selected['selected_lr']}，保留该档全部3个种子，无最佳种子挑选。",
        'Prompt v3、全部候选、8192输入预算与压缩不变；相同 BF16 unmerged 原生 System One 对照。T=1，未拟合温度。','',
        '|测试划分|N|ZS Agent/Step/Joint|FT三种子均值±样本标准差 Agent/Step/Joint|','|---|---:|---:|---:|']
    for split,r in results.items():
        b=r['per_run']['zs_unmerged']['overall'];a=r['ft_mean_std']
        lines.append(f"|{split}|{r['n']}|"+' / '.join(f"{b[x+'_accuracy']:.2%}" for x in AXES)+'|'+' / '.join(f"{a[x]['mean']:.2%}±{a[x]['std']:.2%}" for x in AXES)+'|')
    lines+=['','Bootstrap：配对trace及任务组各2000次，seed42；固定观察到的3个训练种子，种子方差另外报告。',
        'Pro框架宏平均、Who手工/算法子集、长轨迹桶、每个种子的完整指标见 final/metrics.json 与各 evaluation 目录。',
        '无效输出计入分母。没有改测试集、依据测试挑checkpoint或输入标准答案。缺失原始成功轨迹ID的语义重叠风险仍保留。','',
        '## 训练成本','', '|Run|秒|峰值allocated/reserved MiB|','|---|---:|---:|']
    for lr in c['learning_rates']:
        for seed in c['seeds']:
            t=run_tag(lr,seed);r=read_json(OUT/'training'/t/'completed.json');lines.append(f"|{t}|{r['total_wall_seconds']:.2f}|{r['peak_allocated_mib']:.1f}/{r['peak_reserved_mib']:.1f}|")
    lines+=['','## 推理成本','', '|划分 / Run|p50/p95秒|峰值allocated/reserved MiB|','|---|---:|---:|']
    for split,r in results.items():
        for tag,m in r['per_run'].items():
            s=m['overall'];lines.append(f"|{split} / {tag}|{s['latency_ms']['p50']/1000:.3f}/{s['latency_ms']['p95']/1000:.3f}|{s['peak_vram_mb']}/{m['peak_reserved_mib']}|")
    for split,r in results.items():
        delta=r['mean_seed_ft_minus_zs_group_ci']['joint']
        lines+=['',f"{split}：Joint差 {delta['delta']*100:+.2f}pp，任务组配对95%CI [{delta['low']*100:+.2f},{delta['high']*100:+.2f}]pp。"]
    lines+=['','只有独立Pro-test提高而框架留出/原版没有提高时，应报告数据口径差异或过拟合；不能宣称泛化成功。',
        '单卡顺序测量，其他卡作业保持原样；共享主机负载可能影响小幅延迟差。','',
        'P4/P5 未运行。历史 P1/P2 的 merged 路径结果保留，不与本轮 unmerged 路径混为训练收益。']
    (ROOT/'reports/P3_FORMAL.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    text=['# P3 正式测试配对案例','', '以下是全部标签已隔离后的离线摘录，不是模型生成解释或反事实修复证明。']
    for split in c['test_splits']:
        for kind in ['improved','regressed','both_wrong']:
            selected_cases=[r for r in cases if r['split']==split and r['transition']==kind][:3]
            text+=['',f'## {split} / {kind}','']
            if not selected_cases:text+=['没有该类实际案例。']
            for row in selected_cases:
                i=row['trace_id'];tr=traces[i];text+=[f"### {i} / {row['tag']}",'',tr['task_query'][:450].replace('\n',' '),'',
                    f"ZS={row['baseline_step']}, FT={row['ft_step']}, gold Agent={row['gold_agent_ids']}, Step={row['gold_step_ids']}",'']
                keep={row['baseline_step'],row['ft_step'],*row['gold_step_ids'],tr['steps'][-1]['step_id']}
                for s in tr['steps']:
                    if s['step_id'] in keep:text+=[f"- {s['step_id']} / {s['agent_id']}: {s['content'][:600].replace(chr(10),' ')}"]
    (ROOT/'reports/P3_FORMAL_FAILURE_CASES.md').write_text('\n'.join(text)+'\n',encoding='utf-8')
    # Keep existing progress history; append the actually completed stage.
    progress=ROOT/'reports/PROGRESS.md'
    with progress.open('a',encoding='utf-8') as stream:stream.write('\n\n## 正式 P3 已实际完成\n\n六次1181条训练、dev-only选学习率及选中档三种子的独立测试已完成。详见 P3_FORMAL.md；P4/P5 未运行。\n')
    print(json.dumps(dict(status='completed_actual_formal_p3',selected_lr=selected['selected_lr'],splits={s:r['ft_mean_std'] for s,r in results.items()}),indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['select','final']);a=p.parse_args();select() if a.mode=='select' else final()
