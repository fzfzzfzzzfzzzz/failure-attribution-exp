"""Offline scoring only: paired actual P2 predictions and preserved P1 baseline."""
import collections
import csv
import hashlib
import json
import math
from pathlib import Path
import random
import shutil
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'src'),str(ROOT/'scripts')]
from fa_exp.io import read_json,read_jsonl,write_json,write_jsonl,sha256_file,digest
from fa_exp.eval.score import score_pair,summary
from p2_common import public_actor,body_hash,qwen_prompt


def interval(values):
    rng=random.Random(42);n=len(values)
    samples=sorted(sum(rng.choices(values,k=n))/n for _ in range(2000))
    return dict(point=sum(values)/n,low=samples[50],high=samples[1950],resamples=2000,seed=42)


def paired(a,b):
    assert [r['trace_id'] for r in a]==[r['trace_id'] for r in b]
    result={}
    for axis in ['agent','step','joint']:
        key=axis+'_correct'
        gain=sum(not x[key] and y[key] for x,y in zip(a,b));loss=sum(x[key] and not y[key] for x,y in zip(a,b))
        n=gain+loss
        p=min(1.,2*sum(math.comb(n,k) for k in range(min(gain,loss)+1))/(2**n)) if n else 1.
        result[axis]=dict(**interval([int(y[key])-int(x[key]) for x,y in zip(a,b)]),
            qwen_only_correct=gain,kev_only_correct=loss,mcnemar_exact_two_sided_p=p)
    return result


def score_directory(method,traces,labels,ids):
    out=ROOT/f'results/p2_{method}_ww_locked';original=list(read_jsonl(out/'predictions.jsonl'))
    assert len(original)==184 and len({r['trace_id'] for r in original})==184
    by={r['trace_id']:r for r in original};rows=[];raw=[]
    for trace_id in ids:
        pred=by[trace_id];label=labels[trace_id]
        normalized={**label,'gold_agent_ids':[public_actor(a) for a in label['gold_agent_ids']]}
        rows.append(dict(**pred,**score_pair(pred,normalized),gold_agent_ids=normalized['gold_agent_ids'],gold_step_ids=label['gold_step_ids'],subset=traces[trace_id]['subset']))
        raw.append(dict(**pred,**score_pair({**pred,'pred_agent_id':pred.get('raw_actor_label')},label),subset=traces[trace_id]['subset']))
    groups={s:summary([r for r in rows if r['subset']==s]) for s in sorted({r['subset'] for r in rows})}
    metrics=dict(status='completed_actual_inference',scoring_scope='preregistered_public_sender_identity',
        total=184,attempted=184,overall=summary(rows),by_subset=groups,
        subset_macro={a+'_accuracy':sum(g[a+'_accuracy'] for g in groups.values())/len(groups) for a in ['agent','step','joint']},
        ci95={a:interval([int(r[a+'_correct']) for r in rows]) for a in ['agent','step','joint']},
        by_length={k:summary([r for r in rows if r['length_bucket']==k]) for k in sorted({r['length_bucket'] for r in rows})},
        model_compute_seconds=sum(r['model_wall_ms'] for r in rows)/1000,
        peak_reserved_mib=max(r['peak_reserved_mib'] for r in rows),
        generated_tokens_total=sum(r.get('generated_tokens') or 0 for r in rows) if method=='qwen' else None)
    write_jsonl(out/'scored_predictions.jsonl',rows);write_json(out/'metrics.json',metrics)
    write_json(out/'metrics_raw_roles.json',dict(overall=summary(raw),by_subset={s:summary([r for r in raw if r['subset']==s]) for s in groups}))
    fields=['trace_id','subset','pred_agent_id','raw_actor_label','pred_step_id','gold_agent_ids','gold_step_ids','agent_correct','step_correct','joint_correct','error']
    with (out/'cases_top_errors.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields,extrasaction='ignore');w.writeheader();w.writerows(r for r in rows if not r['joint_correct'])
    fields=['trace_id','valid_output','latency_ms','common_preprocess_ms','model_wall_ms','input_tokens','full_input_tokens','generated_tokens','peak_vram_mb','peak_reserved_mib','truncated','length_bucket','error']
    with (out/'runtime.csv').open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields,extrasaction='ignore');w.writeheader();w.writerows(rows)
    shutil.copy2(ROOT/'configs/p2_qwen.yaml',out/'config.yaml')
    (out/'prompt_template.txt').write_text('P1 v3 public state + original decisive-step instruction + all candidate ID:description lines. Qwen official chat template enable_thinking=False; finite JSON candidate trie. No public evidence dropped or rewritten.\n',encoding='utf-8')
    return rows,metrics


def main():
    status=read_json(ROOT/'results/p2_pipeline_status.json');assert status['status']=='completed_actual_inference'
    freeze=read_json(ROOT/'data/splits/p2_protocol_freeze.json');ids=freeze['groups']['ww_locked']
    traces={t['trace_id']:t for t in read_jsonl(ROOT/'data/processed/traces.jsonl')}
    labels={t['trace_id']:t for t in read_jsonl(ROOT/'data/private_labels/labels.jsonl')}
    assert sha256_file(ROOT/'data/private_labels/labels.jsonl')==sha256_file(ROOT/'data/private_labels/canonical-v1_labels.jsonl')
    scored={};metrics={}
    for method in ['kev','qwen']:scored[method],metrics[method]=score_directory(method,traces,labels,ids)
    for k,q in zip(scored['kev'],scored['qwen']):
        assert k['public_request_sha256']==q['public_request_sha256'] and k['state_sha256']==q['state_sha256']
        assert k['candidate_order']==q['candidate_order'] and k['truncation']==q['truncation']
        historical=read_json(ROOT/'results/p1_ww_locked_v3/requests'/f"{k['trace_id']}-1.json")
        assert body_hash(historical)==k['public_request_sha256']
    comparison=ROOT/'results/p2_comparison';comparison.mkdir(exist_ok=True)
    result=dict(status='completed_actual_p2',protocol_hash=digest(freeze),host='lab158',gpu=0,model_metrics=metrics,
        paired_qwen_minus_kev=paired(scored['kev'],scored['qwen']),
        p1_historical=read_json(ROOT/'results/p1_kev_zeroshot_final/metrics.json'),
        matched_kev_step_changes_from_historical=[],fine_tuning=False,p3_p5_executed=False)
    old={r['trace_id']:r for r in read_jsonl(ROOT/'results/p1_ww_locked_v3/predictions.jsonl')}
    result['matched_kev_step_changes_from_historical']=[r['trace_id'] for r in scored['kev'] if r['pred_step_id']!=old[r['trace_id']]['pred_step_id']]
    write_json(comparison/'comparison.json',result)
    fields=['method','subset','n','valid','agent_accuracy','step_accuracy','joint_accuracy','latency_p50_ms','latency_p95_ms','model_compute_seconds','peak_allocated_mib','peak_reserved_mib']
    with (comparison/'metrics.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader()
        for method,m in metrics.items():
            for name,g in [('overall',m['overall']),*m['by_subset'].items()]:
                w.writerow(dict(method=method,subset=name,**{k:g[k] for k in ['n','valid','agent_accuracy','step_accuracy','joint_accuracy']},
                    latency_p50_ms=g['latency_ms']['p50'],latency_p95_ms=g['latency_ms']['p95'],
                    model_compute_seconds=sum(r['model_wall_ms'] for r in scored[method] if name=='overall' or r['subset']==name)/1000,
                    peak_allocated_mib=g['peak_vram_mb'],peak_reserved_mib=max(r['peak_reserved_mib'] for r in scored[method] if name=='overall' or r['subset']==name)))
    cases=[];casegroups=collections.Counter()
    for k,q in zip(scored['kev'],scored['qwen']):
        kind='both_correct' if k['joint_correct'] and q['joint_correct'] else 'qwen_only_correct' if q['joint_correct'] else 'kev_only_correct' if k['joint_correct'] else 'both_wrong'
        casegroups[kind]+=1
        trace=traces[k['trace_id']];by={s['step_id']:s for s in trace['steps']}
        relevant=set(q['gold_step_ids'])|{q['pred_step_id'],k['pred_step_id']}
        cases.append(dict(trace_id=k['trace_id'],category=kind,subset=trace['subset'],task_query=trace['task_query'],
            kev_step=k['pred_step_id'],qwen_step=q['pred_step_id'],gold_steps=q['gold_step_ids'],gold_agents=q['gold_agent_ids'],
            length_bucket=q['length_bucket'],selected_steps=[by[i] for i in by if i in relevant],terminal_step=trace['steps'][-1]))
    write_json(comparison/'case_groups.json',dict(casegroups));write_jsonl(comparison/'case_review.jsonl',cases)
    with (comparison/'paired_predictions.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=['trace_id','category','subset','kev_step','qwen_step','gold_steps','gold_agents','length_bucket'],extrasaction='ignore')
        w.writeheader();w.writerows(cases)
    print(json.dumps(dict(metrics={k:m['overall'] for k,m in metrics.items()},paired=result['paired_qwen_minus_kev'],casegroups=dict(casegroups)),ensure_ascii=False,indent=2))


if __name__=='__main__':main()
