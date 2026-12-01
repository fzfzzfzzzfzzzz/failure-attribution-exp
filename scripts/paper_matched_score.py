"""Seal actual native choices before scoring against the 140 known development labels."""
from collections import Counter
from statistics import mean

import numpy as np
from paper_blade_control import TARGET, completed
from paper_structure_control import TARGET as CONTROLS, paired
from p3f_common import ROOT
from fa_exp.io import read_json, read_jsonl, sha256_file, write_json, write_jsonl
from p5_transport_calibrate import DEST, evaluate
from p5_union_pilot import choose_review
from prepare_p3_pilot import selected_labels


def cost(rows):
    elapsed=[r['latency_ms'] for r in rows]
    return dict(requests=len(rows),input_tokens=sum(r['response']['usage']['input_tokens'] for r in rows),
                mean_ms=float(np.mean(elapsed)) if rows else None,p95_ms=float(np.percentile(elapsed,95)) if rows else None,
                peak_allocated_mib=max((r['response']['measurement']['peak_vram_mb'] for r in rows),default=None),
                peak_reserved_mib=max((r['response']['measurement']['peak_reserved_mb'] for r in rows),default=None))


def main():
    sources=dict(native_zs=('stock_complete','native_zs'),audit=('contract_run','contract_audit'),
                 path=('matched_run','matched_path'),diagnosis=('diagnosis_run','diagnosis'))
    outputs={m:completed(directory,plan) for m,(directory,plan) in sources.items()
             if read_json(TARGET/(plan+'.json'))['cases']}
    indexed={m:{r['trace_id']:r for r in rows} for m,rows in outputs.items()}
    features=list(read_jsonl(DEST/'features/dev_features.jsonl'))
    current={r['trace_id']:r['decisions'] for r in read_jsonl(CONTROLS/'predictions.jsonl')}
    flags=read_json(TARGET/'findings.json')
    sealed=[]
    for r in features:
        tid=r['trace_id']
        base=r['base_answer']['choice']
        def verdict(row):
            return row['response']['answers']['decisive_step']
        p,d=base,base
        path_ms=audit_ms=diagnosis_ms=0.
        if r['route']=='review':
            path=indexed['path'][tid]
            p=choose_review(base,verdict(path))
            if flags.get(tid):
                diag=indexed['diagnosis'][tid]
            else:
                diag=path
            d=choose_review(base,verdict(diag))
            path_ms=path['latency_ms']
            diagnosis_ms=diag['latency_ms']
            if tid in indexed['audit']:
                audit_ms=indexed['audit'][tid]['latency_ms']
        values=dict(**current[tid], native_zs=verdict(indexed['native_zs'][tid])['choice'], matched_path=p, blade_contract=d)
        sealed.append(dict(trace_id=tid,route=r['route'],decisions=values,findings=flags.get(tid,[]),
                           path_ms=path_ms,contract_ms=audit_ms+diagnosis_ms))
    write_jsonl(TARGET/'sealed_comparison.jsonl',sealed)
    write_json(TARGET/'comparison_seal.json',dict(predictions=sha256_file(TARGET/'sealed_comparison.jsonl'),script=sha256_file(__file__),
            statuses={m:sha256_file(TARGET/d/'status.json') for m,(d,p) in sources.items() if m in outputs},
            controls_seal=sha256_file(CONTROLS/'seal.json')))
    labels=selected_labels({r['trace_id'] for r in features})
    metrics,scored={},{}
    for m in sealed[0]['decisions']:
        metrics[m],scored[m]=evaluate(features,{r['trace_id']:r['decisions'][m] for r in sealed},labels)
        metrics[m]['agent']=sum(r['agent_correct'] for r in scored[m])
    pairs=[('structure','native_zs'),('p3','native_zs'),('strict','p3'),('blade_contract','matched_path'),('blade_contract','strict')]
    write_jsonl(TARGET/'scored_comparison.jsonl',({**r,'method':m} for m,v in scored.items() for r in v))
    failures=[]
    for i,r in enumerate(sealed):
        if not scored['blade_contract'][i]['step_correct'] or scored['blade_contract'][i]['replaced']:
            tid=r['trace_id']
            failures.append(dict(**r,gold_steps=labels[tid]['gold_step_ids'],gold_agents=labels[tid]['gold_agent_ids']))
    write_json(TARGET/'errors_and_replacements.json',failures)
    write_json(TARGET/'comparison_metrics.json',dict(metrics=metrics, paired_task_group_95={f'{a} minus {b}':paired(scored,features,a,b) for a,b in pairs},
        stage_costs={m:cost(v) for m,v in outputs.items()},mean_additional_ms_per_trace={k:mean(r[k] for r in sealed) for k in ('path_ms','contract_ms')},
        flag_counts=dict(Counter(f['label'] for r in sealed for f in r['findings'])), reviewed=sum(r['route']=='review' for r in features),
        cost_scope='Sequential measured warm request wall times. Reuse identical blank diagnosis when no finding, count that call once. Stage sums omit orchestration, cold start and base pass.'))


if __name__=='__main__':
    main()
