"""Diagnose premature stopping when multiple factual queries are complementary."""
import argparse
import json
from pathlib import Path
from p3f_common import ROOT
from fa_exp.io import read_json, read_jsonl, write_json, write_jsonl, sha256_file
from p5_context_pilot import sealed_run
from p5_repair_chain_dp import counted_roots
from p5_repair_prior_projection import select
from p5_selective_fact_queries import branch_counts

PARENT=ROOT/'results/p5_selective_fact_queries_v1'
METHODS=('source_then_world','terminal_then_source')
PRIMARY=METHODS[0]


def replay(value_answers,ownership_answers,prior,method):
    p=len(value_answers);length=len(value_answers[0]);vv=[['unclear']*length for _ in range(p)];oo=[['unknown']*(length-1) for _ in range(p)]
    terminal=[('value',q,length-1) for q in range(p)]
    ops=[('operation',q,t) for t in reversed(range(1,length)) for q in range(p)]
    earlier=[('value',q,t) for t in reversed(range(length-1)) for q in range(p)]
    order=terminal+ops+earlier;remaining=list(order);current=counted_roots(vv,oo);initial=sum(current.values());queries=[]
    while len(current)>1:
        immediate=[];fallback=[];mandatory=[]
        for query in remaining:
            branches=branch_counts(vv,oo,query)
            if not all(branches.values()):continue
            counts=[len(b) for b in branches.values()];size=max(sum(b.values()) for b in branches.values())
            fallback.append(((size,order.index(query)),query,branches))
            if min(counts)<len(current):immediate.append(((max(counts),sum(counts),size,order.index(query)),query,branches))
            if method=='terminal_then_source' and query in terminal:mandatory.append(((order.index(query),),query,branches))
        mode='mandatory_terminal' if mandatory else 'immediate_source' if immediate else 'complementary_world'
        choices=mandatory or immediate or fallback
        if not choices:break
        _,query,branches=min(choices,key=lambda x:(x[0],x[1]));kind,q,t=query
        answer=value_answers[q][t] if kind=='value' else ownership_answers[q][t-1];before=sorted(current)
        if answer not in ('unclear','unknown'):
            if kind=='value':vv[q][t]=answer
            else:oo[q][t-1]=answer
            current=branches[answer]
        queries.append(dict(kind=kind,property=f'c{q+1}',step_id=f's{t+1:04d}',answer=answer,selection_reason=mode,
            roots_before=before,roots_after=sorted(current),worlds_remaining=sum(current.values())))
        remaining.remove(query)
    return dict(choice=select(current,prior),roots=sorted(current),queries=queries,initial_worlds=initial,remaining_worlds=sum(current.values()))


def sources():
    return {n:sha256_file(ROOT/'scripts'/n) for n in (Path(__file__).name,'p5_selective_fact_queries.py','p5_repair_chain_dp.py','p5_repair_prior_projection.py')}


def prepare(root):
    seal=read_json(PARENT/'seal.json')
    if seal['decisions_sha256']!=sha256_file(PARENT/'decisions.jsonl'):raise ValueError('parent decisions changed')
    paths={'old_value':'p5_literal_value_v1','old_root':'p5_identity_survival_v1','fresh':'p5_fresh_repair_stress_v2','span':'p5_span_ownership_v1','confirm':'p5_selective_confirmation_v1'}
    banks={name:sealed_run(ROOT/'results'/path/'run')[1] for name,path in paths.items()}
    def record(group,key,kind,q,t):
        if group=='confirm':return banks['confirm'][f'{key}__{ "value" if kind=="value" else "span" }__{q}__{t}']
        if kind=='operation':return banks['span'][f'{group}__{key}__{q}__{t}']
        return banks['old_value' if group=='old' else 'fresh'][f'{key}__{q}__{t}']
    root.mkdir(parents=True,exist_ok=False)
    parents={**read_json(PARENT/'freeze.json')['parents'],**{(PARENT/n).relative_to(ROOT).as_posix():sha256_file(PARENT/n) for n in ('freeze.json','seal.json','decisions.jsonl','comparison/scored.jsonl')}}
    write_json(root/'freeze.json',dict(source=sources(),parents=parents,primary=PRIMARY,methods=METHODS,
        rule='Retain I111 source-minimax selection when it offers immediate source elimination. If no such query exists but an unasked fact still splits compatible worlds, query the most balanced world partition instead of stopping. Unknown consumes the query without constraining worlds. The second control first exhausts non-forced terminal values, then uses the same rule. No answer, threshold, schema, evidence or prior is changed.',
        purpose='Exploratory isolation of a scheduler defect, not promotion. Test whether all three I111 newly harmed cases are recovered without new harm, while using fewer calls than terminal_backward879. The original <=1 false-unknown-constraint gate cannot be fixed by this scheduler alone; preserve it and do not authorize adaptive GPU or heldout from source recovery.'))
    pending=[]
    for r in read_jsonl(PARENT/'decisions.jsonl'):
        key=r['trace_id'];group=r['group'];methods={};rootrecord=banks['old_root' if group=='old' else group][key+'__root']
        for method in METHODS:
            rr=replay(r['value_answers'],r['ownership_answers'],r['prior']['probabilities'],method)
            records=[record(group,key,q['kind'],q['property'],q['step_id']) for q in rr['queries']]
            rr['model_calls']=1+sum(x['response'] is not None for x in records)
            rr['replayed_total_ms']=rootrecord['latency_ms']+sum(x['latency_ms'] for x in records if x['response'] is not None)
            methods[method]=rr
        pending.append({k:r[k] for k in ('trace_id','group','family','value_answers','ownership_answers','prior','previous')}|
            dict(parent_choices={m:x['choice'] for m,x in r['methods'].items()},methods=methods))
    write_jsonl(root/'decisions.jsonl',pending);write_json(root/'seal.json',dict(decisions_sha256=sha256_file(root/'decisions.jsonl'),freeze_sha256=sha256_file(root/'freeze.json'),labels_read=False))
    print(json.dumps(dict(records=len(pending),freeze_sha256=sha256_file(root/'freeze.json'),new_calls=0)))


def score(root,output):
    f=read_json(root/'freeze.json');s=read_json(root/'seal.json')
    if f['source']!=sources():raise ValueError('source changed')
    for p,h in f['parents'].items():
        if sha256_file(ROOT/p)!=h:raise ValueError('parent changed')
    if s['decisions_sha256']!=sha256_file(root/'decisions.jsonl') or s['freeze_sha256']!=sha256_file(root/'freeze.json'):raise ValueError('seal changed')
    labels={(r['group'],r['trace_id']):r for r in read_jsonl(PARENT/'comparison/scored.jsonl')}
    rows=[{**r,'label':labels[(r['group'],r['trace_id'])]['label'],'variant':labels[(r['group'],r['trace_id'])]['variant']} for r in read_jsonl(root/'decisions.jsonl')]
    metrics={}
    for method in METHODS:
        groups={}
        for group in ('old','fresh','confirm'):
            rr=[r for r in rows if r['group']==group]
            groups[group]=dict(n=len(rr),correct=sum(r['methods'][method]['choice']==r['label'] for r in rr),
                harms_previous=sum(r['previous']==r['label'] and r['methods'][method]['choice']!=r['label'] for r in rr),
                newly_harmed_vs_i111=sum(r['parent_choices']['source_selective_facts']==r['label'] and r['methods'][method]['choice']!=r['label'] for r in rr),
                recovered_i111_harms=sum(r['previous']==r['label'] and r['parent_choices']['source_selective_facts']!=r['label'] and r['methods'][method]['choice']==r['label'] for r in rr),
                model_calls=sum(r['methods'][method]['model_calls'] for r in rr),mean_replayed_total_ms=sum(r['methods'][method]['replayed_total_ms'] for r in rr)/len(rr))
        metrics[method]=dict(groups=groups,total_model_calls=sum(g['model_calls'] for g in groups.values()),
            complementary_queries=sum(q['selection_reason']=='complementary_world' for r in rows for q in r['methods'][method]['queries']))
    m=metrics[PRIMARY]
    report=dict(primary=PRIMARY,metrics=metrics,scheduler_defect_repaired=sum(g['recovered_i111_harms'] for g in m['groups'].values())==3 and not any(g['harms_previous'] for g in m['groups'].values()),
        new_model_calls=0,reader_error_gate_unchanged=True,adaptive_execution_allowed=False,heldout_allowed=False,purpose=f['purpose'])
    output.mkdir(parents=True,exist_ok=False);write_jsonl(output/'scored.jsonl',rows);write_json(output/'metrics.json',report)
    print(json.dumps(report,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('phase',choices=('prepare','score'));p.add_argument('--root',type=Path,required=True);p.add_argument('--output',type=Path)
    a=p.parse_args()
    if a.phase=='prepare':prepare(a.root)
    else:score(a.root,a.output)
