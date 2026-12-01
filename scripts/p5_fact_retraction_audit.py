"""Audit decision sensitivity to retracting one accepted fact, with fixed evidence."""
import argparse
import copy
import json
from pathlib import Path
from p3f_common import ROOT
from fa_exp.io import read_json,read_jsonl,write_json,write_jsonl,sha256_file
from p5_repair_chain_dp import counted_roots
from p5_repair_prior_projection import select

PARENT=ROOT/'results/p5_visibility_query_control_v1'


def matrices(properties,length,queries):
    values=[['unclear']*length for _ in range(properties)]
    ops=[['unknown']*(length-1) for _ in range(properties)]
    for r in queries:
        q=int(r['property'][1:])-1;t=int(r['step_id'][1:])-1
        if r['kind']=='value':values[q][t]=r['answer']
        elif r['kind']=='operation':ops[q][t-1]=r['answer']
        else:raise ValueError('unknown query kind')
    return values,ops


def retractions(values,ops,queries,prior):
    base=counted_roots(values,ops);chosen=select(base,prior);rows=[]
    for i,r in enumerate(queries):
        if r['answer'] in ('unclear','unknown'):continue
        vv=copy.deepcopy(values);oo=copy.deepcopy(ops)
        q=int(r['property'][1:])-1;t=int(r['step_id'][1:])-1
        if r['kind']=='value':vv[q][t]='unclear'
        else:oo[q][t-1]='unknown'
        after=counted_roots(vv,oo)
        if not set(base)<=set(after):raise AssertionError('removing a fact excluded a feasible root')
        choice=select(after,prior)
        rows.append(dict(query_index=i,query=r,roots=sorted(after),choice=choice,
            newly_possible_roots=sorted(set(after)-set(base)),choice_changed=choice!=chosen,
            remaining_worlds=sum(after.values())))
    # A query-priority diagnostic, fixed without labels. Structural effect first,
    # then original query order. It is not a prediction of which fact is wrong.
    ranked=sorted(rows,key=lambda r:(-len(r['newly_possible_roots']),-int(r['choice_changed']),r['query_index']))
    invariant=all(r['choice']==chosen for r in rows)
    return dict(choice=chosen,roots=sorted(base),accepted_facts=len(rows),retractions=rows,
        ranked_query_indices=[r['query_index'] for r in ranked],
        invariant_choice=chosen if invariant else 'unclear',single_retraction_invariant=invariant)


def sources():
    return {n:sha256_file(ROOT/'scripts'/n) for n in (Path(__file__).name,'p5_repair_chain_dp.py','p5_repair_prior_projection.py')}


def prepare(root):
    if read_json(PARENT/'seal.json')['decisions_sha256']!=sha256_file(PARENT/'decisions.jsonl'):raise ValueError('parent seal differs')
    root.mkdir(parents=True,exist_ok=False)
    parents=[PARENT/n for n in ('decisions.jsonl','seal.json','comparison/scored.jsonl')]
    freeze=dict(source=sources(),parents={p.relative_to(ROOT).as_posix():sha256_file(p) for p in parents},
        rule='Use ONLY facts actually queried by I113. Retract each determinate accepted fact in turn to unknown; recompute the same copy/constant model roots and prior-constrained selection. Never flip a fact to an assumed truth. All-single-retraction-invariant arm keeps the old choice only if every one-fact retraction returns it, otherwise unclear. Rank diagnostic recheck candidates by number of newly possible roots, then choice change, then original query order.',
        purpose='Epistemic sensitivity diagnostic, not a physical intervention or proof that a retracted fact was wrong. No retraining, model calls, unqueried facts, changed real-benchmark predictions or heldout. Audit whether single-fact fragility discriminates failures or is pervasive; do not call selective accuracy a Step improvement. No fitted thresholds.')
    write_json(root/'freeze.json',freeze);rows=[]
    for r in read_jsonl(PARENT/'decisions.jsonl'):
        vv,oo=matrices(len(r['guarded_value_answers']),len(r['guarded_value_answers'][0]),r['result']['queries'])
        result=retractions(vv,oo,r['result']['queries'],r['prior']['probabilities'])
        if result['roots']!=r['result']['roots'] or result['choice']!=r['result']['choice']:raise ValueError('parent reconstruction differs')
        rows.append(dict(trace_id=r['trace_id'],group=r['group'],**result))
    write_jsonl(root/'decisions.jsonl',rows)
    write_json(root/'seal.json',dict(source=sources(),freeze_sha256=sha256_file(root/'freeze.json'),decisions_sha256=sha256_file(root/'decisions.jsonl'),labels_read=False))
    print(json.dumps(dict(episodes=len(rows),retractions=sum(r['accepted_facts'] for r in rows),new_model_calls=0,freeze_sha256=sha256_file(root/'freeze.json'))))


def score(root,output):
    f=read_json(root/'freeze.json');s=read_json(root/'seal.json')
    if f['source']!=sources() or s['source']!=sources():raise ValueError('source changed')
    if s['freeze_sha256']!=sha256_file(root/'freeze.json') or s['decisions_sha256']!=sha256_file(root/'decisions.jsonl'):raise ValueError('seal changed')
    for p,h in f['parents'].items():
        if sha256_file(ROOT/p)!=h:raise ValueError('parent changed')
    labels={(r['group'],r['trace_id']):r for r in read_jsonl(PARENT/'comparison/scored.jsonl')}
    rows=[{**r,'label':labels[(r['group'],r['trace_id'])]['label']} for r in read_jsonl(root/'decisions.jsonl')]
    groups={};excluded=[]
    for g in ('old','fresh','confirm'):
        rr=[r for r in rows if r['group']==g]
        groups[g]=dict(n=len(rr),parent_correct=sum(r['choice']==r['label'] for r in rr),
            any_new_possible_root=sum(any(t['newly_possible_roots'] for t in r['retractions']) for r in rr),
            choice_fragile=sum(not r['single_retraction_invariant'] for r in rr),
            parent_correct_but_fragile=sum(r['choice']==r['label'] and not r['single_retraction_invariant'] for r in rr),
            parent_wrong_but_fragile=sum(r['choice']!=r['label'] and not r['single_retraction_invariant'] for r in rr),
            invariant_arm_correct=sum(r['invariant_choice']==r['label'] for r in rr),
            invariant_arm_nonabstaining=sum(r['invariant_choice']!='unclear' for r in rr),
            invariant_arm_nonabstaining_correct=sum(r['invariant_choice']!='unclear' and r['invariant_choice']==r['label'] for r in rr),
            invariant_arm_harms=sum(r['choice']==r['label'] and r['invariant_choice']!=r['label'] for r in rr))
        for r in rr:
            if r['label']=='unclear' or r['label'] in r['roots']:continue
            eligible={t['query_index'] for t in r['retractions'] if r['label'] in t['roots']}
            excluded.append(dict(group=g,trace_id=r['trace_id'],label=r['label'],choice=r['choice'],
                single_retractions_reopening_truth=sorted(eligible),
                first_blind_recheck_reopens_truth=bool(r['ranked_query_indices'] and r['ranked_query_indices'][0] in eligible),
                earliest_blind_rank=min((i+1 for i,j in enumerate(r['ranked_query_indices']) if j in eligible),default=None)))
    report=dict(groups=groups,excluded_true_sources=excluded,new_model_calls=0,heldout_allowed=False,
        changed_real_benchmark_predictions=0,purpose=f['purpose'])
    output.mkdir(parents=True,exist_ok=False);write_jsonl(output/'scored.jsonl',rows);write_json(output/'metrics.json',report)
    print(json.dumps(report,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('phase',choices=('prepare','score'));p.add_argument('--root',type=Path,required=True);p.add_argument('--output',type=Path)
    a=p.parse_args()
    if a.phase=='prepare':prepare(a.root)
    else:score(a.root,a.output)
