"""Positive same-operation edges constrain possible error histories without voting."""
import argparse
from itertools import product
import json
from pathlib import Path
import time
from p3f_common import ROOT,frozen
from fa_exp.io import read_json,read_jsonl,write_json,write_jsonl,sha256_file
from fa_exp.prompts.build import Encoder
from p2_common import body_hash
from p5_context_pilot import sealed_run
from p5_fixed_requests import validate
from p5_identity_survival import accepted
from p5_requirement_identity import GATE as ROOT_GATE

PARENT=ROOT/'results/p5_requirement_identity_v1'
GATE=dict(correct=116,per_class=dict(same=43,changed=58,unclear=14),false_same=2)
SOURCES=('s0001','s0002','s0003','unclear')


def constrained_source(matrix,relations):
    """Equality of relevant operations implies equality of violation status.

    Different operations do NOT imply opposite correctness. Unknown is free.
    Conflicting accepted observations cause abstention, never majority voting.
    """
    states=[accepted(a) for q in ('c1','c2') for a in matrix[q]]
    edges=[(3*i+t-1,3*i+t) for i,q in enumerate(('c1','c2')) for t in (1,2)
           if accepted(relations[q][t-1])=='same']
    possible=set();worlds=0
    for bits in product(*[(False,True) if v=='unclear' else (v=='yes',) for v in states]):
        if any(bits[a]!=bits[b] for a,b in edges):continue
        worlds+=1;histories=(bits[:3],bits[3:]);terminal=[h for h in histories if h[-1]]
        if len(terminal)!=1:possible.add('unclear');continue
        h=terminal[0];at=2
        while at>0 and h[at-1]:at-=1
        possible.add(f's{at+1:04d}')
    return next(iter(possible)) if len(possible)==1 else 'unclear',dict(
        states=states,accepted_equalities=edges,compatible_worlds=worlds,
        possible_sources=[s for s in SOURCES if s in possible],
        reason='conflicting_accepted_evidence' if not worlds else 'unique_compatible_source' if len(possible)==1 else 'multiple_compatible_sources')


def sources():
    return {n:sha256_file(ROOT/'scripts'/n) for n in (Path(__file__).name,'p5_requirement_identity.py','p5_identity_survival.py','p5_fixed_requests_wholehost.py')}


def prepare(output):
    p=read_json(PARENT/'inputs/plan.json');validate(p);sealed_run(PARENT/'run')
    encoder=Encoder(ROOT/frozen()['prompt_config']['tokenizer_json']);cases=[]
    for c in p['cases']:
        if c['step_id']=='s0001':continue
        state=c['request']['state'];clause=state.partition('\n\nQuoted requirement to assess:\n')[2].partition('\n\nImmediate preceding operation:\n')[0]
        if not clause:raise ValueError('missing exact requirement')
        criteria=dict(
            same=f'The current and preceding operations preserve the SAME operation, quantity or output property relevant to "{clause}". Other properties may change.',
            changed=f'The current operation CHANGES the operation, quantity or output property relevant to "{clause}". This change need not be a repair or a new error.',
            unclear=f'The visible operations do not establish whether the property relevant to "{clause}" is retained or changed.')
        req=dict(model='kev-4b',state=state,questions={'relation':dict(type='choice',criteria=criteria,instructions=(
            'Compare only the quoted requirement between the immediate preceding and current operations. '
            'Do not judge overall correctness or locate a root. Compare actual described operations, not claims of improvement. '
            'An unrelated edit does not change this property. A missing transformation/output is unclear. '
            'The exact requirement is: "'+clause+'".'))})
        n=encoder.count_request(req)
        if n>4096:raise ValueError('fixed budget exceeded')
        cases.append({**c,'request':req,'request_sha256':body_hash(req),'input_tokens':n})
    output.mkdir(parents=True,exist_ok=False);(output/'inputs').mkdir()
    plan={**p,'cases':cases,'source':{**p['source'],**sources()},
        'scope':'Same I80 task/current/immediate-parent states. Read requirement-specific operational equality only; no reference or extra observation. All four relation queries per episode run, costs fully counted.'}
    write_json(output/'inputs/plan.json',plan)
    # These authored local labels remain on the scoring host. In this controlled
    # fixture each requirement has one canonical correct and one altered state.
    local=read_json(PARENT/'local_presence_labels.json');labels={}
    for k,row in local.items():
        labels[k]={q:['unclear' if 'unclear' in (vv[t-1],vv[t]) else 'same' if vv[t]==vv[t-1] else 'changed' for t in (1,2)] for q,vv in row.items()}
    write_json(output/'local_relation_labels.json',labels)
    counts={c:sum(v==c for row in labels.values() for aa in row.values() for v in aa) for c in GATE['per_class']}
    if counts!=dict(same=48,changed=64,unclear=16):raise ValueError('controlled relation counts differ; keep failure record')
    paths=[PARENT/'inputs/plan.json',PARENT/'comparison/decisions.jsonl',PARENT/'comparison/scored.jsonl',PARENT/'run/status.json']
    write_json(output/'freeze.json',dict(source=sources(),parent_hashes={str(v.relative_to(ROOT)):sha256_file(v) for v in paths},
        label_sha256=sha256_file(output/'local_relation_labels.json'),relation_gate=GATE,root_gate=ROOT_GATE,primary='equality_constrained',
        rule='Original I80 accepted ternary violation states. Only accepted same-operation edges add equal-state constraints, using the original .55/.15 gate. Changed/unclear add no correctness constraint. Enumerate all compatible Boolean histories; contradiction or nonunique source means unclear. No score multiplication, confidence boost or vote from repeated nodes.',
        promotion='Relation >=116/128, per-class43/58/14, false_same<=2; root>=28/32, each6, <=1 regression from I72direct, <=1 false-certain unknown, >=I80 hard source. Passing permits fresh confirmation only; no immediate heldout.',
        scope='Existing authored mechanisms, manual exact requirement spans and known chain. Classical constraint propagation, not a novel graph theorem, causal real-system replay or benchmark accuracy. Incorrect accepted edges can still exclude truth; no real coverage guarantee.'))
    print(json.dumps(dict(calls=len(cases),class_counts=counts,max_tokens=max(c['input_tokens'] for c in cases),plan_sha256=sha256_file(output/'inputs/plan.json'))))


def score(root,output):
    p=read_json(root/'inputs/plan.json');validate(p);f=read_json(root/'freeze.json')
    if f['source']!=sources() or f['relation_gate']!=GATE or f['root_gate']!=ROOT_GATE:raise ValueError('freeze changed')
    for name,h in f['parent_hashes'].items():
        if sha256_file(ROOT/name)!=h:raise ValueError('parent changed')
    status,raw=sealed_run(root/'run')
    if status['plan_sha256']!=sha256_file(root/'inputs/plan.json') or list(raw)!=[c['trace_id'] for c in p['cases']]:raise ValueError('complete sealed relation run required')
    old=list(read_jsonl(PARENT/'comparison/decisions.jsonl'));pending=[]
    for row in old:
        start=time.perf_counter_ns();key=row['trace_id']
        relations={q:[raw[f'{key}__{q}__s{t:04d}']['response']['answers']['relation'] for t in (2,3)] for q in ('c1','c2')}
        chosen,audit=constrained_source(row['matrix'],relations)
        pending.append(dict(trace_id=key,family=row['family'],relations=relations,audit=audit,choices={**row['choices'],'equality_constrained':chosen},cpu_ms=(time.perf_counter_ns()-start)/1e6))
    output.mkdir(parents=True,exist_ok=False);write_jsonl(output/'decisions.jsonl',pending)
    write_json(output/'seal.json',dict(decisions_sha256=sha256_file(output/'decisions.jsonl'),prediction_sha256=status['prediction_sha256'],freeze_sha256=sha256_file(root/'freeze.json')))
    if sha256_file(root/'local_relation_labels.json')!=f['label_sha256']:raise ValueError('local labels changed')
    rel=read_json(root/'local_relation_labels.json');oldscored={r['trace_id']:r for r in read_jsonl(PARENT/'comparison/scored.jsonl')}
    scored=[{**r,'label':oldscored[r['trace_id']]['label'],'relation_labels':rel[r['trace_id']]} for r in pending];metrics={}
    for method in pending[0]['choices']:
        per={c:sum(r['label']==c and r['choices'][method]==c for r in scored) for c in SOURCES}
        regress=sum(r['choices']['i72_direct']==r['label'] and r['choices'][method]!=r['label'] for r in scored)
        false=sum(r['label']=='unclear' and r['choices'][method]!='unclear' for r in scored)
        metrics[method]=dict(n=32,correct=sum(per.values()),per_class=per,regressions_from_i72_direct=regress,false_certain_unknown=false,
            passed=sum(per.values())>=ROOT_GATE['root_correct'] and min(per.values())>=ROOT_GATE['root_per_class'] and regress<=ROOT_GATE['regressions_from_i72_direct'] and false<=ROOT_GATE['false_certain_unknown'])
    counts={c:sum(r['relation_labels'][q][i]==c and a['choice']==c for r in scored for q,aa in r['relations'].items() for i,a in enumerate(aa)) for c in GATE['per_class']}
    false_same=sum(r['relation_labels'][q][i]!='same' and a['choice']=='same' for r in scored for q,aa in r['relations'].items() for i,a in enumerate(aa))
    passed=sum(counts.values())>=GATE['correct'] and all(counts[c]>=n for c,n in GATE['per_class'].items()) and false_same<=GATE['false_same']
    report=dict(metrics=metrics,relation=dict(n=128,correct=sum(counts.values()),per_class=counts,false_same=false_same,passed=passed),
        fresh_confirmation_allowed=passed and metrics[f['primary']]['passed'] and metrics[f['primary']]['correct']>=metrics['requirement_lineage']['correct'],heldout_allowed=False,
        actual_new_calls=len(raw),reused_I80_calls=192,mean_added_episode_ms=sum(r['latency_ms'] for r in raw.values())/32,
        mean_cpu_ms=sum(r['cpu_ms'] for r in pending)/32,peak_allocated_mib=max(r['response']['measurement']['peak_vram_mb'] for r in raw.values()),scope=f['scope'])
    write_jsonl(output/'scored.jsonl',scored);write_json(output/'metrics.json',report);print(json.dumps(report,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('phase',choices=('prepare','score'));p.add_argument('--root',type=Path);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    if a.phase=='prepare':prepare(a.output)
    else:score(a.root,a.output)
