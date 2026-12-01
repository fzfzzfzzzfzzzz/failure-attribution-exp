"""Earliest joint repair across explicit copy/reset completions of observed states."""
import argparse
from itertools import product
import json
from pathlib import Path
from fa_exp.io import read_json,read_jsonl,write_json,write_jsonl,sha256_file
from p3f_common import ROOT
from p5_identity_survival import accepted
from p5_requirement_identity import GATE
from p5_context_pilot import sealed_run
from p5_fixed_requests import validate

PARENT=ROOT/'results/p5_literal_value_v1'
IDENTITY=ROOT/'results/p5_identity_survival_v1'
PRIMARY='repair_persistent'


def execute(history,repair=None,independent_resets=()):
    """Known binary monotone copy/constant transitions, not arbitrary agents.

    Coordinates are independent task constraints. A repair at a node clears all
    coordinates there. An observed value change is a constant assignment;
    unchanged values are copied, except specified same-bad-value resets.
    """
    if not history or not history[0] or any(len(row)!=len(history[0]) for row in history):
        raise ValueError('rectangular nonempty history required')
    current=list(history[0])
    if repair==0:current=[0]*len(current)
    resets=set(independent_resets)
    for t in range(1,len(history)):
        for q in range(len(current)):
            if history[t][q]!=history[t-1][q] or (t,q) in resets:
                current[q]=history[t][q]
        if repair==t:current=[0]*len(current)
    return tuple(current)


def first_repair(history,resets=()):
    if not any(execute(history,independent_resets=resets)):return 'no_failure'
    for at in range(len(history)):
        if not any(execute(history,at,resets)):return f's{at+1:04d}'
    raise AssertionError('repairing the terminal node must clear declared coordinates')


def infer(values,allow_same_value_resets=False):
    if not values or len({len(v) for v in values})!=1:raise ValueError('property histories differ')
    count=len(values[0]);roots=set();worlds=0
    for bits in product(*[(0,1) if v=='unclear' else (int(v=='yes'),) for row in values for v in row]):
        history=[tuple(bits[q*count+t] for q in range(len(values))) for t in range(count)]
        optional=[(t,q) for t in range(1,count) for q in range(len(values)) if history[t-1][q]==history[t][q]==1] if allow_same_value_resets else []
        for flags in product((False,True),repeat=len(optional)):
            resets=[edge for edge,use in zip(optional,flags,strict=True) if use]
            roots.add(first_repair(history,resets));worlds+=1
    choice=next(iter(roots)) if len(roots)==1 and 'no_failure' not in roots else 'unclear'
    return choice,dict(compatible_transition_worlds=worlds,possible_earliest_repairs=sorted(roots),
        policy='allow_independent_same_bad_resets' if allow_same_value_resets else 'unchanged_values_are_copied')


def sources():
    return {n:sha256_file(ROOT/'scripts'/n) for n in (Path(__file__).name,'p5_identity_survival.py','p5_requirement_identity.py')}


def prepare(root):
    p=read_json(PARENT/'inputs/plan.json');validate(p);status,raw=sealed_run(PARENT/'run')
    if status['plan_sha256']!=sha256_file(PARENT/'inputs/plan.json') or list(raw)!=[c['trace_id'] for c in p['cases']]:raise ValueError('completed parent required')
    rows=list(read_jsonl(PARENT/'comparison/decisions.jsonl'));pending=[]
    for row in rows:
        values=[[accepted(a) for a in row['matrix'][q]] for q in ('c1','c2')]
        choices=dict(native_direct=row['choices']['native_direct'],literal_value_lineage=row['choices']['literal_value_lineage']);audits={}
        for name,sensitivity in ((PRIMARY,False),('repair_allow_same_value_resets',True)):
            choices[name],audits[name]=infer(values,sensitivity)
        pending.append(dict(trace_id=row['trace_id'],family=row['family'],states=values,choices=choices,audits=audits))
    root.mkdir(parents=True,exist_ok=False)
    paths=[PARENT/'inputs/plan.json',PARENT/'run/status.json',PARENT/'run/predictions.jsonl',PARENT/'comparison/decisions.jsonl',IDENTITY/'local_labels.json']
    write_json(root/'freeze.json',dict(source=sources(),parents={p.relative_to(ROOT).as_posix():sha256_file(p) for p in paths},primary=PRIMARY,root_gate=GATE,
        gate='Original source gate >=28/32, each class>=6, <=1 native-correct regression, <=1 false-certain unknown; additionally no new regression from I97. Passing permits fresh explicit-mechanism confirmation only.',
        rule='Use unchanged I97 accepted states. Enumerate all unknown binary completions and execute repairs clearing all coordinates at a node under stated copy/constant transitions. A single earliest sufficient joint repair shared by all worlds is selected, even when final violated-coordinate identity is not unique. Preserve no-failure completions as uncertainty.',
        scope='Explicit authored binary independent-coordinate chain, not real-agent counterfactual execution. Copying unchanged values is an unverified transition assumption; the same-value-reset sensitivity exposes its importance. Monotone copy/constant sensitivity is still narrower than arbitrary causal responses. No benchmark or novelty claim, no new model calls.'))
    write_jsonl(root/'decisions.jsonl',pending)
    write_json(root/'seal.json',dict(decisions_sha256=sha256_file(root/'decisions.jsonl'),freeze_sha256=sha256_file(root/'freeze.json'),authored_labels_read=False))
    changed=sum(r['choices'][PRIMARY]!=r['choices']['literal_value_lineage'] for r in pending)
    write_json(root/'public_action_audit.json',dict(changed_source_decisions=changed,parent_previously_reported_correct=24,
        best_possible_correct_without_scoring=min(32,24+changed),scope='A public decision-difference upper bound, not achieved accuracy.'))
    print(json.dumps(dict(records=len(pending),changed=changed,best_possible=min(32,24+changed),freeze_sha256=sha256_file(root/'freeze.json'))))


def score(root,output):
    f=read_json(root/'freeze.json');s=read_json(root/'seal.json')
    if f['source']!=sources() or f['root_gate']!=GATE:raise ValueError('source/gate changed')
    for name,h in f['parents'].items():
        if sha256_file(ROOT/name)!=h:raise ValueError('parent changed')
    if s['decisions_sha256']!=sha256_file(root/'decisions.jsonl') or s['freeze_sha256']!=sha256_file(root/'freeze.json'):raise ValueError('seal changed')
    rows=list(read_jsonl(root/'decisions.jsonl'));labels=read_json(IDENTITY/'local_labels.json')
    scored=[{**r,'label':labels[r['trace_id']]['source']} for r in rows];metrics={}
    for method in rows[0]['choices']:
        per={c:sum(r['label']==c and r['choices'][method]==c for r in scored) for c in ('s0001','s0002','s0003','unclear')}
        regress={base:sum(r['choices'][base]==r['label'] and r['choices'][method]!=r['label'] for r in scored) for base in ('native_direct','literal_value_lineage')}
        false=sum(r['label']=='unclear' and r['choices'][method]!='unclear' for r in scored)
        metrics[method]=dict(n=32,correct=sum(per.values()),per_class=per,regressions=regress,false_certain_unknown=false,
            passed=sum(per.values())>=GATE['root_correct'] and min(per.values())>=GATE['root_per_class'] and regress['native_direct']<=GATE['regressions_from_i72_direct'] and regress['literal_value_lineage']==0 and false<=GATE['false_certain_unknown'])
    report=dict(primary=PRIMARY,metrics=metrics,fresh_confirmation_allowed=metrics[PRIMARY]['passed'],heldout_allowed=False,new_model_calls=0,
        transitions_are_assumed_not_observed=True,scope=f['scope'])
    output.mkdir(parents=True,exist_ok=False);write_jsonl(output/'scored.jsonl',scored);write_json(output/'metrics.json',report);print(json.dumps(report,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('phase',choices=('prepare','score'));p.add_argument('--root',type=Path,required=True);p.add_argument('--output',type=Path)
    a=p.parse_args()
    if a.phase=='prepare':prepare(a.root)
    else:score(a.root,a.output)
