"""Project the unchanged native root prior into an explicit feasible-repair set."""
import argparse
import json
from pathlib import Path
from p3f_common import ROOT
from fa_exp.io import read_json,read_jsonl,write_json,write_jsonl,sha256_file
from p5_context_pilot import sealed_run
from p5_fixed_requests import validate
from p5_requirement_identity import GATE

PARENT=ROOT/'results/p5_repair_frontier_v1'
NATIVE=ROOT/'results/p5_identity_survival_v1'
PRIMARY='feasible_prior_projection'


def select(possible,probabilities):
    possible=set(possible)
    if not possible or 'no_failure' in possible:return 'unclear'
    if not possible<=set(probabilities)-{'unclear'}:raise ValueError('incompatible root schema')
    best=max(probabilities[c] for c in possible);winners=[c for c in possible if probabilities[c]==best]
    return winners[0] if len(winners)==1 else 'unclear'


def sources():return {Path(__file__).name:sha256_file(__file__)}


def prepare(root):
    p=read_json(NATIVE/'inputs/plan.json');validate(p);status,native=sealed_run(NATIVE/'run')
    if status['plan_sha256']!=sha256_file(NATIVE/'inputs/plan.json'):raise ValueError('native run seal differs')
    parent_seal=read_json(PARENT/'seal.json')
    if sha256_file(PARENT/'decisions.jsonl')!=parent_seal['decisions_sha256']:raise ValueError('repair-set seal differs')
    pending=[]
    for row in read_jsonl(PARENT/'decisions.jsonl'):
        key=row['trace_id'];a=native[key+'__root']['response']['answers']['source'];base=a['choice']
        if base!=row['choices']['native_direct']:raise ValueError('prior argmax differs')
        h=row['audits']['repair_persistent']['possible_earliest_repairs'];relaxed=row['audits']['repair_allow_same_value_resets']['possible_earliest_repairs']
        definite=bool(h) and 'no_failure' not in h
        choices={**row['choices'],PRIMARY:select(h,a['probabilities']),
            'base_if_feasible':base if definite and base in h else row['choices']['repair_persistent'],
            'native_if_failure_known':base if definite else 'unclear',
            'relaxed_prior_projection':select(relaxed,a['probabilities'])}
        pending.append(dict(trace_id=key,family=row['family'],prior=a,feasible_repairs=h,
            relaxed_repairs=relaxed,choices=choices))
    root.mkdir(parents=True,exist_ok=False)
    paths=[PARENT/'freeze.json',PARENT/'seal.json',PARENT/'decisions.jsonl',NATIVE/'inputs/plan.json',NATIVE/'run/status.json',NATIVE/'run/predictions.jsonl',NATIVE/'local_labels.json']
    write_json(root/'freeze.json',dict(source=sources(),parents={p.relative_to(ROOT).as_posix():sha256_file(p) for p in paths},primary=PRIMARY,root_gate=GATE,
        gate='Original >=28/32, each class>=6, native-correct regressions<=1, false-certain unknown<=1; no regression from I100 persistent result. Passing permits separately frozen fresh explicit-mechanism confirmation only.',
        rule='Keep unclear if any compatible world has no failure. Otherwise select the feasible earliest repair with maximum original native root probability, without renormalized confidence claims or fitted thresholds. Ties abstain. Singleton sets reproduce I100.',
        scope='Exploratory standard constrained-prior projection on already observed mechanisms, not a novelty claim or verified causal certificate. Inherits I100 unverified copy/constant assumptions and manual schema. The unconstrained native and relaxed-transition controls remain explicit. No new calls, no benchmark activation.'))
    write_jsonl(root/'decisions.jsonl',pending);write_json(root/'seal.json',dict(decisions_sha256=sha256_file(root/'decisions.jsonl'),freeze_sha256=sha256_file(root/'freeze.json'),authored_labels_read=False))
    changes=sum(r['choices'][PRIMARY]!=r['choices']['repair_persistent'] for r in pending)
    write_json(root/'public_action_audit.json',dict(changed=changes,parent_previously_reported_correct=27,best_possible_correct_without_scoring=min(32,27+changes)))
    print(json.dumps(dict(changed=changes,freeze_sha256=sha256_file(root/'freeze.json'),new_calls=0)))


def score(root,output):
    f=read_json(root/'freeze.json');s=read_json(root/'seal.json')
    if f['source']!=sources() or f['root_gate']!=GATE:raise ValueError('source or gate differs')
    for name,h in f['parents'].items():
        if sha256_file(ROOT/name)!=h:raise ValueError('frozen parent differs')
    if s['decisions_sha256']!=sha256_file(root/'decisions.jsonl') or s['freeze_sha256']!=sha256_file(root/'freeze.json'):raise ValueError('new decision seal differs')
    labels=read_json(NATIVE/'local_labels.json');rows=list(read_jsonl(root/'decisions.jsonl'))
    scored=[{**r,'label':labels[r['trace_id']]['source']} for r in rows];metrics={}
    for method in rows[0]['choices']:
        per={c:sum(r['label']==c and r['choices'][method]==c for r in scored) for c in ('s0001','s0002','s0003','unclear')}
        regress={base:sum(r['choices'][base]==r['label'] and r['choices'][method]!=r['label'] for r in scored) for base in ('native_direct','repair_persistent')}
        false=sum(r['label']=='unclear' and r['choices'][method]!='unclear' for r in scored)
        metrics[method]=dict(n=32,correct=sum(per.values()),per_class=per,regressions=regress,false_certain_unknown=false,
            passed=sum(per.values())>=GATE['root_correct'] and min(per.values())>=GATE['root_per_class'] and regress['native_direct']<=GATE['regressions_from_i72_direct'] and regress['repair_persistent']==0 and false<=GATE['false_certain_unknown'])
    report=dict(primary=PRIMARY,metrics=metrics,fresh_confirmation_allowed=metrics[PRIMARY]['passed'],heldout_allowed=False,new_model_calls=0,scope=f['scope'])
    output.mkdir(parents=True,exist_ok=False);write_jsonl(output/'scored.jsonl',scored);write_json(output/'metrics.json',report);print(json.dumps(report,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('phase',choices=('prepare','score'));p.add_argument('--root',type=Path,required=True);p.add_argument('--output',type=Path)
    a=p.parse_args()
    if a.phase=='prepare':prepare(a.root)
    else:score(a.root,a.output)
