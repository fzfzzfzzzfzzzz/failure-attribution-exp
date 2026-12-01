"""Checkpoint-only control for current-value reading with fixed P3 downstream facts."""
import argparse
import copy
import json
from pathlib import Path
from p3f_common import ROOT
from fa_exp.io import read_json,read_jsonl,write_json,write_jsonl,sha256_file
from p5_fixed_requests import validate
from p5_context_pilot import sealed_run
from p5_literal_value_control import as_requirement
from p5_identity_survival import accepted
from p5_query_synergy_control import replay

PARENT=ROOT/'results/p5_visibility_query_control_v1'
INTERFACE=ROOT/'results/p5_generic_value_control_v1'
STOCK=ROOT/'results/p5_target_binding_stock_v1/inputs/plan.json'
DIRECTORIES={'old':'p5_literal_value_v1','fresh':'p5_fresh_repair_stress_v2','confirm':'p5_selective_confirmation_v1'}
GATE=dict(minimum_correct={'old':30,'fresh':47,'confirm':30},maximum_parent_correct_harms=0,
    maximum_false_certain_unknown=0,minimum_total_rescues=1)


def sources():
    return {n:sha256_file(ROOT/'scripts'/n) for n in (Path(__file__).name,'p5_literal_value_control.py',
        'p5_identity_survival.py','p5_query_synergy_control.py','p5_fixed_requests_wholehost.py')}


def prepare(root):
    # I116 contributes ONLY public case alignment and visibility guard, never its
    # alternate question or future predictions. Restore every original request.
    paired=read_json(INTERFACE/'inputs/plan.json');validate(paired)
    stock=read_json(STOCK)
    if stock['tag']!='zs_unmerged':raise ValueError('original Kev control required')
    originals={g:{c['trace_id']:c for c in read_json(ROOT/'results'/d/'inputs/plan.json')['cases']} for g,d in DIRECTORIES.items()}
    cases=[]
    for c in paired['cases']:
        original=originals[c['group']][c['trace_id'].partition('__')[2]]
        if original['request_sha256']!=c['paired_request_sha256']:raise ValueError('original request hash differs')
        new=copy.deepcopy(c)
        for k in ('request','request_sha256','input_tokens'):
            new[k]=original[k] if not c['public_visibility_guard'] else (0 if k=='input_tokens' else None)
        if new['request'] is not None and new['request']!=original['request']:raise ValueError('checkpoint-only control changed question')
        cases.append(new)
    plan={**paired,'tag':stock['tag'],'checkpoint':stock['checkpoint'],'cases':cases,
        'source':{**paired['source'],**sources()},
        'scope':'Exactly the original I97/I102/I109 concrete-value requests and candidate order, with the same I113 public visibility guard. Only current-value reader checkpoint changes from P3 to original Kev. P3 operation facts and root priors are reused; this is not an all-stock algorithm.'}
    root.mkdir(parents=True,exist_ok=False);(root/'inputs').mkdir();write_json(root/'inputs/plan.json',plan)
    parents=[STOCK,INTERFACE/'inputs/plan.json',PARENT/'decisions.jsonl',PARENT/'seal.json',PARENT/'comparison/scored.jsonl']
    parents.extend(ROOT/'results'/d/'inputs/plan.json' for d in DIRECTORIES.values())
    write_json(root/'freeze.json',dict(source=sources(),gate=GATE,parents={p.relative_to(ROOT).as_posix():sha256_file(p) for p in parents},
        plan_sha256=sha256_file(root/'inputs/plan.json'),original_checkpoint=stock['checkpoint'],scope=plan['scope'],
        purpose='Determine whether remaining current-value errors reflect P3 adaptation or persist in original Kev. Existing stock ownership/identity controls do not settle this exact interface. Report value accuracy and downstream source separately. No finetuning; same observed mechanisms; no benchmark heldout permission. New value-bank latency is not full adaptive end-to-end cost, and dual-checkpoint deployment overhead must not be hidden.'))
    print(json.dumps(dict(records=len(cases),actual_calls=sum(c['request'] is not None for c in cases),guarded=sum(c['request'] is None for c in cases),plan_sha256=sha256_file(root/'inputs/plan.json'),freeze_sha256=sha256_file(root/'freeze.json'))))


def score(root,output):
    f=read_json(root/'freeze.json');plan=read_json(root/'inputs/plan.json');validate(plan)
    if f['source']!=sources() or f['gate']!=GATE or f['plan_sha256']!=sha256_file(root/'inputs/plan.json') or plan['checkpoint']!=f['original_checkpoint'] or plan['tag']!='zs_unmerged':raise ValueError('frozen control differs')
    for p,h in f['parents'].items():
        if sha256_file(ROOT/p)!=h:raise ValueError('parent differs')
    status,raw=sealed_run(root/'run')
    if status['plan_sha256']!=f['plan_sha256'] or list(raw)!=[c['trace_id'] for c in plan['cases']]:raise ValueError('complete control required')
    bycase={(c['group'],c['parent_id'],c['requirement'],c['step_id']):c for c in plan['cases']};pending=[]
    for r in read_jsonl(PARENT/'decisions.jsonl'):
        matrix=[]
        for q,row in enumerate(r['guarded_value_answers'],1):
            aa=[]
            for t in range(1,len(row)+1):
                c=bycase[(r['group'],r['trace_id'],f'c{q}',f's{t:04d}')];response=raw[c['trace_id']]['response']
                aa.append(as_requirement(response['answers']['property_value'],c['required']) if response else dict(choice='unclear',probabilities=dict(yes=0.,no=0.,unclear=1.)))
            matrix.append(aa)
        values=[[accepted(a) for a in row] for row in matrix]
        result=replay(values,r['ownership_answers'],r['prior']['probabilities'],'source_then_world')
        pending.append(dict(trace_id=r['trace_id'],group=r['group'],previous=r['result']['choice'],matrix=matrix,values=values,result=result))
    output.mkdir(parents=True,exist_ok=False);write_jsonl(output/'decisions.jsonl',pending)
    write_json(output/'seal.json',dict(decisions_sha256=sha256_file(output/'decisions.jsonl'),prediction_sha256=status['prediction_sha256'],labels_read=False))
    labels={(r['group'],r['trace_id']):r for r in read_jsonl(PARENT/'comparison/scored.jsonl')}
    old={r['trace_id']:r for r in read_jsonl(ROOT/'results/p5_literal_value_v1/comparison/scored.jsonl')}
    fresh=read_json(ROOT/'results/p5_fresh_repair_stress_v2/local_labels.json');confirm=read_json(ROOT/'results/p5_selective_confirmation_v1/local_labels.json')
    rows=[dict(**r,label=labels[(r['group'],r['trace_id'])]['label'],variant=labels[(r['group'],r['trace_id'])]['variant']) for r in pending];values=[]
    for r in rows:
        g,key=r['group'],r['trace_id']
        for q,row in enumerate(r['matrix']):
            for t,a in enumerate(row):
                if g=='old':truth=old[key]['presence_labels'][f'c{q+1}'][t]
                elif g=='fresh':truth=fresh[key]['presence'][f'c{q+1}'][t]
                else:truth='unclear' if confirm[key]['history'][t] is None else 'yes' if confirm[key]['history'][t][q] else 'no'
                values.append(dict(group=g,trace_id=key,property=f'c{q+1}',step_id=f's{t+1:04d}',label=truth,answer=a))
    groups={}
    for g,n in GATE['minimum_correct'].items():
        rr=[r for r in rows if r['group']==g];vv=[r for r in values if r['group']==g]
        groups[g]=dict(n=len(rr),correct=sum(r['result']['choice']==r['label'] for r in rr),
            parent_correct_harms=sum(r['previous']==r['label'] and r['result']['choice']!=r['label'] for r in rr),
            rescues=sum(r['previous']!=r['label'] and r['result']['choice']==r['label'] for r in rr),
            false_certain_unknown=sum(r['label']=='unclear' and r['result']['choice']!='unclear' for r in rr),
            value_n=len(vv),value_argmax_correct=sum(r['answer']['choice']==r['label'] for r in vv),
            value_accepted_correct=sum(accepted(r['answer'])==r['label'] for r in vv),
            mean_full_new_value_bank_ms=sum(v['latency_ms'] for k,v in raw.items() if k.startswith(g+'__'))/len(rr))
    passed=all(groups[g]['correct']>=n and groups[g]['parent_correct_harms']==0 and groups[g]['false_certain_unknown']==0 for g,n in GATE['minimum_correct'].items()) and sum(r['rescues'] for r in groups.values())>=1
    result=dict(groups=groups,exploratory_control_gate_passed=passed,actual_new_calls=sum(r['response'] is not None for r in raw.values()),
        deterministic_guard_records=sum(r['response'] is None for r in raw.values()),
        peak_allocated_mib=max(r['response']['measurement']['peak_vram_mb'] for r in raw.values() if r['response']),heldout_allowed=False,scope=f['scope'],purpose=f['purpose'])
    write_jsonl(output/'scored.jsonl',rows);write_jsonl(output/'value_scored.jsonl',values);write_json(output/'metrics.json',result)
    print(json.dumps(result,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('phase',choices=('prepare','score'));p.add_argument('--root',type=Path,required=True);p.add_argument('--output',type=Path)
    a=p.parse_args()
    if a.phase=='prepare':prepare(a.root)
    else:score(a.root,a.output)
