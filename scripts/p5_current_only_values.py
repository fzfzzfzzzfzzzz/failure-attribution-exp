"""Isolate predecessor-context interference in literal current-value reading."""
import argparse
import copy
import json
from pathlib import Path
from p3f_common import ROOT,frozen
from fa_exp.io import read_json,read_jsonl,write_json,write_jsonl,sha256_file
from fa_exp.prompts.build import Encoder
from p2_common import body_hash
from p5_fixed_requests import validate
from p5_context_pilot import sealed_run
from p5_literal_value_control import as_requirement
from p5_identity_survival import accepted
from p5_query_synergy_control import replay

PARENT=ROOT/'results/p5_visibility_query_control_v1'
ALIGNMENT=ROOT/'results/p5_generic_value_control_v1/inputs/plan.json'
DIRECTORIES={'old':'p5_literal_value_v1','fresh':'p5_fresh_repair_stress_v2','confirm':'p5_selective_confirmation_v1'}
METHODS=('current_only_when_overwrite','current_only_every_later_step')
GATE=dict(minimum_correct={'old':30,'fresh':47,'confirm':30},maximum_parent_correct_harms=0,
          maximum_false_certain_unknown=0,minimum_total_rescues=1)


def current_only(state,step):
    preceding='\n\nImmediate preceding operation:\n';current=f'\n\nCurrent operation at {step}:\n'
    if state.count(preceding)!=1 or state.count(current)!=1 or state.index(preceding)>state.index(current):
        raise ValueError('ambiguous public operation boundaries')
    return state[:state.index(preceding)]+state[state.index(current):]


def sources():
    return {n:sha256_file(ROOT/'scripts'/n) for n in (Path(__file__).name,
        'p5_literal_value_control.py','p5_identity_survival.py','p5_query_synergy_control.py','p5_fixed_requests_wholehost.py')}


def prepare(root):
    alignment=read_json(ALIGNMENT);validate(alignment)
    originals={g:{c['trace_id']:c for c in read_json(ROOT/'results'/d/'inputs/plan.json')['cases']} for g,d in DIRECTORIES.items()}
    encoder=Encoder(ROOT/frozen()['prompt_config']['tokenizer_json']);cases=[]
    for c in alignment['cases']:
        old=originals[c['group']][c['trace_id'].partition('__')[2]]
        if c['paired_request_sha256']!=old['request_sha256']:raise ValueError('original literal request differs')
        new=copy.deepcopy(c);new['reuse_first_step']=c['step_id']=='s0001'
        request=copy.deepcopy(old['request'])
        request['state']=current_only(request['state'],c['step_id'])
        if request['questions']!=old['request']['questions']:raise ValueError('question changed')
        skip=c['public_visibility_guard'] or new['reuse_first_step']
        new.update(request=None if skip else request,request_sha256=None if skip else body_hash(request),
                   input_tokens=0 if skip else encoder.count_request(request))
        if new['input_tokens']>alignment['budget']:raise ValueError('unchanged budget exceeded')
        cases.append(new)
    plan={**alignment,'cases':cases,'source':{**alignment['source'],**sources()},
        'scope':'Component context ablation on observed mechanisms: same original literal-value question, options and order, public task, requirement and current operation. Remove ONLY the immediate preceding operation block for later steps. First-step answers and I113 visibility guards reused. No new evidence or task answers. Original P3 ownership and native priors are fixed.'}
    root.mkdir(parents=True,exist_ok=False);(root/'inputs').mkdir();write_json(root/'inputs/plan.json',plan)
    parents=[ALIGNMENT,PARENT/'decisions.jsonl',PARENT/'seal.json',PARENT/'comparison/scored.jsonl']
    for d in DIRECTORIES.values():parents.extend(ROOT/'results'/d/p for p in ('inputs/plan.json','run/status.json','run/predictions.jsonl'))
    write_json(root/'freeze.json',dict(source=sources(),gate=GATE,methods=METHODS,primary=METHODS[0],
        parents={p.relative_to(ROOT).as_posix():sha256_file(p) for p in parents},plan_sha256=sha256_file(root/'inputs/plan.json'),scope=plan['scope'],
        rule='Primary uses the new value reading only where the frozen accepted property ownership is overwrite; inherit/unknown uses the original value. Control uses new reading at every later unguarded step. Keep I113 acceptance, guard, native root prior and I112 query policy. A mistaken ownership can choose a wrong context; report all original-correct harms. This diagnoses whether predecessor context interferes with explicit overwrites, not whether deleting context is generally safe.',
        costs='All new component calls measured. Primary needs ownership before choosing value context; existing operation reads and original values are not free. No full adaptive end-to-end latency claim from this bank or original I114 order. Any new online scheduler needs separate execution validation.',
        interpretation='All observed manual-schema mechanisms. Gate only diagnoses interface improvement, never authorizes real heldout. Current-only ablation changes this internal reader state and is reported as such; original benchmark prompts, candidates and path evidence remain frozen. No finetuning.'))
    print(json.dumps(dict(records=len(cases),actual_calls=sum(c['request'] is not None for c in cases),
        first_step_reuse=sum(c['reuse_first_step'] for c in cases),visibility_guards=sum(bool(c['public_visibility_guard']) for c in cases),
        plan_sha256=sha256_file(root/'inputs/plan.json'),freeze_sha256=sha256_file(root/'freeze.json'))))


def score(root,output):
    f=read_json(root/'freeze.json');plan=read_json(root/'inputs/plan.json');validate(plan)
    if f['source']!=sources() or f['gate']!=GATE or f['plan_sha256']!=sha256_file(root/'inputs/plan.json'):raise ValueError('frozen control differs')
    for p,h in f['parents'].items():
        if sha256_file(ROOT/p)!=h:raise ValueError('parent differs')
    status,raw=sealed_run(root/'run')
    if status['plan_sha256']!=f['plan_sha256'] or list(raw)!=[c['trace_id'] for c in plan['cases']]:raise ValueError('complete run required')
    banks={g:sealed_run(ROOT/'results'/d/'run')[1] for g,d in DIRECTORIES.items()}
    cases={(c['group'],c['parent_id'],c['requirement'],c['step_id']):c for c in plan['cases']};pending=[]
    for r in read_jsonl(PARENT/'decisions.jsonl'):
        group,key=r['group'],r['trace_id'];old=[];new=[];changed=[]
        for q,row in enumerate(r['guarded_value_answers'],1):
            oldrow=[];newrow=[]
            for t in range(1,len(row)+1):
                c=cases[(group,key,f'c{q}',f's{t:04d}')]
                cid=c['trace_id'].partition('__')[2];rr=banks[group][cid]
                original=as_requirement(rr['response']['answers']['property_value'],c['required'])
                actual=raw[c['trace_id']]['response']
                if c['public_visibility_guard']:
                    original=dict(choice='unclear',probabilities=dict(yes=0.,no=0.,unclear=1.));a=copy.deepcopy(original)
                    if actual is not None:raise ValueError('guard unexpectedly queried')
                elif c['reuse_first_step']:
                    a=copy.deepcopy(original)
                    if actual is not None:raise ValueError('first step unexpectedly re-read')
                else:
                    if actual is None:raise ValueError('missing later-step reading')
                    a=as_requirement(actual['answers']['property_value'],c['required'])
                oldrow.append(accepted(original));newrow.append(accepted(a))
                changed.append(dict(property=f'c{q}',step_id=f's{t:04d}',old=original,new=a,
                    use_new_primary=t>1 and r['ownership_answers'][q-1][t-2]=='overwrite' and not c['public_visibility_guard']))
            old.append(oldrow);new.append(newrow)
        if old!=r['guarded_value_answers']:raise ValueError('original guarded values differ')
        conditional=[[new[q][t] if t>0 and r['ownership_answers'][q][t-1]=='overwrite' else old[q][t] for t in range(len(row))] for q,row in enumerate(old)]
        methods={m:replay(v,r['ownership_answers'],r['prior']['probabilities'],'source_then_world') for m,v in zip(METHODS,(conditional,new),strict=True)}
        pending.append(dict(trace_id=key,group=group,previous=r['result']['choice'],readings=changed,methods=methods))
    output.mkdir(parents=True,exist_ok=False);write_jsonl(output/'decisions.jsonl',pending)
    write_json(output/'seal.json',dict(decisions_sha256=sha256_file(output/'decisions.jsonl'),prediction_sha256=status['prediction_sha256'],labels_read=False))
    labels={(r['group'],r['trace_id']):r for r in read_jsonl(PARENT/'comparison/scored.jsonl')}
    rows=[dict(**r,label=labels[(r['group'],r['trace_id'])]['label']) for r in pending];metrics={}
    for method in METHODS:
        groups={}
        for g,n in GATE['minimum_correct'].items():
            rr=[r for r in rows if r['group']==g]
            groups[g]=dict(n=len(rr),correct=sum(r['methods'][method]['choice']==r['label'] for r in rr),
                parent_correct_harms=sum(r['previous']==r['label'] and r['methods'][method]['choice']!=r['label'] for r in rr),
                rescues=sum(r['previous']!=r['label'] and r['methods'][method]['choice']==r['label'] for r in rr),
                false_certain_unknown=sum(r['label']=='unclear' and r['methods'][method]['choice']!='unclear' for r in rr))
        passed=all(groups[g]['correct']>=n and groups[g]['parent_correct_harms']==0 and groups[g]['false_certain_unknown']==0 for g,n in GATE['minimum_correct'].items()) and sum(v['rescues'] for v in groups.values())>=1
        metrics[method]=dict(groups=groups,exploratory_component_gate_passed=passed)
    report=dict(metrics=metrics,new_actual_model_calls=sum(c['response'] is not None for c in raw.values()),
        mean_new_bank_ms=sum(c['latency_ms'] for c in raw.values())/len(rows),
        peak_allocated_mib=max(c['response']['measurement']['peak_vram_mb'] for c in raw.values() if c['response']),
        heldout_allowed=False,scope=f['scope'],costs=f['costs'],interpretation=f['interpretation'])
    write_jsonl(output/'scored.jsonl',rows);write_json(output/'metrics.json',report);print(json.dumps(report,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('phase',choices=('prepare','score'));p.add_argument('--root',type=Path,required=True);p.add_argument('--output',type=Path)
    a=p.parse_args()
    if a.phase=='prepare':prepare(a.root)
    else:score(a.root,a.output)
