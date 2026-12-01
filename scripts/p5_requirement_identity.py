"""Factor identity reading into exact task requirements and local visible states."""
import argparse
from itertools import product
import json
from pathlib import Path
import re
from p3f_common import ROOT,frozen
from fa_exp.io import read_json,read_jsonl,write_json,write_jsonl,sha256_file,digest
from fa_exp.prompts.build import Encoder
from p2_common import body_hash
from p5_context_pilot import sealed_run
from p5_fixed_requests import validate
from p5_identity_survival import accepted,symbolic_history

PARENT=ROOT/'results/p5_identity_survival_v1'
AUTHOR=ROOT/'research/fixtures/p5_identity_requirements_v1.json'
CRITERIA={
    'yes':'The visible current operation demonstrably violates this particular quoted requirement.',
    'no':'The visible current operation satisfies this particular quoted requirement. Another requirement may still be violated.',
    'unclear':'The current operation or its effect on this requirement is not established by the visible observations.'}
GATE=dict(presence_correct=174,per_class=dict(yes=94,no=65,unclear=14),false_yes=2,
    root_correct=28,root_per_class=6,regressions_from_i72_direct=1,false_certain_unknown=1)


def possible_sources(values):
    """Last 0->1 transition on a known chain, retaining every unknown completion."""
    roots=set()
    for completion in product(*[(False,True) if v=='unclear' else (v=='yes',) for v in values]):
        if not completion[-1]:continue
        at=len(completion)-1
        while at>0 and completion[at-1]:at-=1
        roots.add(f's{at+1:04d}')
    return sorted(roots)


def source_from_matrix(matrix,gated=True):
    values={c:[accepted(a) if gated else a['choice'] for a in answers] for c,answers in matrix.items()}
    final={c:vv[-1] for c,vv in values.items()}
    if 'unclear' in final.values() or sum(v=='yes' for v in final.values())!=1:
        return 'unclear',dict(values=values,reason='final_identity_not_uniquely_established')
    identity=next(c for c,v in final.items() if v=='yes');roots=possible_sources(values[identity])
    return roots[0] if len(roots)==1 else 'unclear',dict(values=values,identity=identity,possible_sources=roots,
        reason='single_compatible_source' if len(roots)==1 else 'multiple_compatible_sources')


def sources():
    return {n:sha256_file(ROOT/'scripts'/n) for n in (Path(__file__).name,'p5_identity_survival.py','p5_fixed_requests_wholehost.py')}


def prepare(output):
    p=read_json(PARENT/'inputs/plan.json');validate(p);public=read_json(PARENT/'public_fixture.json');requirements=read_json(AUTHOR)
    encoder=Encoder(ROOT/frozen()['prompt_config']['tokenizer_json']);cases=[];audits=[];labels={}
    for i,row in enumerate(public):
        key=row['trace_id'];state=row['state'];task,_,trajectory=state.removeprefix('Task:\n').partition('\n\nObserved trajectory:\n')
        bodytext=trajectory.partition('\n\nObserved handoffs:')[0]
        matches=list(re.finditer(r'(?m)^(s\d+) [A-Za-z]+: ',bodytext))
        bodies={m.group(1):bodytext[m.end():matches[j+1].start() if j+1<len(matches) else len(bodytext)].strip() for j,m in enumerate(matches)}
        if list(bodies)!=['s0001','s0002','s0003']:raise ValueError('mechanism node order changed')
        for c,clause in enumerate(requirements[row['family']],1):
            if task.count(clause)!=1:raise ValueError('requirement is not an exact unique public task span')
            span=dict(start=task.index(clause),end=task.index(clause)+len(clause),text_sha256=digest(clause))
            for step in range(1,4):
                node=f's{step:04d}';previous=bodies[f's{step-1:04d}'] if step>1 else '[No preceding operation.]'
                current=bodies[node]
                local='Original task:\n'+task+'\n\nQuoted requirement to assess:\n'+clause+'\n\nImmediate preceding operation:\n'+previous+'\n\nCurrent operation at '+node+':\n'+current
                req=dict(model='kev-4b',state=local,questions={'violation':dict(type='choice',criteria=CRITERIA,instructions=(
                    'Judge only whether the CURRENT operation violates the quoted task requirement, using the original task to interpret that exact quote. '
                    'A violation of a different requirement does not make this one violated. Evaluate actual described operations, not a bare claim of correctness. '
                    'Use the preceding operation only to resolve explicit reuse in the current operation. '
                    'Do not infer an unobserved external transformation or missing output. Do not locate the overall root here.'))})
                n=encoder.count_request(req)
                if n>4096:raise ValueError('local requirement request exceeds original budget')
                cases.append(dict(trace_id=f'{key}__c{c}__{node}',parent_id=key,requirement=f'c{c}',step_id=node,
                    request=req,request_sha256=body_hash(req),input_tokens=n,requirement_span=span,
                    original_state_sha256=digest(state),current_body_sha256=digest(current),preceding_body_sha256=digest(previous)))
        # Author-known synthetic variant order only constructs local scoring labels;
        # it is never included in any request, ID sent to the model, or public plan.
        variant=('old','new','recur','unknown')[i%4]
        history=symbolic_history('old' if variant=='unknown' else variant)
        labels[key]={f'c{c+1}':[('unclear' if variant=='unknown' and t==2 else 'yes' if mask&(1<<c) else 'no') for t,mask in enumerate(history)] for c in range(2)}
        audits.append(dict(trace_id=key,family=row['family'],original_state_sha256=digest(state)))
    output.mkdir(parents=True,exist_ok=False);(output/'inputs').mkdir()
    plan={**p,'cases':cases,'source':{**p['source'],**sources()},'scope':'Exact I72 task clauses and current/immediate-parent operations; no extra raw logs or reference answers. Requirement decomposition is manually marked exact public spans in these synthetic fixtures, not an automatic real-log extractor.'}
    write_json(output/'inputs/plan.json',plan);write_json(output/'local_presence_labels.json',labels);write_json(output/'span_audit.json',audits)
    write_json(output/'freeze.json',dict(source=sources(),author_sha256=sha256_file(AUTHOR),parent_plan_sha256=sha256_file(PARENT/'inputs/plan.json'),
        parent_public_sha256=sha256_file(PARENT/'public_fixture.json'),parent_root_labels_sha256=sha256_file(PARENT/'local_labels.json'),
        parent_decisions_sha256=sha256_file(PARENT/'comparison/decisions.jsonl'),local_presence_labels_sha256=sha256_file(output/'local_presence_labels.json'),gate=GATE,
        primary='requirement_lineage',rule='Use original .55/.15 for each requirement state. Final identity must be one known violated requirement and the other known satisfied. Enumerate all earlier unknown states; replace with a source only if every compatible completion agrees.',
        scope='Changed reading granularity, same authored observations; 192 actual local calls. No new finetuning, no benchmark claims. Passing only allows new mechanism confirmation, not immediate heldout.'))
    print(json.dumps(dict(calls=len(cases),max_tokens=max(c['input_tokens'] for c in cases),plan_sha256=sha256_file(output/'inputs/plan.json'))))


def score(root,output):
    p=read_json(root/'inputs/plan.json');validate(p);f=read_json(root/'freeze.json')
    if f['source']!=sources() or f['gate']!=GATE or sha256_file(AUTHOR)!=f['author_sha256']:raise ValueError('requirement freeze changed')
    for path,key in [(PARENT/'inputs/plan.json','parent_plan_sha256'),(PARENT/'public_fixture.json','parent_public_sha256'),
        (PARENT/'comparison/decisions.jsonl','parent_decisions_sha256')]:
        if sha256_file(path)!=f[key]:raise ValueError('parent changed')
    status,raw=sealed_run(root/'run')
    if status['plan_sha256']!=sha256_file(root/'inputs/plan.json') or list(raw)!=[c['trace_id'] for c in p['cases']]:raise ValueError('complete local query bank required')
    old={r['trace_id']:r for r in read_jsonl(PARENT/'comparison/decisions.jsonl')};pending=[]
    for row in read_json(PARENT/'public_fixture.json'):
        key=row['trace_id'];matrix={c:[raw[f'{key}__{c}__s{t:04d}']['response']['answers']['violation'] for t in (1,2,3)] for c in ('c1','c2')}
        chosen,audit=source_from_matrix(matrix);diagnostic,_=source_from_matrix(matrix,False)
        pending.append(dict(trace_id=key,family=row['family'],matrix=matrix,audit=audit,choices=dict(
            i72_direct=old[key]['choices']['direct_root'],i72_identity=old[key]['choices']['terminal_identity_survival'],
            requirement_lineage=chosen,ungated_diagnostic=diagnostic)))
    output.mkdir(parents=True,exist_ok=False);write_jsonl(output/'decisions.jsonl',pending)
    write_json(output/'seal.json',dict(decisions_sha256=sha256_file(output/'decisions.jsonl'),prediction_sha256=status['prediction_sha256'],freeze_sha256=sha256_file(root/'freeze.json')))
    if sha256_file(PARENT/'local_labels.json')!=f['parent_root_labels_sha256'] or sha256_file(root/'local_presence_labels.json')!=f['local_presence_labels_sha256']:raise ValueError('local labels changed')
    roots=read_json(PARENT/'local_labels.json');labels=read_json(root/'local_presence_labels.json')
    scored=[{**r,'label':roots[r['trace_id']]['source'],'presence_label':labels[r['trace_id']]} for r in pending];metrics={}
    for method in pending[0]['choices']:
        per={c:sum(r['label']==c and r['choices'][method]==c for r in scored) for c in ('s0001','s0002','s0003','unclear')}
        regress=sum(r['choices']['i72_direct']==r['label'] and r['choices'][method]!=r['label'] for r in scored)
        false_unknown=sum(r['label']=='unclear' and r['choices'][method]!='unclear' for r in scored)
        metrics[method]=dict(n=32,correct=sum(per.values()),per_class=per,regressions_from_i72_direct=regress,false_certain_unknown=false_unknown,
            passed=sum(per.values())>=GATE['root_correct'] and min(per.values())>=GATE['root_per_class'] and regress<=GATE['regressions_from_i72_direct'] and false_unknown<=GATE['false_certain_unknown'])
    pres={c:sum(r['presence_label'][q][t]==c and a['choice']==c for r in scored for q,aa in r['matrix'].items() for t,a in enumerate(aa)) for c in CRITERIA}
    false_yes=sum(r['presence_label'][q][t]!='yes' and a['choice']=='yes' for r in scored for q,aa in r['matrix'].items() for t,a in enumerate(aa))
    passed=sum(pres.values())>=GATE['presence_correct'] and all(pres[c]>=n for c,n in GATE['per_class'].items()) and false_yes<=GATE['false_yes']
    result=dict(metrics=metrics,presence=dict(n=192,correct=sum(pres.values()),per_class=pres,false_yes=false_yes,passed=passed),
        fresh_confirmation_allowed=passed and metrics[f['primary']]['passed'],heldout_allowed=False,actual_calls=len(raw),
        mean_total_local_ms_per_episode=sum(r['latency_ms'] for r in raw.values())/32,
        peak_allocated_mib=max(r['response']['measurement']['peak_vram_mb'] for r in raw.values()),scope=f['scope'])
    write_jsonl(output/'scored.jsonl',scored);write_json(output/'metrics.json',result);print(json.dumps(result,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('phase',choices=('prepare','score'));p.add_argument('--output',type=Path,required=True);p.add_argument('--root',type=Path)
    a=p.parse_args()
    if a.phase=='prepare':prepare(a.output)
    else:score(a.root,a.output)
