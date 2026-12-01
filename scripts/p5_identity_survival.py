"""A fresh mechanism check for terminal-specific error identity, not a benchmark run."""
import argparse
import json
from pathlib import Path
from p3f_common import ROOT, frozen
from fa_exp.io import read_json, write_json, write_jsonl, sha256_file
from fa_exp.prompts.build import Encoder
from p2_common import body_hash
from p5_context_pilot import sealed_run
from p5_fixed_requests import validate

PRESENCE={
    'yes':'The same specific task-violating operation demonstrably still present at s0003 was already present at the queried earlier step.',
    'no':'A specific task violation is demonstrably present at s0003, but that particular violation was absent at the queried earlier step. A different violation may have been present.',
    'unclear':'The final specific violation, its identity, or its earlier presence cannot be established from the observed operations.'}
GATE=dict(root_correct=28,root_minimum_per_class=6,maximum_root_regressions=1,maximum_false_certain_unknown=1,
    presence_correct=58,presence_per_class=dict(yes=28,no=14,unclear=14),maximum_false_yes=1)


def symbolic_history(variant,corrected_step=None):
    # This is an explicitly authored two-bit structural simulator. It is not an
    # execution of the natural-language task or a real Who&When intervention.
    one=0 if corrected_step==1 else 1
    two=0 if variant=='recur' or corrected_step==2 else one|2
    three=(two&1) if variant=='old' else (two&2) if variant=='new' else (two|1)
    if corrected_step==3:three=0
    return [one,two,three]


def semantic_labels(variant):
    if variant=='unknown':
        return dict(source='unclear',presence={'s0001':'unclear','s0002':'unclear'})
    h=symbolic_history(variant);terminal=h[-1]
    if terminal not in (1,2):raise ValueError('expected a single terminal error identity')
    first=min(i for i in (1,2,3) if symbolic_history(variant,i)[-1]==0)
    return dict(source=f's{first:04d}',presence={f's{i+1:04d}':'yes' if value&terminal else 'no' for i,value in enumerate(h[:2])})


def accepted(answer):
    pp=sorted(answer['probabilities'].values(),reverse=True)
    return answer['choice'] if pp[0]>=.55 and pp[0]-pp[1]>=.15 else 'unclear'


def source_from_answers(one,two):
    second=accepted(two)
    if second=='unclear':return 'unclear',['s0002']
    if second=='no':return 's0003',['s0002']
    first=accepted(one)
    return {'yes':'s0001','no':'s0002','unclear':'unclear'}[first],['s0002','s0001']


def sources():
    return {Path(__file__).name:sha256_file(__file__)}


def prepare(output):
    author=ROOT/'research/fixtures/p5_identity_survival_v1.json';families=read_json(author)
    if len(families)!=8 or any(set(r)!={'family','task','first','both','old','new','restored','recur'} for r in families):
        raise ValueError('fixture schema differs')
    public=[];labels={};cases=[];encoder=Encoder(ROOT/frozen()['prompt_config']['tokenizer_json'])
    root_question=dict(type='choice',instructions=(
        'Identify the earliest source of the specific task-violating behavior demonstrably still present at final step s0003. '
        'Different errors can coexist. Repairing one does not repair another. If a violation was removed and later independently reintroduced, '
        'the new episode starts at that later step. Use the described copying and transformations, not merely the earliest visible mistake. '
        'Choose unclear if the final specific violation or its origin is not demonstrated. Use only the observations; do not invent missing outputs.'),
        criteria={'s0001':'Source is step s0001.','s0002':'Source is step s0002.','s0003':'Source is step s0003.',
                  'unclear':'No determinate source of a demonstrable final violation is established.'})
    for i,row in enumerate(families):
        for j,variant in enumerate(('old','new','recur','unknown')):
            key=f'identity_{4*i+j+1:03d}'
            second=row['restored'] if variant=='recur' else row['both']
            last=row[variant] if variant!='unknown' else 'I ran an external transformation on the preceding result. Its implementation and its output are not included in this log.'
            state='Task:\n'+row['task']+'\n\nObserved trajectory:\ns0001 Producer: '+row['first']+'\ns0002 Transformer: '+second+'\ns0003 Finalizer: '+last+'\n\nObserved handoffs: s0001 -> s0002 -> s0003.'
            public.append(dict(trace_id=key,family=row['family'],state=state));labels[key]=semantic_labels(variant)
            questions={'root':root_question}
            for node in ('s0001','s0002'):
                questions[node]=dict(type='choice',instructions=(f'At earlier step {node}, was the same specific task-violating operation that is demonstrably still present at final s0003 already present? '
                    'Match the particular violating operation, not merely that both steps have some mistake or mention the same task. '
                    'Judge presence at the queried step only: an intervening repair does not change what was present earlier. '
                    'If the final output or transformation is missing, do not assume which earlier mistake survived. Use actual operations over claims of correctness.'),criteria=PRESENCE)
            order=('s0002','s0001','root') if (4*i+j)%2==0 else ('root','s0001','s0002')
            for kind in order:
                qkey='source' if kind=='root' else 'presence'
                req=dict(model='kev-4b',state=state,questions={qkey:questions[kind]})
                n=encoder.count_request(req)
                if n>4096:raise ValueError('mechanism request exceeds budget')
                cases.append(dict(trace_id=key+'__'+kind,parent_id=key,kind=kind,request=req,request_sha256=body_hash(req),input_tokens=n))
    output.mkdir(parents=True,exist_ok=False)
    write_json(output/'public_fixture.json',public);write_json(output/'local_labels.json',labels)
    parent=read_json(ROOT/'results/p5_event_confirmation_v1/native_inputs/plan.json')
    p={**parent,'cases':cases,'source':{**parent['source'],**sources()},'public_fixture_sha256':sha256_file(output/'public_fixture.json')}
    (output/'inputs').mkdir();write_json(output/'inputs/plan.json',p)
    write_json(output/'freeze.json',dict(source=sources(),authoring_sha256=sha256_file(author),public_sha256=sha256_file(output/'public_fixture.json'),
        local_labels_sha256=sha256_file(output/'local_labels.json'),gate=GATE,
        primary='terminal_identity_survival',rule='Read s0002 presence first: no -> source3; yes -> read s0001, yes -> source1, no -> source2; unclear or below old .55/.15 confidence -> unclear.',
        scope='Fresh authored two-error mechanisms. Identity states and minimal repairs follow the declared symbolic simulator, not executed natural-language tasks. All 64 presence queries and 32 direct root controls are actually scheduled; adaptive cost is only an offline replay of this measured bank. No benchmark accuracy claim.'))
    print(json.dumps(dict(traces=32,calls=len(cases),max_tokens=max(c['input_tokens'] for c in cases),plan_sha256=sha256_file(output/'inputs/plan.json'))))


def score(root,output):
    p=read_json(root/'inputs/plan.json');validate(p);f=read_json(root/'freeze.json')
    if f['source']!=sources() or f['gate']!=GATE or sha256_file(root/'public_fixture.json')!=f['public_sha256']:
        raise ValueError('mechanism freeze changed')
    status,raw=sealed_run(root/'run')
    if status['plan_sha256']!=sha256_file(root/'inputs/plan.json') or list(raw)!=[c['trace_id'] for c in p['cases']]:
        raise ValueError('complete mechanism run missing')
    pending=[]
    for c in read_json(root/'public_fixture.json'):
        key=c['trace_id'];answers={n:raw[key+'__'+n]['response']['answers']['presence'] for n in ('s0001','s0002')}
        source,used=source_from_answers(answers['s0001'],answers['s0002'])
        direct=raw[key+'__root']['response']['answers']['source']
        pending.append(dict(trace_id=key,family=c['family'],answers=answers,choices=dict(direct_root=direct['choice'],terminal_identity_survival=source),
            replayed_queries=used,replayed_selected_call_ms=sum(raw[key+'__'+n]['latency_ms'] for n in used)))
    output.mkdir(parents=True,exist_ok=False);write_jsonl(output/'decisions.jsonl',pending)
    write_json(output/'seal.json',dict(decisions_sha256=sha256_file(output/'decisions.jsonl'),prediction_sha256=status['prediction_sha256'],freeze_sha256=sha256_file(root/'freeze.json')))
    if sha256_file(root/'local_labels.json')!=f['local_labels_sha256']:raise ValueError('mechanism labels changed')
    labels=read_json(root/'local_labels.json');scored=[{**r,'label':labels[r['trace_id']]} for r in pending];metrics={}
    for method in pending[0]['choices']:
        per={c:sum(r['label']['source']==c and r['choices'][method]==c for r in scored) for c in ('s0001','s0002','s0003','unclear')}
        regress=sum(r['choices']['direct_root']==r['label']['source'] and r['choices'][method]!=r['label']['source'] for r in scored)
        false_certain=sum(r['label']['source']=='unclear' and r['choices'][method]!='unclear' for r in scored)
        metrics[method]=dict(n=32,correct=sum(per.values()),per_class=per,regressions_from_direct=regress,false_certain_on_unknown=false_certain,
            passed=sum(per.values())>=GATE['root_correct'] and min(per.values())>=GATE['root_minimum_per_class'] and regress<=GATE['maximum_root_regressions'] and false_certain<=GATE['maximum_false_certain_unknown'])
    presence={c:sum(r['label']['presence'][n]==c and r['answers'][n]['choice']==c for r in scored for n in ('s0001','s0002')) for c in PRESENCE}
    false_yes=sum(r['label']['presence'][n]!='yes' and r['answers'][n]['choice']=='yes' for r in scored for n in ('s0001','s0002'))
    presence_pass=sum(presence.values())>=GATE['presence_correct'] and all(presence[k]>=v for k,v in GATE['presence_per_class'].items()) and false_yes<=GATE['maximum_false_yes']
    report=dict(metrics=metrics,presence=dict(n=64,correct=sum(presence.values()),per_class=presence,false_yes=false_yes,passed=presence_pass),
        primary=f['primary'],real_log_component_extension_allowed=presence_pass and metrics[f['primary']]['passed'],
        actual_calls=len(raw),actual_total_call_ms=sum(r['latency_ms'] for r in raw.values()),
        mean_direct_root_ms=sum(raw[r['trace_id']+'__root']['latency_ms'] for r in pending)/32,
        offline_replayed_selected_query_count=sum(len(r['replayed_queries']) for r in pending),
        offline_replayed_mean_selected_ms=sum(r['replayed_selected_call_ms'] for r in pending)/32,
        peak_allocated_mib=max(r['response']['measurement']['peak_vram_mb'] for r in raw.values()),scope=f['scope'])
    write_jsonl(output/'scored.jsonl',scored);write_json(output/'metrics.json',report);print(json.dumps(report,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('phase',choices=('prepare','score'))
    p.add_argument('--output',type=Path,required=True);p.add_argument('--root',type=Path);a=p.parse_args()
    if a.phase=='prepare':prepare(a.output)
    else:score(a.root,a.output)
