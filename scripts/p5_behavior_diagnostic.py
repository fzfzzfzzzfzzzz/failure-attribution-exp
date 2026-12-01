"""Task-contract and executed-behavior ablations with no expected outputs in prompts."""
import argparse
import json
from pathlib import Path
import re
from p3f_common import ROOT,frozen
from fa_exp.io import read_json,read_jsonl,write_json,write_jsonl,sha256_file,digest
from fa_exp.prompts.build import Encoder
from p5_context_pilot import sealed_run
from p5_fixed_requests import validate
from p5_origin_iteration import LABELS
from p5_graph import STATE_BOUNDARY
from p2_common import body_hash


EXEC=ROOT/'results/p5_execution_witness_v1'


def execution_records():
    plan=read_json(EXEC/'inputs/plan.json');status=read_json(EXEC/'run/status.json')
    if (status['status']!='completed_program_execution' or status['own_live_children']
        or status['plan_sha256']!=sha256_file(EXEC/'inputs/plan.json')
        or status['prediction_sha256']!=sha256_file(EXEC/'run/observations.jsonl')):
        raise ValueError('program observations are not sealed')
    outputs={r['id']:r for r in read_jsonl(EXEC/'run/observations.jsonl')}
    grouped={}
    for job in plan['jobs']:
        observation=outputs[job['id']]
        if observation['code_sha256']!=job['code_sha256'] or observation['input_sha256']!=job['input_sha256']:
            raise ValueError('code/input identity mismatch')
        if observation['compilation']['returncode']!=0 or any(r['returncode']!=0 for r in observation['runs']):
            raise ValueError('program did not finish')
        grouped.setdefault(job['trace_id'],[]).append((job,observation))
    return grouped


def task_contract(task):
    # Exact normative source text. Example answers and explanatory notes are excluded.
    core=re.split(r'(?im)^#{1,6}\s*(?:examples?|sample\s+(?:inputs?|outputs?)|notes?)\b',task,maxsplit=1)[0].strip()
    tail=task.split('\n\n')[-1].strip()
    if tail.startswith('Return only') and tail not in core:core+='\n\n'+tail
    return core


def prepare(output):
    grouped=execution_records()
    oldpath=ROOT/'results/p5_path_evidence_v1/dev_inputs/plan.json'
    old=read_json(oldpath);status,rows=sealed_run(oldpath.parent.parent/'dev_run')
    if status['plan_sha256']!=sha256_file(oldpath):raise ValueError('prior input mismatch')
    public={c['trace_id']:c for c in old['cases']}
    encoder=Encoder(ROOT/frozen()['prompt_config']['tokenizer_json'])
    cases=[];details=[]
    for key,programs in grouped.items():
        record=rows[key];oldreq=record['review_calls'][record['review_call_source']['path_review']]['request']
        _,suffix=oldreq['state'].split('\n\nObserved excerpts in execution order:',1)
        task=public[key]['request']['state'].split(STATE_BOUNDARY,1)[0].removeprefix('Task:\n')
        core='Task:\n'+task_contract(task)+'\n\nObserved excerpts in execution order:'+suffix
        first,second=programs[0][0]['step_id'],programs[1][0]['step_id']
        if not {first,second}<=set(public[key]['fixed_pools']['union']):raise ValueError('diagnostic target outside fixed pool')
        appendix=['Observed execution of recorded programs on task-provided input. No expected output is supplied.']
        for i,stdin in enumerate(programs[0][0]['inputs']):
            appendix += [f'Input {i+1}:\n{stdin.strip()}']
            for job,obs in programs:
                if job['step_id'] not in public[key]['fixed_pools']['union']:continue
                appendix += [f'{job["step_id"]} stdout:\n{obs["runs"][i]["stdout"].strip()}']
        states=dict(original=oldreq['state'],contract=core,contract_execution=core+'\n\n'+'\n\n'.join(appendix))
        questions={f'origin_{step}':dict(type='choice',criteria=LABELS,instructions=
            f'Assess step {step} relative to all its preceding observed inputs. Determine whether this step '
            'introduces a distinct consequential error, carries forward an upstream error, corrects it, or '
            'has insufficient evidence. Distinguish correction of one error followed by a different new error. '
            'Actual executable operations and observed outputs take precedence over comments. Use only supplied observations.')
                   for step in (first,second)}
        questions['observed_behavior']=dict(type='choice',instructions=
            f'For the supplied executable input cases only, compare the stdout of {first} and {second}. '
            'Do not claim general program equivalence or judge correctness against a reference answer.',
            criteria={'same':'The supplied observations establish identical stdout on every supplied input.',
                      'changed':'The supplied observations establish different stdout on at least one supplied input.',
                      'unknown':'The supplied observations do not establish whether the stdout agrees.'})
        for variant,state in states.items():
            request=dict(model='kev-4b',state=state,questions=questions)
            tokens=encoder.count_request(request)
            if tokens>4096:raise ValueError(f'budget exceeded: {key} {variant}: {tokens}')
            cases.append(dict(trace_id=key+'__'+variant,parent_id=key,variant=variant,request=request,
                              request_sha256=body_hash(request),input_tokens=tokens))
        details.append(dict(trace_id=key,candidate_pool=public[key]['fixed_pools']['union'],
                            path_suffix_sha256=digest(suffix),first=first,second=second,
                            full_task_tokens=len(encoder.ids(task)),contract_tokens=len(encoder.ids(task_contract(task)))))
    plan=dict(split='dev',tag=old['tag'],checkpoint=old['checkpoint'],p3_protocol_hash=digest(frozen()),budget=4096,
              cases=cases,details=details,source={n:sha256_file(ROOT/'scripts'/n) for n in
                ('p5_fixed_requests.py','p5_origin_iteration.py',Path(__file__).name)},
              execution_plan_sha256=sha256_file(EXEC/'inputs/plan.json'),
              execution_prediction_sha256=sha256_file(EXEC/'run/observations.jsonl'),
              scope='Mechanism diagnosis on one task family, not attribution accuracy or a held-out gate.')
    output.mkdir(parents=True,exist_ok=False);write_json(output/'plan.json',plan)
    print(json.dumps(dict(calls=len(cases),max_tokens=max(c['input_tokens'] for c in cases),details=details,sha256=sha256_file(output/'plan.json'))))


def score(plan_path,run):
    plan=read_json(plan_path);validate(plan);status,rows=sealed_run(run)
    if status['plan_sha256']!=sha256_file(plan_path) or list(rows)!=[c['trace_id'] for c in plan['cases']]:raise ValueError('sealed output differs')
    if (plan['execution_prediction_sha256']!=sha256_file(EXEC/'run/observations.jsonl')
        or plan['execution_plan_sha256']!=sha256_file(EXEC/'inputs/plan.json')):raise ValueError('execution source changed')
    grouped=execution_records()
    results=[]
    for case in plan['cases']:
        observations=grouped[case['parent_id']]
        same=all(a['stdout']==b['stdout'] for a,b in zip(observations[0][1]['runs'],observations[1][1]['runs'],strict=True))
        actual_relation='same' if same else 'changed'
        expected=actual_relation if case['variant']=='contract_execution' else 'unknown'
        answers=rows[case['trace_id']]['response']['answers']
        if set(answers)!=set(case['request']['questions']):raise ValueError('answer keys differ')
        results.append(dict(trace_id=case['trace_id'],variant=case['variant'],answers=answers,
                            actual_stdout_relation=actual_relation,expected_evidence_judgment=expected,
                            relation_correct=answers['observed_behavior']['choice']==expected,
                            latency_ms=rows[case['trace_id']]['latency_ms']))
    write_jsonl(run/'diagnostic.jsonl',results)
    for r in results:
        print(json.dumps(dict(trace_id=r['trace_id'],relation_correct=r['relation_correct'],
                              judgments={k:dict(choice=a['choice'],probabilities=a['probabilities']) for k,a in r['answers'].items()})))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('phase',choices=('prepare','score'))
    p.add_argument('--output',type=Path,required=True);p.add_argument('--plan',type=Path);a=p.parse_args()
    if a.phase=='prepare':prepare(a.output)
    else:score(a.plan,a.output)
