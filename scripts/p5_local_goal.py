"""Local source-anchored goal checks; graph and selection remain outside the reader."""
import argparse
import json
from pathlib import Path
import re
from p3f_common import ROOT,frozen
from fa_exp.io import read_json,write_json,sha256_file,digest
from fa_exp.prompts.build import Encoder
from p2_common import body_hash
from p5_task_fidelity import CRITERIA,INSTRUCTION
from p5_goal_preservation import score as score_parent
from p5_fixed_requests import validate


BOUNDARY='\n\nObserved excerpts in execution order:'
PATH='\n\nInferred producer-to-consumer dependencies.'


def extract(state,step):
    if not state.startswith('Task:\n') or state.count(BOUNDARY)!=1 or state.count(PATH)!=1:raise ValueError('public state boundaries differ')
    task_start=len('Task:\n');task_end=state.index(BOUNDARY);path_start=state.index(PATH)
    headers=list(re.finditer(r'(?m)^(s\d+) \| Agent [^\n]+\n',state[:path_start]))
    found=[i for i,h in enumerate(headers) if h[1]==step]
    if len(found)!=1:raise ValueError('target body missing or ambiguous')
    i=found[0];node_start=headers[i].end();node_end=headers[i+1].start() if i+1<len(headers) else path_start
    task=state[task_start:task_end];body=state[node_start:node_end]
    return task,body,dict(original_state_sha256=digest(state),task_span=[task_start,task_end],node_span=[node_start,node_end],
                          task_sha256=digest(task),node_sha256=digest(body))


def prepare(output):
    gate=read_json(ROOT/'results/p5_task_fidelity_v1/comparison/metrics.json')
    if not gate['development_extension_allowed']:raise ValueError('local mechanism gate failed')
    path=ROOT/'results/p5_goal_preservation_v1/inputs/plan.json';parent=read_json(path);validate(parent)
    encoder=Encoder(ROOT/frozen()['prompt_config']['tokenizer_json']);cases=[]
    for c in parent['cases']:
        task,body,audit=extract(c['request']['state'],c['step_id'])
        req=dict(model='kev-4b',state='Original task:\n'+task+'\n\nDelegated request:\n'+body,
            questions={'fidelity':dict(type='choice',instructions=INSTRUCTION,criteria=CRITERIA)})
        tokens=encoder.count_request(req)
        if tokens>4096:raise ValueError('local untruncated request over budget')
        cases.append({**c,'request':req,'request_sha256':body_hash(req),'input_tokens':tokens,'span_audit':audit,
                      'full_request_sha256':c['request_sha256']})
    plan={**parent,'cases':cases,'source':{**parent['source'],Path(__file__).name:sha256_file(__file__)},
        'parent_plan_sha256':sha256_file(path),'reading_mode':'exact local task and request; full frozen graph remains in deterministic eligibility and selection'}
    output.mkdir(parents=True,exist_ok=False);write_json(output/'plan.json',plan)
    print(json.dumps(dict(calls=len(cases),max_tokens=max(c['input_tokens'] for c in cases),total_tokens=sum(c['input_tokens'] for c in cases),sha256=sha256_file(output/'plan.json'))))


def score(plan,run,output):
    score_parent(plan,run,output)
    p=read_json(plan);report=read_json(output/'metrics.json');report.update(source=p['source'],reading_mode=p['reading_mode'],parent_plan_sha256=p['parent_plan_sha256'])
    write_json(output/'metrics.json',report)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('phase',choices=('prepare','score'));p.add_argument('--output',type=Path,required=True);p.add_argument('--plan',type=Path);p.add_argument('--run',type=Path);a=p.parse_args()
    if a.phase=='prepare':prepare(a.output)
    else:score(a.plan,a.run,a.output)
