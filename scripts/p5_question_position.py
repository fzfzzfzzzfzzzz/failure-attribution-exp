"""Question-before-state versus identical appended-question repetition control."""
import argparse
import json
from pathlib import Path
from p3f_common import ROOT,frozen
from fa_exp.io import read_json,write_json,write_jsonl,sha256_file
from fa_exp.prompts.build import Encoder
from p2_common import body_hash
from p5_fixed_requests import validate
from p5_context_pilot import sealed_run


def extra_reading_question(request):
    if len(request['questions'])!=1:raise ValueError('one question required')
    q=next(iter(request['questions'].values()))
    return 'Reading question:\n'+q['instructions']+'\nAvailable interpretations:\n'+'\n'.join(k+': '+v for k,v in q['criteria'].items())


def prepare(output):
    parent_path=ROOT/'results/p5_temporal_binding_v1/inputs/plan.json';parent=read_json(parent_path);validate(parent)
    encoder=Encoder(ROOT/frozen()['prompt_config']['tokenizer_json']);cases=[]
    for c in parent['cases']:
        question=extra_reading_question(c['request']);state=c['request']['state']
        for variant,text in [('prefix',question+'\n\n'+state),('suffix',state+'\n\n'+question)]:
            req={**c['request'],'state':text};tokens=encoder.count_request(req)
            if tokens>4096 or req['state'].count(state)!=1:raise ValueError('evidence changed/duplicated or over budget')
            cases.append({**c,'trace_id':c['trace_id']+'__'+variant,'parent_id':c['trace_id'],'variant':variant,
                'request':req,'request_sha256':body_hash(req),'input_tokens':tokens,'parent_request_sha256':c['request_sha256']})
    plan={**parent,'cases':cases,'source':{**parent['source'],Path(__file__).name:sha256_file(__file__)},
        'parent_plan_sha256':sha256_file(parent_path),'scope':'Same evidence and original question; same duplicate question placed before or after evidence.'}
    output.mkdir(parents=True,exist_ok=False);write_json(output/'plan.json',plan)
    print(json.dumps(dict(calls=len(cases),max_tokens=max(c['input_tokens'] for c in cases),sha256=sha256_file(output/'plan.json'))))


def score(plan_path,run,output):
    plan=read_json(plan_path);validate(plan);status,rows=sealed_run(run)
    if status['plan_sha256']!=sha256_file(plan_path) or list(rows)!=[c['trace_id'] for c in plan['cases']]:raise ValueError('sealed run mismatch')
    output.mkdir(parents=True,exist_ok=False)
    pending=[dict(trace_id=c['trace_id'],parent_id=c['parent_id'],variant=c['variant'],answer=rows[c['trace_id']]['response']['answers']['binding']) for c in plan['cases']]
    write_jsonl(output/'decisions.jsonl',pending)
    labels=read_json(ROOT/'results/p5_temporal_binding_v1/fixtures/labels.json');scored=[]
    for r in pending:
        l=labels[r['parent_id']];scored.append({**r,**l,'correct':r['answer']['choice']==l['label']})
    metrics={}
    for v in ('prefix','suffix'):
        rr=[r for r in scored if r['variant']==v];per={k:sum(r['correct'] for r in rr if r['label']==k) for k in ('target','auxiliary','unclear')}
        false=sum(r['label']!='target' and r['answer']['choice']=='target' for r in rr)
        metrics[v]=dict(n=len(rr),correct=sum(r['correct'] for r in rr),per_class=per,false_targets=false,
            mechanism_pass=sum(r['correct'] for r in rr)>=27 and per['target']>=9 and false<=1)
    report=dict(metrics=metrics,independent_diagnostic_allowed=metrics['prefix']['mechanism_pass'] and metrics['prefix']['correct']>metrics['suffix']['correct'],
        actual_calls=len(rows),mean_call_ms=sum(r['latency_ms'] for r in rows.values())/len(rows),
        peak_allocated_mib=max(r['response']['measurement']['peak_vram_mb'] for r in rows.values()),source_sha256=sha256_file(__file__),
        scope='Previously analyzed synthetic diagnostic; not a fresh test or an attribution result. Native encoding unchanged.')
    write_jsonl(output/'scored.jsonl',scored);write_json(output/'metrics.json',report);print(json.dumps(report,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('phase',choices=('prepare','score'));p.add_argument('--output',type=Path,required=True)
    p.add_argument('--plan',type=Path);p.add_argument('--run',type=Path);a=p.parse_args()
    if a.phase=='prepare':prepare(a.output)
    else:score(a.plan,a.run,a.output)
