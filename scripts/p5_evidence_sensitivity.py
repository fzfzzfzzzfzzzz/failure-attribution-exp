"""Readout sensitivity to candidate bodies, keeping task, candidates and graph fixed."""
import argparse
import json
import math
from pathlib import Path
import re
from p3f_common import ROOT,OUT,frozen
from fa_exp.io import read_json,read_jsonl,write_json,write_jsonl,sha256_file,digest
from fa_exp.prompts.build import Encoder
from fa_exp.eval.score import score_pair
from p2_common import body_hash,public_actor
from p5_pair_consistency import development_records
from p5_context_pilot import sealed_run
from p5_fixed_requests import validate
from p5_replacement_rules import replacements
from p5_origin_validation import veto
from p5_union_pilot import choose_review


BOUNDARY='\n\nInferred producer-to-consumer dependencies.'
MARKER='[Step body withheld for a sensitivity diagnostic.]'
METHODS=('p3_kev','excerpt_review','origin_veto','background_calibration','directional','evidence_sensitive')


def mask(state,steps):
    body,sep,path=state.partition(BOUNDARY)
    if not sep:raise ValueError('path boundary absent')
    headers=list(re.finditer(r'(?m)^(s\d+) \| Agent [^\n]+\n',body))
    seen=[h[1] for h in headers]
    if len(set(seen))!=len(seen):raise ValueError('ambiguous node boundary')
    if not set(steps)<=set(seen):raise ValueError('masked candidate body absent')
    replacements=[]
    for i,h in enumerate(headers):
        end=headers[i+1].start() if i+1<len(headers) else len(body)
        if h[1] in steps:replacements.append((h.end(),end,MARKER+'\n\n'))
    for a,b,text in reversed(replacements):body=body[:a]+text+body[b:]
    return body.rstrip()+sep+path,seen


def contrast(full,background,without_challenger,without_base,challenger,base):
    def odds(p):
        if not {challenger,base}<=set(p):raise ValueError('missing candidate probability')
        return math.log(max(p[challenger],1e-12))-math.log(max(p[base],1e-12))
    result=dict(background_gain=odds(full)-odds(background),
                own_gain=odds(full)-odds(without_challenger),
                base_gain=odds(full)-odds(without_base))
    result['background_calibration']=result['background_gain']>0
    result['directional']=result['own_gain']>0 and result['base_gain']<0
    result['evidence_sensitive']=result['background_calibration'] and result['directional']
    return result


def historical():
    old=ROOT/'results/p5_path_evidence_v1'
    current=ROOT/'results/p5_origin_validation_v1'
    paths=[(old/'dev_inputs/plan.json',old/'dev_run'),
           (ROOT/'results/p5_origin_v1/dev_inputs/plan.json',ROOT/'results/p5_origin_v1/dev_run'),
           (current/'remaining_dev_inputs/plan.json',current/'remaining_dev_review'),
           (current/'remaining_dev_origin_inputs/plan.json',current/'remaining_dev_origins')]
    data=[];sources={}
    for path,run in paths:
        plan=read_json(path);status,rows=sealed_run(run)
        if status['plan_sha256']!=sha256_file(path):raise ValueError('historical plan mismatch')
        data.append((plan,rows));sources[str(path.relative_to(ROOT))]=sha256_file(path)
        sources[str((run/'predictions.jsonl').relative_to(ROOT))]=status['prediction_sha256']
    result={}
    for c in data[0][0]['cases']:
        key=c['trace_id'];r=data[0][1][key];base=r['response']['answers']['decisive_step']
        review=r['review_calls'][r['review_call_source']['path_review']]['response']['answers']['decisive_step'] if r['route']=='review' else None
        result[key]=dict(base=base,review=review,origin=data[1][1][key]['response'],excerpt=r['methods']['excerpt_review']['pred_step_id'])
    for r in data[2][0]['records']:
        key=r['trace_id'];base=r['base_answer'];review=data[2][1][key+'__path_review']['response'];excerpt=data[2][1][key+'__excerpt_review']['response']
        result[key]=dict(base=base,review=review['answers']['decisive_step'] if review else None,
            origin=data[3][1][key]['response'],excerpt=choose_review(base['choice'],excerpt['answers']['decisive_step']) if excerpt else base['choice'])
    for r in result.values():
        choice=replacements(r['base'],r['review'])[0]['margin_only'] if r['review'] else r['base']['choice']
        if r['origin'] and veto(r['origin']['answers']['error_origin']):choice=r['base']['choice']
        r['proposal']=choice
    return result,sources


def sources():
    names=[Path(__file__).name,'p5_fixed_requests.py','p5_pair_consistency.py','p5_replacement_rules.py','p5_origin_validation.py','p5_union_pilot.py']
    return {n:sha256_file(ROOT/'scripts'/n) for n in names}


def prepare(output):
    parent,records=development_records();prior,parents=historical()
    encoder=Encoder(ROOT/frozen()['prompt_config']['tokenizer_json']);cases=[]
    for r in records:
        key=r['trace_id'];request=r.pop('path_request');r['historical']=prior[key]
        r['evaluable']=[]
        if not request:continue
        _,visible=mask(request['state'],[])
        r['evaluable']=[s for s in request['questions']['decisive_step']['criteria'] if s in visible]
        variants={'full':request['state'],'background':mask(request['state'],r['evaluable'])[0]}
        variants.update({s:mask(request['state'],[s])[0] for s in r['evaluable']})
        for name,state in variants.items():
            req={**request,'state':state};tokens=encoder.count_request(req)
            if tokens>4096:raise ValueError('budget exceeded')
            if state.partition(BOUNDARY)[2]!=request['state'].partition(BOUNDARY)[2]:raise ValueError('path changed')
            cases.append(dict(trace_id=key+'__'+name,parent_id=key,variant=name,request=req,
                request_sha256=body_hash(req),input_tokens=tokens))
    plan=dict(split='dev',tag=parent['tag'],checkpoint=parent['checkpoint'],p3_protocol_hash=digest(frozen()),
        source=sources(),budget=4096,cases=cases,records=records,parent_artifacts=parents,
        rule='Filter sealed I04 proposal: background gain > 0, own gain > 0, base gain < 0; absent bodies keep base.',
        scope='Model sensitivity diagnostic; no true execution intervention. Path snippets and noncandidate bodies remain visible.')
    output.mkdir(parents=True,exist_ok=False);write_json(output/'plan.json',plan)
    print(json.dumps(dict(calls=len(cases),max_tokens=max(c['input_tokens'] for c in cases),total_tokens=sum(c['input_tokens'] for c in cases),sha256=sha256_file(output/'plan.json'))))


def score(plan_path,run,output):
    plan=read_json(plan_path);validate(plan);status,rows=sealed_run(run)
    if status['plan_sha256']!=sha256_file(plan_path) or list(rows)!=[c['trace_id'] for c in plan['cases']]:raise ValueError('sealed run mismatch')
    for path,h in plan['parent_artifacts'].items():
        if sha256_file(ROOT/path)!=h:raise ValueError('parent artifact changed')
    pending=[]
    for r in plan['records']:
        key=r['trace_id'];base=r['base_answer']['choice'];prior=r['historical'];proposal=prior['proposal']
        selected={m:base for m in METHODS};selected.update(excerpt_review=prior['excerpt'],origin_veto=proposal)
        effect=None;latency=sum(x['latency_ms'] for c in plan['cases'] if c['parent_id']==key for x in [rows[c['trace_id']]])
        if proposal!=base and {proposal,base}<=set(r['evaluable']):
            probs={v:rows[key+'__'+v]['response']['answers']['decisive_step']['probabilities'] for v in ('full','background',proposal,base)}
            effect=contrast(probs['full'],probs['background'],probs[proposal],probs[base],proposal,base)
            for method in ('background_calibration','directional','evidence_sensitive'):
                if effect[method]:selected[method]=proposal
        fresh=rows[key+'__full']['response']['answers']['decisive_step'] if r['route']=='review' else None
        pending.append(dict(trace_id=key,cohort=r['cohort'],selected=selected,proposal=proposal,
            effect=effect,evaluable=r['evaluable'],new_latency_ms=latency,
            rerun_top_changed=fresh['choice']!=prior['review']['choice'] if fresh else False))
    output.mkdir(parents=True,exist_ok=False);write_jsonl(output/'decisions.jsonl',pending)
    labels={r['trace_id']:r for r in read_jsonl(OUT/'evaluation'/plan['tag']/'dev/scored_predictions.jsonl')}
    records={r['trace_id']:r for r in plan['records']};scored=[]
    for r in pending:
        actors={h['step_id']:public_actor(h['agent_id']) for h in records[r['trace_id']]['headers']}
        methods={m:score_pair(dict(pred_step_id=s,pred_agent_id=actors[s],valid_output=True),labels[r['trace_id']]) for m,s in r['selected'].items()}
        scored.append({**r,'methods':methods})
    def aggregate(rr):
        return {m:dict(n=len(rr),step=sum(r['methods'][m]['step_correct'] for r in rr),joint=sum(r['methods'][m]['joint_correct'] for r in rr),
            replacements=sum(r['selected'][m]!=r['selected']['p3_kev'] for r in rr),
            wrong_replacements=sum(r['selected'][m]!=r['selected']['p3_kev'] and not r['methods'][m]['step_correct'] for r in rr),
            harmed=sum(r['methods']['p3_kev']['step_correct'] and not r['methods'][m]['step_correct'] for r in rr),
            rescued=sum(not r['methods']['p3_kev']['step_correct'] and r['methods'][m]['step_correct'] for r in rr)) for m in METHODS}
    metrics=aggregate(scored);passed=all(metrics['evidence_sensitive']['step']>metrics[m]['step'] and metrics['evidence_sensitive']['joint']>=metrics[m]['joint'] for m in ('p3_kev','excerpt_review','origin_veto'))
    report=dict(metrics=metrics,heldout_allowed=passed,source=sources(),
        cohorts={k:aggregate([r for r in scored if r['cohort']==k]) for k in ('original24','remaining116')},
        runtime=dict(new_calls=len(rows),mean_added_ms=sum(r['new_latency_ms'] for r in pending)/len(pending),
            total_input_tokens=sum(c['input_tokens'] for c in plan['cases']),peak_allocated_mib=max(r['response']['measurement']['peak_vram_mb'] for r in rows.values()),
            scope='New sensitivity calls only; original source-veto predictions reused, not free end-to-end inference.'),
        rerun_top_changes=sum(r['rerun_top_changed'] for r in pending))
    write_jsonl(output/'scored.jsonl',scored);write_json(output/'metrics.json',report)
    print(json.dumps(report,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('phase',choices=('prepare','score'));p.add_argument('--output',type=Path,required=True)
    p.add_argument('--plan',type=Path);p.add_argument('--run',type=Path);a=p.parse_args()
    if a.phase=='prepare':prepare(a.output)
    else:score(a.plan,a.run,a.output)
