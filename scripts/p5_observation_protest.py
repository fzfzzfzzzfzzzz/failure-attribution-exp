"""Same frozen candidate/path pipeline and I41 rule on the fixed 132 Pro-test traces."""
import argparse
from collections import Counter
import json
from pathlib import Path
import time
from p3f_common import ROOT,OUT,PUBLIC,frozen
from fa_exp.io import read_json,read_jsonl,write_json,write_jsonl,sha256_file,digest
from fa_exp.prompts.build import Encoder
from fa_exp.eval.score import score_pair
from p2_common import body_hash,public_actor
from p5_fixed_requests import validate
from p5_context_pilot import sealed_run
from p5_pair_consistency import development_records
from p5_graph import STATE_BOUNDARY,visible_steps,dependency_edges,symptom_anchor,propagation_scores
from p5_raw_edges import load_public_logs,raw_graph
from p5_union_pilot import candidate_pools,supported_paths,choose_review
from p5_same_size_pilot import matched_requests
from p5_path_evidence import path_details
from p5_observation_transfer import build,sources as transfer_sources
from p5_observation_position import select as select_position
from p5_goal_events import select as select_goal
from p5_behavior_diagnostic import task_contract


def views(case,answer,encoder):
    started=time.perf_counter_ns();base=answer['choice'];candidates=sorted(case['request']['questions']['decisive_step']['criteria'],key=lambda s:s!=base)
    visible=visible_steps(case['request'],case['headers']);anchor=symptom_anchor(visible)
    task=case['request']['state'].split(STATE_BOUNDARY,1)[0].removeprefix('Task:\n')
    steps,links=raw_graph(case,visible,dependency_edges(visible),task);scores,paths=propagation_scores(steps,links,anchor,weighted=True)
    concrete=supported_paths(candidates,links,paths,anchor);pools,route=candidate_pools(candidates,answer['probabilities'],scores,concrete,base)
    excerpt=path=None;details=None
    if route=='review':
        matched,_=matched_requests(task,steps,anchor,pools,concrete,encoder);excerpt=matched['union_review']
        path,details=path_details(task,case['raw_steps'],steps,pools['union'],concrete,excerpt,encoder)
    return dict(pools=pools,route=route,excerpt=excerpt,path=path,details=details,setup_ms=(time.perf_counter_ns()-started)/1e6)


def sources():
    return {**transfer_sources(),**{n:sha256_file(ROOT/'scripts'/n) for n in (Path(__file__).name,'p5_raw_edges.py','p5_edge.py',
        'p5_graph.py','p5_path_evidence.py','p5_same_size_pilot.py','p5_behavior_diagnostic.py')}}


def prepare(output):
    f=frozen();gate_path=ROOT/'results/p5_observation_position_v1/development/metrics.json';gate=read_json(gate_path)
    if not gate['heldout_allowed'] or gate['source_sha256']!=sha256_file(ROOT/'scripts/p5_observation_position.py'):raise ValueError('development gate/source differs')
    encoder=Encoder(ROOT/f['prompt_config']['tokenizer_json']);_,dev=development_records();by_id={r['trace_id']:r for r in dev}
    dev_cases=read_json(ROOT/'results/p5_path_evidence_v1/dev_inputs/plan.json')['cases']+read_json(ROOT/'results/p5_origin_validation_v1/remaining_dev_inputs/public_cases.json')
    parity=[]
    for case in dev_cases:
        r=by_id[case['trace_id']];v=views(case,r['base_answer'],encoder)
        if v['route']!=r['route'] or v['pools']['union']!=r['pool']:raise ValueError('development candidates/routing changed')
        if body_hash(v['path'])!=body_hash(r['path_request']):raise ValueError('development path request bytes changed')
        parity.append(dict(trace_id=r['trace_id'],route=v['route'],pool=r['pool'],path_request_sha256=body_hash(v['path'])))
    if set(by_id)!={r['trace_id'] for r in parity}:raise ValueError('development parity incomplete')
    ids=f['splits']['test'];wanted=set(ids);audit=list(read_jsonl(OUT/'input_audit.jsonl'))
    if digest(audit)!=f['input_audit_hash']:raise ValueError('P3 input audit changed')
    audits={r['trace_id']:r for r in audit if r['split']=='test'}
    canonical={r['trace_id']:r['steps'] for r in read_jsonl(ROOT/'data/processed/traces.jsonl') if r['trace_id'] in wanted}
    base_root=OUT/'evaluation/lr2e-5_s42/test';predictions=list(read_jsonl(base_root/'predictions.jsonl'));manifest=read_json(base_root/'run_manifest.json');completed=read_json(base_root/'completed.json')
    if (manifest['protocol_hash']!=digest(f) or manifest['trace_ids']!=ids or completed['status']!='completed_actual_attempts'
        or completed['valid']!=len(ids) or [r['trace_id'] for r in predictions]!=ids):raise ValueError('base inference record incomplete')
    baseline={r['trace_id']:r for r in predictions};cases=[]
    checkpoint=read_json(ROOT/'results/p5_path_evidence_v1/dev_inputs/plan.json')['checkpoint']
    for key in ids:
        a=audits[key];request=read_json(PUBLIC/'test'/f'{key}.json');old=baseline[key];identity=old['response']['provenance']['checkpoint_identity']
        if body_hash(request)!=a['request_sha256'] or old['public_request_sha256']!=a['request_sha256'] or not old['valid_output']:raise ValueError('base request identity changed')
        if identity['tag']!='lr2e-5_s42' or identity['adapter_sha256']!=checkpoint['adapter_sha256'] or identity['head_sha256']!=checkpoint['head_sha256']:raise ValueError('base checkpoint differs')
        cases.append(dict(trace_id=key,subset=a['subset'],group_id=a['group_id'],request=request,
            headers=[{k:s[k] for k in ('step_id','agent_id','kind')} for s in canonical[key]],sha256=a['request_sha256'],input_tokens=a['input_tokens'],truncated=a['truncated']))
    load_public_logs(ROOT,cases,canonical)
    registered=set(read_json(ROOT/'results/p5_witness_flow_v2/heldout_transfer/freeze.json')['registered_contract_hashes'])
    records=[];review_cases=[];inputs_audit=[]
    for index,c in enumerate(cases):
        key=c['trace_id'];answer=baseline[key]['response']['answers']['decisive_step'];v=views(c,answer,encoder)
        task=c['request']['state'].split(STATE_BOUNDARY,1)[0].removeprefix('Task:\n')
        if digest(task_contract(task)) in registered:raise ValueError('registered symbolic contract requires actual execution: '+key)
        call_ids={};dedup={}
        order=('excerpt','path') if index%2==0 else ('path','excerpt')
        for kind in order:
            request=v[kind]
            if request is None:continue
            h=body_hash(request)
            if h not in dedup:
                call_id=key+'__'+kind;tokens=encoder.count_request(request)
                if tokens>4096:raise ValueError('frozen review budget exceeded')
                review_cases.append(dict(trace_id=call_id,parent_id=key,kind=kind,request=request,request_sha256=h,input_tokens=tokens));dedup[h]=call_id
            call_ids[kind]=dedup[h]
        records.append(dict(trace_id=key,route=v['route'],pool=v['pools']['union'],headers=c['headers'],base_answer=answer,
            path_request=v['path'],symbolic_choice=answer['choice'],review_calls=call_ids,setup_ms=v['setup_ms']))
        inputs_audit.append(dict(trace_id=key,base_request_sha256=c['sha256'],pool=v['pools'],route=v['route'],path_details=v['details']))
    local_cases,records=build(records,encoder)
    plan=dict(split='test',tag='lr2e-5_s42',checkpoint=checkpoint,p3_protocol_hash=digest(f),source=sources(),budget=4096,
        cases=review_cases+local_cases,records=records,development_gate_sha256=sha256_file(gate_path),
        base_prediction_sha256=sha256_file(base_root/'predictions.jsonl'),actual_development_parity=140,
        scope='Fixed 132 Pro-test; old actual P3 base reused, new excerpt/path/local calls. No label or task reference answers in preparation.')
    output.mkdir(parents=True,exist_ok=False);write_json(output/'development_parity.json',parity);write_json(output/'input_audit.json',inputs_audit);write_json(output/'plan.json',plan)
    print(json.dumps(dict(n=len(records),routes=dict(Counter(r['route'] for r in records)),review_calls=len(review_cases),local_calls=len(local_cases),
        budget_fallback=sum(bool(r['budget_fallback']) for r in records),max_tokens=max(c['input_tokens'] for c in plan['cases']),sha256=sha256_file(output/'plan.json'))))


def score(path,run,output):
    plan=read_json(path);validate(plan);status,rows=sealed_run(run)
    if status['plan_sha256']!=sha256_file(path) or list(rows)!=[c['trace_id'] for c in plan['cases']]:raise ValueError('new inference incomplete')
    pending=[]
    for r in plan['records']:
        key=r['trace_id'];base=r['base_answer']['choice'];local={c['step_id']:rows[c['trace_id']]['response']['answers']['fidelity'] for c in plan['cases'] if c['parent_id']==key and 'step_id' in c}
        proposal,events=(None,{}) if r['budget_fallback'] else select_goal(r['eligibility'],local,r['pool'])
        semantic=proposal or base;position=select_position(base,r['pool'],r['observations']);combined=semantic if semantic!=base else position
        if r['budget_fallback'] or r['eligibility']['missing']:combined=base
        selected=dict(p3_kev=base,expanded_combined=semantic,first_observation=position,observation_combined=combined)
        latency=dict(p3_kev=0,first_observation=0)
        latency['expanded_combined']=sum(rows[c['trace_id']]['latency_ms'] for c in plan['cases'] if c['parent_id']==key and 'step_id' in c)
        latency['observation_combined']=latency['expanded_combined']
        for kind in ('excerpt','path'):
            call_id=r['review_calls'].get(kind);response=rows[call_id]['response'] if call_id else None
            selected[kind+'_review']=choose_review(base,response['answers']['decisive_step']) if response else base
            latency[kind+'_review']=rows[call_id]['latency_ms'] if call_id else 0
        pending.append(dict(trace_id=key,route=r['route'],selected=selected,events=events,proposal=proposal,added_model_ms=latency))
    output.mkdir(parents=True,exist_ok=False);write_jsonl(output/'decisions.jsonl',pending)
    labels={r['trace_id']:r for r in read_jsonl(OUT/'evaluation'/plan['tag']/'test/scored_predictions.jsonl')};scored=[]
    for r,row in zip(plan['records'],pending,strict=True):
        actors={h['step_id']:public_actor(h['agent_id']) for h in r['headers']}
        scored.append({**row,'methods':{m:score_pair(dict(pred_step_id=s,pred_agent_id=actors[s],valid_output=True),labels[r['trace_id']]) for m,s in row['selected'].items()}})
    metrics={m:dict(n=len(scored),step=sum(r['methods'][m]['step_correct'] for r in scored),joint=sum(r['methods'][m]['joint_correct'] for r in scored),
        replacements=sum(r['selected'][m]!=r['selected']['p3_kev'] for r in scored),wrong_replacements=sum(r['selected'][m]!=r['selected']['p3_kev'] and not r['methods'][m]['step_correct'] for r in scored),
        harmed=sum(r['methods']['p3_kev']['step_correct'] and not r['methods'][m]['step_correct'] for r in scored),rescued=sum(not r['methods']['p3_kev']['step_correct'] and r['methods'][m]['step_correct'] for r in scored),
        mean_added_model_ms=sum(r['added_model_ms'][m] for r in pending)/len(pending)) for m in pending[0]['selected']}
    report=dict(metrics=metrics,actual_new_calls=len(rows),peak_allocated_mib=max(r['response']['measurement']['peak_vram_mb'] for r in rows.values()),
        source=sources(),plan_sha256=sha256_file(path),prediction_sha256=status['prediction_sha256'],
        scope='Pro-test position-prior transfer with actual new inference. Base latency and graph assembly are additional; no retraining.')
    write_jsonl(output/'scored.jsonl',scored);write_jsonl(output/'changed_cases.jsonl',[r for r in scored if r['selected']['observation_combined']!=r['selected']['p3_kev']]);write_json(output/'metrics.json',report)
    print(json.dumps(report,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('phase',choices=('prepare','score'));p.add_argument('--output',type=Path,required=True)
    p.add_argument('--plan',type=Path);p.add_argument('--run',type=Path);a=p.parse_args()
    if a.phase=='prepare':prepare(a.output)
    else:score(a.plan,a.run,a.output)
