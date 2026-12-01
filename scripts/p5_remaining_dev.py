"""Prepare the remaining development trajectories for frozen-policy confirmation."""
from pathlib import Path
import json

from p3f_common import ROOT, OUT, PUBLIC, frozen
from fa_exp.io import read_json, read_jsonl, write_json, digest, sha256_file
from fa_exp.prompts.build import Encoder
from p2_common import body_hash
from p5_graph import STATE_BOUNDARY, visible_steps, dependency_edges, symptom_anchor, propagation_scores
from p5_raw_edges import load_public_logs, raw_graph
from p5_union_pilot import candidate_pools, supported_paths
from p5_path_evidence_pilot import review_inputs
from p5_origin_validation import sources, RULE


def prepare():
    protocol=frozen()
    prior=read_json(ROOT/'results/p5_path_evidence_v1/dev_inputs/plan.json')
    excluded={c['trace_id'] for c in prior['cases']}
    wanted=[key for key in protocol['splits']['dev'] if key not in excluded]
    audits=list(read_jsonl(OUT/'input_audit.jsonl'))
    if digest(audits)!=protocol['input_audit_hash']: raise ValueError('audit changed')
    audits={r['trace_id']:r for r in audits if r['split']=='dev'}
    baseline_path=OUT/'evaluation'/prior['tag']/'dev/predictions.jsonl'
    delivery=read_json(ROOT/read_json(OUT/'local_delivery_receipt.json')['manifest'])
    expected=next(r['sha256'] for r in delivery['files'] if r['path'].replace('\\','/')==baseline_path.relative_to(ROOT).as_posix())
    if expected!=sha256_file(baseline_path): raise ValueError('baseline changed')
    cached={r['trace_id']:r for r in read_jsonl(baseline_path)}
    canonical={r['trace_id']:r['steps'] for r in read_jsonl(ROOT/'data/processed/traces.jsonl') if r['trace_id'] in wanted}
    public=[]
    for key in wanted:
        audit=audits[key]
        request=read_json(PUBLIC/'dev'/f'{key}.json')
        if body_hash(request)!=audit['request_sha256'] or cached[key]['public_request_sha256']!=audit['request_sha256']:
            raise ValueError('public request differs')
        public.append(dict(trace_id=key,subset=audit['subset'],group_id=audit['group_id'],request=request,
                           headers=[{k:step[k] for k in ('step_id','agent_id','kind')} for step in canonical[key]],
                           sha256=audit['request_sha256'],input_tokens=audit['input_tokens'],truncated=audit['truncated']))
    load_public_logs(ROOT,public,canonical)
    encoder=Encoder(ROOT/protocol['prompt_config']['tokenizer_json'])
    cases,records=[],[]
    for case in public:
        key=case['trace_id']
        base=cached[key]['response']['answers']['decisive_step']
        candidates=sorted(case['request']['questions']['decisive_step']['criteria'],key=lambda s:s!=base['choice'])
        visible=visible_steps(case['request'],case['headers'])
        task=case['request']['state'].split(STATE_BOUNDARY,1)[0].removeprefix('Task:\n')
        steps,edges=raw_graph(case,visible,dependency_edges(visible),task)
        anchor=symptom_anchor(visible)
        scores,paths=propagation_scores(steps,edges,anchor,weighted=True)
        concrete=supported_paths(candidates,edges,paths,anchor)
        pools,route=candidate_pools(candidates,base['probabilities'],scores,concrete,base['choice'])
        case.update(fixed_pools=pools,fixed_route=route)
        requests,_=review_inputs(case,base,encoder)
        records.append(dict(trace_id=key,headers=case['headers'],base_answer=base,candidate_pool=pools['union'],route=route))
        for method in ('excerpt_review','path_review'):
            request=requests.get(method)
            cases.append(dict(trace_id=key+'__'+method,request=request,request_sha256=body_hash(request) if request else None,
                              input_tokens=encoder.count_request(request) if request else 0))
    source={**sources(),Path(__file__).name:sha256_file(__file__)}
    plan=dict(split='dev',tag=prior['tag'],checkpoint=prior['checkpoint'],p3_protocol_hash=digest(protocol),source=source,
              budget=4096,cases=cases,records=records,rule=RULE,excluded_ids=sorted(excluded),
              baseline_prediction_sha256=expected,scope='116 remaining P3 development trajectories')
    output=ROOT/'results/p5_origin_validation_v1/remaining_dev_inputs'
    output.mkdir(parents=True,exist_ok=False)
    write_json(output/'plan.json',plan)
    write_json(output/'public_cases.json',public)
    print(json.dumps(dict(n=len(records),calls=sum(bool(c['request']) for c in cases),sha256=sha256_file(output/'plan.json'))))


if __name__=='__main__': prepare()
