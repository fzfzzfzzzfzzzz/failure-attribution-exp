"""Build immutable graph-only features from frozen public views and sealed base scores."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import re
from p3f_common import ROOT, OUT, PUBLIC, frozen
from fa_exp.io import read_json, read_jsonl, write_json, write_jsonl, sha256_file, digest
from fa_exp.prompts.build import Encoder
from p2_common import body_hash
from p5_context_pilot import sealed_run
from p5_fixed_requests import validate
from p5_pair_consistency import development_records
from p5_observation_protest import views
from p5_raw_edges import load_public_logs
from p5_typed_paths_v2 import edges


DEST=ROOT/'results/p5_transport_v1'


def feature(r,audit):
    request=r['path_request'];state=request['state'] if request else None
    nodes=re.findall(r'(?m)^(s\d+) \| Agent [^\n]+\n',state.partition('\n\nInferred producer-to-consumer dependencies.')[0]) if state else []
    if len(set(nodes))!=len(nodes):raise ValueError('ambiguous frozen node')
    if r['route']=='review' and not set(r['pool'])<=set(nodes):raise ValueError('candidate body absent from frozen view')
    observed=[n for n in nodes if n in r['base_answer']['probabilities']]
    group=audit['group_id'];bucket=int(hashlib.sha256(('transport-calibration-v1:'+group).encode()).hexdigest(),16)%5
    return dict(trace_id=r['trace_id'],group_id=group,framework=audit['subset'],calibration_partition='validation' if bucket==0 else 'calibration',
        route=r['route'],pool=r['pool'],headers=r['headers'],base_answer=r['base_answer'],nodes=nodes,observed_nodes=observed,edges=edges(state),
        observation_mass=sum(r['base_answer']['probabilities'][n] for n in observed),
        path_request_sha256=body_hash(request),state_sha256=digest(state),base_request_sha256=audit['request_sha256'])


def prepare(output):
    f=frozen();encoder=Encoder(ROOT/f['prompt_config']['tokenizer_json']);audit=list(read_jsonl(OUT/'input_audit.jsonl'))
    if digest(audit)!=f['input_audit_hash']:raise ValueError('input audit differs')
    audits={r['trace_id']:r for r in audit};_,dev=development_records();by_id={r['trace_id']:r for r in dev}
    cases=read_json(ROOT/'results/p5_path_evidence_v1/dev_inputs/plan.json')['cases']+read_json(ROOT/'results/p5_origin_validation_v1/remaining_dev_inputs/public_cases.json')
    parity=[]
    for c in cases:
        r=by_id[c['trace_id']];v=views(c,r['base_answer'],encoder)
        if v['route']!=r['route'] or v['pools']['union']!=r['pool'] or body_hash(v['path'])!=body_hash(r['path_request']):raise ValueError('development protocol parity failed')
        parity.append(dict(trace_id=r['trace_id'],path_request_sha256=body_hash(v['path']),setup_ms=v['setup_ms']))
    if len(parity)!=140:raise ValueError('development parity incomplete')
    raw={};seals={}
    for phase in ('pilot','remaining'):
        path=DEST/f'{phase}_inputs/plan.json';p=read_json(path);validate(p);status,rows=sealed_run(DEST/f'{phase}_run')
        if status['plan_sha256']!=sha256_file(path) or list(rows)!=[c['trace_id'] for c in p['cases']]:raise ValueError('base predictions not complete and sealed')
        if set(raw)&set(rows):raise ValueError('duplicated inference records')
        raw.update(rows);seals[phase]=dict(plan_sha256=sha256_file(path),prediction_sha256=status['prediction_sha256'])
    ids=f['splits']['train']
    if set(raw)!=set(ids):raise ValueError('training population differs')
    canonical={r['trace_id']:r['steps'] for r in read_jsonl(ROOT/'data/processed/traces.jsonl') if r['trace_id'] in raw}
    cases=[]
    for key in ids:
        a=audits[key];req=read_json(PUBLIC/'train'/f'{key}.json')
        if body_hash(req)!=a['request_sha256']:raise ValueError('base request differs')
        cases.append(dict(trace_id=key,subset=a['subset'],group_id=a['group_id'],request=req,
            headers=[{k:s[k] for k in ('step_id','agent_id','kind')} for s in canonical[key]],
            sha256=a['request_sha256'],input_tokens=a['input_tokens'],truncated=a['truncated']))
    load_public_logs(ROOT,cases,canonical)
    train=[];audit_views=[]
    for c in cases:
        key=c['trace_id'];answer=raw[key]['response']['answers']['decisive_step'];v=views(c,answer,encoder)
        r=dict(trace_id=key,route=v['route'],pool=v['pools']['union'],headers=c['headers'],base_answer=answer,path_request=v['path'])
        train.append(feature(r,audits[key]));audit_views.append(dict(trace_id=key,path_request=v['path'],setup_ms=v['setup_ms'],path_details=v['details']))
    dev_features=[feature(r,audits[r['trace_id']]) for r in dev]
    output.mkdir(parents=True,exist_ok=False)
    write_jsonl(output/'train_features.jsonl',train);write_jsonl(output/'dev_features.jsonl',dev_features)
    write_jsonl(output/'train_public_views.jsonl',audit_views);write_json(output/'development_parity.json',parity)
    source={n:sha256_file(ROOT/'scripts'/n) for n in (Path(__file__).name,'p5_observation_protest.py','p5_typed_paths_v2.py','p5_raw_edges.py','p5_graph.py','p5_union_pilot.py','p5_path_evidence.py','p5_same_size_pilot.py')}
    report=dict(sealed_base_runs=seals,source=source,training_feature_sha256=sha256_file(output/'train_features.jsonl'),development_feature_sha256=sha256_file(output/'dev_features.jsonl'),
        training_routes=dict(Counter(r['route'] for r in train)),training_groups=len({r['group_id'] for r in train}),
        partitions={part:dict(n=sum(r['calibration_partition']==part for r in train),review=sum(r['calibration_partition']==part and r['route']=='review' for r in train)) for part in ('calibration','validation')},
        original_development_parity=140,private_labels_read=False,new_model_calls=0,
        archived_base_inference=dict(actual_calls=len(raw),total_ms=sum(r['latency_ms'] for r in raw.values()),
            peak_allocated_mib=max(r['response']['measurement']['peak_vram_mb'] for r in raw.values())),
        mean_training_view_setup_ms=sum(r['setup_ms'] for r in audit_views)/len(audit_views),
        mean_development_view_setup_ms=sum(r['setup_ms'] for r in parity)/len(parity))
    write_json(output/'manifest.json',report);print(json.dumps(report,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True);a=p.parse_args();prepare(a.output)
