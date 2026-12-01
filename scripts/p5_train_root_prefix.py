"""Frozen training-partition root readouts for selective replacement research."""
import argparse
import json
from pathlib import Path
from p3f_common import ROOT, frozen
from fa_exp.io import read_json, read_jsonl, write_json, sha256_file, digest
from p2_common import body_hash
from p5_prefix_run import validate
from p5_root_prefix_control import audit as audit_budget

CONFIG = ROOT/'configs/p5_root_risk_v1.json'


def prepare(output):
    directory=ROOT/'results/p5_transport_v1/features'
    manifest=read_json(directory/'manifest.json')
    for name,h in manifest['source'].items():
        if sha256_file(ROOT/'scripts'/name)!=h:
            raise ValueError('public feature construction changed')
    if sha256_file(directory/'train_features.jsonl')!=manifest['training_feature_sha256']:
        raise ValueError('public training features changed')
    views={r['trace_id']:r for r in read_jsonl(directory/'train_public_views.jsonl')}
    records=list(read_jsonl(directory/'train_features.jsonl'))
    if set(views)!={r['trace_id'] for r in records} or set(views)!=set(frozen()['splits']['train']):
        raise ValueError('training population differs')
    cases=[];parity=[]
    for r in records:
        key=r['trace_id'];req=views[key]['path_request']
        if body_hash(req)!=r['path_request_sha256'] or digest(req['state'] if req else None)!=r['state_sha256']:
            raise ValueError('frozen training path changed')
        parity.append(dict(trace_id=key,route=r['route'],pool=r['pool'],path_request_sha256=body_hash(req)))
        if r['route']!='review':
            continue
        if not req or set(req['questions']['decisive_step']['criteria'])!=set(r['pool']):
            raise ValueError('candidate membership differs')
        current={**req,'model':'qwen3.5-4b:think'}
        cases.append(dict(trace_id=key+'__think',parent_id=key,original_id=key,mode='think',request=current,
            request_sha256=body_hash(current),original_request_sha256=body_hash(req),state_sha256=digest(req['state'])))
    p=read_json(ROOT/'results/p5_prefix_v1/inputs/plan.json')
    p={k:v for k,v in p.items() if k not in ('parent_plans','scope')}
    p.update(cases=cases,records=records,split='train',source={**p['source'],
        Path(__file__).name:sha256_file(__file__),'p5_root_prefix_control.py':sha256_file(ROOT/'scripts/p5_root_prefix_control.py')},
        public_feature_manifest_sha256=sha256_file(directory/'manifest.json'),public_views_sha256=sha256_file(directory/'train_public_views.jsonl'),
        risk_config_sha256=sha256_file(CONFIG),
        scope='Training-partition bounded-thought root readouts only. Original native views/questions/candidates/routes copied exactly. No attribution labels or task reference answers. Postprocessor selection is separately frozen before scoring.')
    output.mkdir(parents=True,exist_ok=False)
    write_json(output/'draft_plan.json',p)
    write_json(output/'parity.json',dict(rows=parity,n=len(records),review_requests=len(cases),private_labels_read=False,
        config_sha256=sha256_file(CONFIG),source_sha256=sha256_file(__file__)))
    print(json.dumps(dict(records=len(records),calls=len(cases),draft_sha256=sha256_file(output/'draft_plan.json'))))


def audit(path,output):
    audit_budget(path,output)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('phase',choices=('prepare','audit'))
    p.add_argument('--output',type=Path,required=True);p.add_argument('--plan',type=Path)
    a=p.parse_args()
    if a.phase=='prepare':prepare(a.output)
    else:audit(a.plan,a.output)
