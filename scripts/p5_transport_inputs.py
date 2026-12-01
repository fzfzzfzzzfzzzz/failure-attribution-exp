"""Freeze public P3 training inference for graph-rule calibration, with no label access."""
import argparse
import hashlib
import json
from pathlib import Path
from p3f_common import ROOT, OUT, PUBLIC, frozen
from fa_exp.io import read_json, read_jsonl, write_json, sha256_file, digest
from fa_exp.prompts.build import Encoder
from p2_common import body_hash
from p5_context_pilot import sealed_run
from p5_fixed_requests import validate


DEST=ROOT/'results/p5_transport_v1'


def prepare(phase,output):
    f=frozen();ids=f['splits']['train'];audit=list(read_jsonl(OUT/'input_audit.jsonl'))
    if digest(audit)!=f['input_audit_hash'] or len(ids)!=1181:raise ValueError('frozen population differs')
    by_id={r['trace_id']:r for r in audit if r['split']=='train'}
    ordered=sorted(ids,key=lambda s:hashlib.sha256(s.encode()).hexdigest());pilot=ordered[:32]
    if phase=='remaining':
        p=read_json(DEST/'pilot_inputs/plan.json');validate(p);status,rows=sealed_run(DEST/'pilot_run')
        if status['plan_sha256']!=sha256_file(DEST/'pilot_inputs/plan.json') or list(rows)!=pilot:raise ValueError('pilot incomplete')
        for c in p['cases']:
            r=rows[c['trace_id']]['response']
            if r['usage']['input_tokens']!=c['input_tokens'] or set(r['answers']['decisive_step']['probabilities'])!=set(c['request']['questions']['decisive_step']['criteria']):raise ValueError('pilot interface validation failed')
    encoder=Encoder(ROOT/f['prompt_config']['tokenizer_json']);cases=[]
    selected=pilot if phase=='pilot' else ordered[32:]
    for key in selected:
        req=read_json(PUBLIC/'train'/f'{key}.json');a=by_id[key]
        if set(req)!={'model','state','questions'} or set(req['questions'])!={'decisive_step'}:raise ValueError('unexpected public request schema')
        if set(req['questions']['decisive_step'])!={'type','instructions','criteria'}:raise ValueError('label-bearing or changed question schema')
        tokens=encoder.count_request(req)
        if body_hash(req)!=a['request_sha256'] or tokens!=a['input_tokens'] or tokens>8192:raise ValueError('public request changed')
        cases.append(dict(trace_id=key,request=req,request_sha256=body_hash(req),input_tokens=tokens,group_id=a['group_id'],subset=a['subset']))
    plan=dict(split='train_graph_calibration',tag='lr2e-5_s42',checkpoint=read_json(OUT/'selection.json')['checkpoints']['lr2e-5_s42'],
        p3_protocol_hash=digest(f),budget=8192,cases=cases,phase=phase,source={n:sha256_file(ROOT/'scripts'/n) for n in (Path(__file__).name,'p5_fixed_requests.py')},
        frozen_training_ids_sha256=digest(ids),pilot_ids=pilot,
        scope='Existing public native base requests, no private labels or reference answers. Graph review budget remains 4096; this is base inference only.')
    output.mkdir(parents=True,exist_ok=False);write_json(output/'plan.json',plan)
    print(json.dumps(dict(calls=len(cases),min_tokens=min(c['input_tokens'] for c in cases),max_tokens=max(c['input_tokens'] for c in cases),total_tokens=sum(c['input_tokens'] for c in cases),sha256=sha256_file(output/'plan.json'))))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('phase',choices=('pilot','remaining'));p.add_argument('--output',type=Path,required=True);a=p.parse_args();prepare(a.phase,a.output)
