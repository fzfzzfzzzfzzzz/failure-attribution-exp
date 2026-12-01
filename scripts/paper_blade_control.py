"""Build bounded BLADE contract-audit and matched no-findings controls for frozen development."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import sys

from p3f_common import OUT, PUBLIC, ROOT, frozen
from fa_exp.io import digest, read_json, read_jsonl, sha256_file, write_json
from fa_exp.prompts.build import Encoder
from p2_common import body_hash
from p5_pair_consistency import development_records
from p5_transport_calibrate import DEST, verify_features
from p5_edge_pilot import TAG

REV = 'a3d95cf5d2cfd31651dc65a0a6298e05daa987d9'
UPSTREAM = ROOT/'.cache/paper_blade_a3d95cf5'/('BLADE-'+REV)
TARGET = ROOT/'results/paper_readiness_v1/blade'
sys.path.insert(0,str(UPSTREAM))
from blade.operators.contract import audit_questions, read_audit
from blade.trajectory import requirement_spans
from blade.types import Handoff
from blade.jev.questions import checked


def save_plan(name, tag, cases, budget, encoder):
    if len({tid for tid,req in cases}) != len(cases):
        raise ValueError('duplicate request ID')
    protocol = frozen()
    public = [dict(trace_id=tid, request=req, request_sha256=body_hash(req), input_tokens=encoder.count_request(req)) for tid,req in cases]
    if any(r['input_tokens']>budget for r in public):
        raise ValueError('frozen state and questions exceed input budget')
    plan = dict(split='dev', tag=tag, p3_protocol_hash=digest(protocol), budget=budget,
                checkpoint=read_json(OUT/'selection.json')['checkpoints'][tag] if tag!= 'zs_unmerged' else {},
                source={p:sha256_file(ROOT/'scripts'/p) for p in ('paper_blade_control.py','p5_fixed_requests_wholehost.py')},
                cases=public)
    path=TARGET/(name+'.json')
    if path.exists() and read_json(path)!=plan:
        raise ValueError('refusing to modify a frozen plan')
    write_json(path,plan)


def prepare():
    verify_features()
    f=frozen()
    enc=Encoder(ROOT/f['prompt_config']['tokenizer_json'])
    features={r['trace_id']:r for r in read_jsonl(DEST/'features/dev_features.jsonl')}
    upstream={str(p.relative_to(UPSTREAM)):sha256_file(p) for p in sorted((UPSTREAM/'blade').rglob('*.py'))}
    stock,contract,blank=[],[],[]
    handoffs={}
    for row in development_records()[1]:
        tid=row['trace_id']
        r=features[tid]
        req=read_json(PUBLIC/'dev'/f'{tid}.json')
        if body_hash(req)!=r['base_request_sha256']:
            raise ValueError('changed base state')
        stock.append((tid,req))
        if r['route']!='review':
            continue
        view=row['path_request']
        if body_hash(view)!=r['path_request_sha256'] or set(view['questions']['decisive_step']['criteria'])!=set(r['pool']):
            raise ValueError('changed review state or candidate order')
        blank.append((tid,view))
        # At most two public handoffs into eligible decisions per trajectory, prioritising explicit references.
        edges=[e for e in r['edges'] if e['accepted'] and e['target'] in r['pool']]
        edges.sort(key=lambda e:(not e['content_reference'],not e['exact_code_reuse'],e['target'],e['source']))
        pairs=[Handoff(e['source'],e['target']) for e in edges[:2]]
        handoffs[tid]=pairs
        if pairs:
            events=sorted({h.decision for h in pairs})
            task=view['state'].split('\nObserved excerpts in execution order:',1)[0].removeprefix('Task:\n')
            # Contract requirements come exclusively from the task, before the review instruction.
            state=view['state']+'\nrequirements: '+json.dumps(requirement_spans(task),ensure_ascii=False)
            contract.append((tid,dict(model='kev-4b',state=state,questions=audit_questions(events,pairs))))
    TARGET.mkdir(parents=True,exist_ok=True)
    save_plan('native_zs','zs_unmerged',stock,8192,enc)
    save_plan('contract_audit',TAG,contract,4096,enc)
    save_plan('matched_path',TAG,blank,4096,enc)
    write_json(TARGET/'adaptation.json',dict(upstream=REV,upstream_source=upstream, handoffs=handoffs,
        policy='Retain the frozen path state, ranked union, base router and decisive-step prompt. Audit up to two accepted handoffs into pool members, using upstream event kind, nine use labels, surviving findings and public task spans. Append findings to the matched path view and apply the fixed replacement gate. No additional raw text. Equal per-request cap, total requests and tokens counted separately.'))


def completed(name,plan):
    directory=TARGET/name
    status=read_json(directory/'status.json')
    if status['status']!='completed_model_calls' or status['prediction_sha256']!=sha256_file(directory/'predictions.jsonl') or status['plan_sha256']!=sha256_file(TARGET/(plan+'.json')):
        raise ValueError('unsealed model run')
    rows=list(read_jsonl(directory/'predictions.jsonl'))
    if [r['trace_id'] for r in rows]!=[r['trace_id'] for r in read_json(TARGET/(plan+'.json'))['cases']]:
        raise ValueError('model output membership differs')
    return rows


def diagnosis():
    frozen_plan=read_json(TARGET/'contract_audit.json')
    outputs=completed('contract_run','contract_audit')
    edges=read_json(TARGET/'adaptation.json')['handoffs']
    views={r['trace_id']:r['request'] for r in read_json(TARGET/'matched_path.json')['cases']}
    flags={}
    for c,r in zip(frozen_plan['cases'],outputs,strict=True):
        tid=c['trace_id']
        pairs=[Handoff(*pair) for pair in edges[tid]]
        answers=r['response']['answers']
        valid={name:checked(name,q,answers[name]) for name,q in c['request']['questions'].items()}
        kinds,uses=read_audit(valid,sorted({h.decision for h in pairs}),pairs)
        flags[tid]=[u.to_state() for u in uses if u.is_finding]
    combined=[]
    for tid, view in views.items():
        if flags.get(tid):
            state=view['state']+'\nAudited handoff findings (fallible evidence): '+json.dumps(flags[tid],ensure_ascii=False)
            combined.append((tid,{**view,'state':state}))
    enc=Encoder(ROOT/frozen()['prompt_config']['tokenizer_json'])
    save_plan('diagnosis',TAG,combined,4096,enc)
    write_json(TARGET/'findings.json',flags)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase',choices=('prepare','diagnosis'))
    {'prepare':prepare,'diagnosis':diagnosis}[parser.parse_args().phase]()
