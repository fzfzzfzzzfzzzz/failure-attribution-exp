"""Task-derived necessary relations on recorded code, without a reference solver."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import random

from p3f_common import ROOT
from fa_exp.io import read_json,read_jsonl,write_json,write_jsonl,sha256_file


def serialize(cases):
    lines=[str(len(cases))]
    for c in cases:
        lines.extend((f'{len(c["a"])} {c["k"]} {c["l"]}',' '.join(map(str,c['a']))))
    return '\n'.join(lines)+'\n'


def prepare(output):
    original=ROOT/'results/p5_execution_witness_v1/inputs/plan.json'
    plan=read_json(original)
    if len({j['group_id'] for j in plan['jobs']})!=1:raise ValueError('relations require this single verified task specification')
    rng=random.Random(20261114)
    probes=[];inputs=[]
    for i in range(256):
        length=rng.randint(1,20);n=rng.randint(1,6);k=rng.randint(1,length)
        base=dict(a=sorted(rng.randint(0,length) for _ in range(n)),k=k,l=length)
        scale=dict(a=[2*x for x in base['a']],k=2*k,l=2*length)
        extra=dict(a=sorted(base['a']+[rng.randint(0,length)]),k=k,l=length)
        farther=dict(a=base['a'],k=k,l=length+1)
        probes.append(dict(probe_id=i,base=base,scale2=scale,extra_resource=extra,farther_target=farther))
        inputs.extend((base,scale,extra,farther))
    stdin=serialize(inputs);input_sha=hashlib.sha256(stdin.encode()).hexdigest()
    jobs=[{**j,'inputs':[stdin],'input_sha256':[input_sha]} for j in plan['jobs']]
    result={**plan,'jobs':jobs,'probes':probes,'seed':20261114,'probe_count':256,
            'source_sha256':sha256_file(ROOT/'scripts/p5_execution_witness.py'),
            'builder_sha256':sha256_file(__file__),'parent_sha256':sha256_file(original),
            'scope':'Unlabelled necessary-relation probes for the recorded scarecrow task only; no reference solver or expected stdout.'}
    output.mkdir(parents=True,exist_ok=False);write_json(output/'plan.json',result)
    print(json.dumps(dict(programs=len(jobs),testcases_per_program=len(inputs),stdin_bytes=len(stdin.encode()),sha256=sha256_file(output/'plan.json'))))


def score(plan_path,run):
    plan=read_json(plan_path);status=read_json(run/'status.json')
    if (status['status']!='completed_program_execution' or status['own_live_children']
        or status['plan_sha256']!=sha256_file(plan_path) or status['prediction_sha256']!=sha256_file(run/'observations.jsonl')
        or plan['builder_sha256']!=sha256_file(__file__)):
        raise ValueError('sealed observations differ')
    rows=list(read_jsonl(run/'observations.jsonl'));violations=[];summaries=[];by_trace={}
    for row in rows:
        if row['compilation']['returncode'] or len(row['runs'])!=1 or row['runs'][0]['returncode']:
            raise ValueError('recorded program did not complete')
        values=[int(v) for v in row['runs'][0]['stdout'].split()]
        if len(values)!=4*len(plan['probes']):raise ValueError('stdout length differs from supplied inputs')
        signatures=set()
        for probe in plan['probes']:
            i=probe['probe_id'];base,scale,extra,farther=values[4*i:4*i+4]
            predicates={'first_teleport_lower_bound':base>=2*min(probe['base']['a']),
                        'spatial_scale':scale==2*base,
                        'resource_monotonicity':extra<=base,
                        'target_monotonicity':farther>=base}
            for relation,valid in predicates.items():
                if not valid:
                    signatures.add((i,relation))
                    violations.append(dict(id=row['id'],trace_id=row['trace_id'],step_id=row['step_id'],
                        probe_id=i,relation=relation,inputs=probe,
                        actual_outputs=dict(base=base,scale2=scale,extra_resource=extra,farther_target=farther)))
        counts=dict(Counter(r for _,r in signatures))
        summaries.append(dict(id=row['id'],trace_id=row['trace_id'],step_id=row['step_id'],violations=len(signatures),by_relation=counts,
                              compile_ms=row['compilation']['wall_ms'],execute_ms=row['runs'][0]['wall_ms']))
        by_trace.setdefault(row['trace_id'],[]).append((row['step_id'],signatures))
    transitions=[]
    for key,versions in by_trace.items():
        versions.sort()
        for (a,sa),(b,sb) in zip(versions,versions[1:]):
            transitions.append(dict(trace_id=key,source=a,target=b,introduced=len(sb-sa),retained=len(sb&sa),removed=len(sa-sb),
                                    introduced_by_relation=dict(Counter(r for _,r in sb-sa)),removed_by_relation=dict(Counter(r for _,r in sa-sb))))
    write_jsonl(run/'violations.jsonl',violations)
    write_json(run/'diagnostic.json',dict(programs=summaries,transitions=transitions,claims='Necessary-relation violations only; no attribution gold or reference solution used.'))
    print(json.dumps(dict(programs=summaries,transitions=transitions),indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('phase',choices=('prepare','score'))
    p.add_argument('--output',type=Path,required=True);p.add_argument('--plan',type=Path);a=p.parse_args()
    if a.phase=='prepare':prepare(a.output)
    else:score(a.plan,a.output)
