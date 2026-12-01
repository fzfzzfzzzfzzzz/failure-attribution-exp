"""Empirical input collisions, sealed before reading attribution step labels."""
import argparse
from collections import defaultdict,Counter
import json
from pathlib import Path
import re
from p3f_common import ROOT,PUBLIC,frozen
from fa_exp.io import read_json,read_jsonl,write_json,sha256_file,digest
from p2_common import body_hash


def normalize(value):
    if isinstance(value,str):return re.sub(r'\s+',' ',value).strip()
    if isinstance(value,list):return [normalize(x) for x in value]
    if isinstance(value,dict):return {k:normalize(v) for k,v in value.items()}
    return value


def group(output):
    f=frozen();wanted={i:s for s in ('train','dev') for i in f['splits'][s]};groups=defaultdict(lambda:defaultdict(list))
    source=ROOT/'data/processed/traces.jsonl';audit={r['trace_id']:r for r in read_jsonl(ROOT/'results/p3_formal_v1/input_audit.jsonl')}
    for t in read_jsonl(source):
        key=t['trace_id']
        if key not in wanted:continue
        split=wanted[key];public=dict(task=t['task_query'],steps=[{k:s[k] for k in ('step_id','agent_id','kind','content','candidate')} for s in t['steps']])
        req=read_json(PUBLIC/split/f'{key}.json')
        if body_hash(req)!=audit[key]['request_sha256']:raise ValueError('frozen request mismatch')
        for mode,value in [('raw_exact',public),('raw_whitespace',normalize(public)),('request_exact',req),('request_whitespace',normalize(req))]:
            groups[(split,mode)][digest(value)].append(key)
    out=dict(protocol_hash=digest(f),public_source_sha256=sha256_file(source),source_sha256=sha256_file(__file__),
        groups=[dict(split=s,mode=m,groups=dict(g)) for (s,m),g in sorted(groups.items())],
        scope='Public grouping sealed without reading labels. Only train and dev; all original inputs remain unchanged.')
    output.mkdir(parents=True,exist_ok=False);write_json(output/'public_groups.json',out)
    print(json.dumps(dict(sha256=sha256_file(output/'public_groups.json'),duplicates=[dict(split=r['split'],mode=r['mode'],groups=sum(len(v)>1 for v in r['groups'].values()),traces=sum(len(v) for v in r['groups'].values() if len(v)>1)) for r in out['groups']])))


def score(public_path,expected,output):
    if sha256_file(public_path)!=expected:raise ValueError('public group seal mismatch')
    public=read_json(public_path);train=set(frozen()['splits']['train']);dev=set(frozen()['splits']['dev'])
    # Project only attribution IDs/sets; raw annotations and task reference answers are never used.
    labels={r['trace_id']:set(r['gold_step_ids']) for r in read_jsonl(ROOT/'data/private_labels/labels.jsonl') if r['trace_id'] in train|dev}
    dev_labels={r['trace_id']:set(r['gold_step_ids']) for r in read_jsonl(ROOT/'data/private_labels/p3_formal_v1/dev_labels.jsonl')}
    if any(labels[k]!=v for k,v in dev_labels.items()):raise ValueError('development labels disagree')
    results=[]
    for r in public['groups']:
        unresolved=[];upper=0;n=0
        for h,ids in r['groups'].items():
            counts=Counter(s for i in ids for s in labels[i]);best=max(counts.values());upper+=best;n+=len(ids)
            if best<len(ids):unresolved.append(dict(input_sha256=h,trace_ids=ids,gold_sets={i:sorted(labels[i]) for i in ids},best_count=best))
        results.append(dict(split=r['split'],mode=r['mode'],n=n,distinct_inputs=len(r['groups']),
            incompatible_groups=len(unresolved),unavoidable_errors=n-upper,empirical_step_upper_bound=upper/n,collisions=unresolved))
    output.mkdir(parents=True,exist_ok=False);write_json(output/'metrics.json',dict(public_groups_sha256=expected,results=results,
        scope='Empirical collision bound only. Absence of collisions is not proof of semantic identifiability; no models or heldout labels used.'))
    print(json.dumps([{k:v for k,v in r.items() if k!='collisions'} for r in results],indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('phase',choices=('group','score'));p.add_argument('--output',type=Path,required=True)
    p.add_argument('--public',type=Path);p.add_argument('--sha256');a=p.parse_args()
    if a.phase=='group':group(a.output)
    else:score(a.public,a.sha256,a.output)
