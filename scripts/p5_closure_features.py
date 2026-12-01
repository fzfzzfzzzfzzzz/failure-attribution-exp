"""Derive graph closure while preserving every original input/candidate/gate byte."""
import argparse
from collections import Counter
import json
from pathlib import Path
import time
from p3f_common import ROOT
from fa_exp.io import read_json,read_jsonl,write_json,write_jsonl,sha256_file,digest
from p5_transport_calibrate import verify_features
from p5_pair_consistency import development_records
from p5_visible_closure import closure


def prepare(output):
    old=ROOT/'results/p5_transport_v1/features';manifest=verify_features()
    views={r['trace_id']:r['path_request'] for r in read_jsonl(old/'train_public_views.jsonl')}
    _,dev=development_records();views.update({r['trace_id']:r['path_request'] for r in dev})
    output.mkdir(parents=True,exist_ok=False);summaries={}
    for split in ('train','dev'):
        rows=list(read_jsonl(old/f'{split}_features.jsonl'));new=[];audit=[]
        for r in rows:
            begin=time.perf_counter_ns();request=views[r['trace_id']];state=request['state'] if request else None
            if digest(state)!=r['state_sha256']:raise ValueError('state changed')
            edges,witnesses=closure(state,r['edges']);row={**r,'edges':edges};new.append(row)
            if any(row[k]!=v for k,v in r.items() if k!='edges'):raise ValueError('non-graph protocol data changed')
            previous={(e['source'],e['target']):e for e in r['edges']}
            audit.append(dict(trace_id=r['trace_id'],state_sha256=r['state_sha256'],old_edges=len(r['edges']),new_edges=len(edges),
                added_edges=sum((e['source'],e['target']) not in previous for e in edges),
                upgraded_edges=sum(e['accepted'] and not previous[(e['source'],e['target'])]['accepted'] for e in edges if (e['source'],e['target']) in previous),
                recovered_relations=witnesses,cpu_ms=(time.perf_counter_ns()-begin)/1e6))
        write_jsonl(output/f'{split}_features.jsonl',new);write_jsonl(output/f'{split}_closure_audit.jsonl',audit)
        summaries[split]=dict(n=len(rows),non_graph_parity=len(rows),added_edges=sum(r['added_edges'] for r in audit),
            upgraded_edges=sum(r['upgraded_edges'] for r in audit),changed_graphs=sum(r['added_edges']+r['upgraded_edges']>0 for r in audit),
            recovered_types=dict(Counter(w['kind'] for r in audit for e in r['recovered_relations'] for w in e['witnesses'])),
            mean_closure_ms=sum(r['cpu_ms'] for r in audit)/len(rows))
    m={**manifest,'source':{**manifest['source'],**{n:sha256_file(ROOT/'scripts'/n) for n in (Path(__file__).name,'p5_visible_closure.py','p5_observation_formats.py','p5_request_coverage.py','p5_local_goal.py')}},
        'training_feature_sha256':sha256_file(output/'train_features.jsonl'),'development_feature_sha256':sha256_file(output/'dev_features.jsonl'),
        'parent_manifest_sha256':sha256_file(old/'manifest.json'),'closure_audit':summaries,
        'mean_development_view_setup_ms':manifest['mean_development_view_setup_ms']+summaries['dev']['mean_closure_ms'],
        'private_labels_read':False,'new_model_calls':0,
        'scope':'Only inferred graph edges changed, all model evidence bytes and fixed candidates/gates identical. Possible dependency, not causal proof.'}
    write_json(output/'manifest.json',m);print(json.dumps(summaries,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True);a=p.parse_args();prepare(a.output)
