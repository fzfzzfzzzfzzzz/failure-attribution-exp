"""Include initial graph-observation errors in the same finite discrepancy budget."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
from fa_exp.io import write_json,write_jsonl,sha256_file
from p5_origin_identifiability import enumerate_worlds,encoding,terminal_source
from p5_identity_query_policy import queries,query_value
from p5_identity_query_distance import distance_pick
from p5_fault_tolerant_identity import update


def flattened(history):
    occupancy,edges=encoding(history,'independent_properties')
    return tuple(occupancy)+tuple(v for e in edges for v in e)


def infer(initial_observation,initial_vectors,answers,sources,joint_budget):
    if joint_budget:
        distances={i:sum(a!=b for a,b in zip(initial_observation,v,strict=True)) for i,v in enumerate(initial_vectors)}
        ids=tuple(i for i,d in distances.items() if d<=1);mm={i:distances[i] for i in ids}
    else:
        ids=tuple(i for i,v in enumerate(initial_vectors) if v==initial_observation);mm={i:0 for i in ids}
    return ids,mm


def diagnose(observed,initial_vectors,answers,sources,truth,joint_budget):
    ids,mm=infer(observed,initial_vectors,answers,sources,joint_budget);initial=ids
    available=list(range(len(answers[truth])));asked=[]
    while len({sources[i] for i in ids})>1 and available:
        q=distance_pick(ids,mm,answers,sources,available,1)
        ids,mm=update(ids,mm,answers,q,answers[truth][q],1);available.remove(q);asked.append(q)
    roots=sorted({sources[i] for i in ids})
    return dict(roots=roots,query_indices=asked,initial_worlds=len(initial),initial_truth_preserved=truth in initial,
        truth_preserved=truth in ids,correctly_unique=len(roots)==1 and roots[0]==sources[truth],
        falsely_unique=len(roots)==1 and roots[0]!=sources[truth],empty=not ids)


def summarize(rows):
    return dict(n=len(rows),correctly_unique=sum(r['correctly_unique'] for r in rows),
        falsely_unique=sum(r['falsely_unique'] for r in rows),empty=sum(r['empty'] for r in rows),
        initial_truth_preserved=sum(r['initial_truth_preserved'] for r in rows),truth_preserved=sum(r['truth_preserved'] for r in rows),
        total_queries=sum(len(r['query_indices']) for r in rows),mean_queries=sum(len(r['query_indices']) for r in rows)/len(rows))


def run(output):
    output.mkdir(parents=True,exist_ok=False);all_records=[];metrics={}
    for length in (3,4,5):
        worlds=enumerate_worlds(length);vv=[flattened(w) for w in worlds];ss=[terminal_source(w) for w in worlds]
        aa=[tuple(query_value(w,q) for q in queries(length)) for w in worlds];metrics[str(length)]={}
        for mode in ('correct_initial','one_initial_flip'):
            rows={True:[],False:[]}
            for truth in range(len(worlds)):
                for at in ([None] if mode=='correct_initial' else range(len(vv[truth]))):
                    observed=list(vv[truth])
                    if at is not None:observed[at]=not observed[at]
                    for joint in (False,True):
                        r=diagnose(tuple(observed),vv,aa,ss,truth,joint)
                        r.update(length=length,mode=mode,method='joint_budget' if joint else 'hard_initial',truth_index=truth,
                            true_source=ss[truth],initial_flip_index=at)
                        if joint and (not r['truth_preserved'] or r['falsely_unique']):raise AssertionError('joint discrepancy invariant failed')
                        rows[joint].append(r);all_records.append(r)
            metrics[str(length)][mode]={('joint_budget' if joint else 'hard_initial'):summarize(rr) for joint,rr in rows.items()}
        print(json.dumps(dict(length=length,result=metrics[str(length)])),flush=True)
    write_jsonl(output/'simulation_records.jsonl',all_records)
    write_json(output/'metrics.json',dict(metrics=metrics,source_sha256=sha256_file(__file__),
        parents={n:sha256_file(Path(__file__).with_name(n)) for n in ('p5_identity_query_distance.py','p5_fault_tolerant_identity.py','p5_origin_identifiability.py')},
        records_sha256=sha256_file(output/'simulation_records.jsonl'),new_model_calls=0,benchmark_labels_read=False,
        scope='Explicit simulator only. Known chronological topology and error identities; occupancy and edge properties may contain one flipped bit. All subsequent queried facts are exact in this experiment. Joint budget covers the one error already spent in initial observations. Real neural readers need not obey this bound; graph topology errors and multi-error/correlated failures are not covered.'))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True)
    run(p.parse_args().output)
