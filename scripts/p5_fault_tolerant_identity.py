"""Finite bounded-noise active identity diagnosis; no benchmark or model claims."""
import argparse
from collections import Counter,defaultdict
import json
from pathlib import Path
from fa_exp.io import write_json,write_jsonl,sha256_file
from p5_origin_identifiability import enumerate_worlds,encoding,terminal_source
from p5_identity_query_policy import queries,query_value


def compatible(ids,mismatches,budget):
    return tuple(i for i in ids if mismatches[i]<=budget)


def update(ids,mismatches,answers,query_index,value,budget):
    # Erasure supplies no constraint. A deterministic observation can still be wrong.
    next_mismatches=dict(mismatches)
    if value is not None:
        for i in ids:next_mismatches[i]+=int(answers[i][query_index]!=value)
    return compatible(ids,next_mismatches,budget),next_mismatches


def pick(ids,mismatches,answers,sources,remaining,budget):
    scores=[]
    for q in remaining:
        branches=[update(ids,mismatches,answers,q,v,budget)[0] for v in (False,True)]
        # Robust source-set size first, hypothesis count second. No true world used.
        root_sizes=[len({sources[i] for i in branch}) for branch in branches]
        world_sizes=list(map(len,branches))
        scores.append(((max(root_sizes),sum(root_sizes),max(world_sizes),sum(world_sizes),q),q))
    return min(scores)[1] if scores else None


def diagnose(initial,answers,sources,budget,truth,flip_at=None,erase_at=None):
    ids=tuple(initial);mismatches={i:0 for i in ids};remaining=list(range(len(answers[truth])));asked=[]
    while len({sources[i] for i in ids})>1 and remaining:
        q=pick(ids,mismatches,answers,sources,remaining,budget)
        observed=answers[truth][q]
        if len(asked)==flip_at:observed=not observed
        if len(asked)==erase_at:observed=None
        ids,mismatches=update(ids,mismatches,answers,q,observed,budget)
        asked.append(dict(query_index=q,observed=observed,compatible_worlds=len(ids)))
        remaining.remove(q)
        if not ids:break
    roots=sorted({sources[i] for i in ids})
    return dict(roots=roots,queries=asked,truth_preserved=truth in ids,
        falsely_unique=len(roots)==1 and roots[0]!=sources[truth],
        correctly_unique=len(roots)==1 and roots[0]==sources[truth],
        empty=not ids)


def summarize(rows):
    return dict(n=len(rows),correctly_unique=sum(r['correctly_unique'] for r in rows),
        falsely_unique=sum(r['falsely_unique'] for r in rows),empty=sum(r['empty'] for r in rows),
        truth_preserved=sum(r['truth_preserved'] for r in rows),
        total_queries=sum(len(r['queries']) for r in rows),
        mean_queries=sum(len(r['queries']) for r in rows)/len(rows),
        query_count_distribution=dict(sorted(Counter(len(r['queries']) for r in rows).items())))


def run(output):
    output.mkdir(parents=True,exist_ok=False);metrics={};details=[]
    for length in (3,4,5):
        worlds=enumerate_worlds(length);qq=queries(length);ss=[terminal_source(w) for w in worlds]
        answers=[tuple(query_value(w,q) for q in qq) for w in worlds]
        groups=defaultdict(list)
        for i,w in enumerate(worlds):groups[encoding(w,'independent_properties')].append(i)
        membership={i:ids for ids in groups.values() for i in ids};minimum_distance=[]
        for ids in groups.values():
            distances=[sum(a!=b for a,b in zip(answers[i],answers[j],strict=True))
                for ix,i in enumerate(ids) for j in ids[ix+1:] if ss[i]!=ss[j]]
            if distances:minimum_distance.append(min(distances))
        current={}
        for budget in (0,1):
            for noise in ('none','one_flip','one_erasure'):
                rows=[]
                for truth in range(len(worlds)):
                    positions=[None] if noise=='none' else range(len(qq))
                    for at in positions:
                        r=diagnose(membership[truth],answers,ss,budget,truth,
                            flip_at=at if noise=='one_flip' else None,erase_at=at if noise=='one_erasure' else None)
                        # Cases whose position is after stopping contain no injected error;
                        # record this explicitly rather than claiming all were perturbed.
                        r.update(truth_index=truth,true_source=ss[truth],length=length,budget=budget,noise=noise,
                            perturbation_position=at,perturbation_applied=at is not None and at<len(r['queries']))
                        rows.append(r);details.append(r)
                key=f'budget{budget}_{noise}';current[key]=summarize(rows)
                current[key]['perturbation_applied']=sum(r['perturbation_applied'] for r in rows)
                applied=[r for r in rows if r['perturbation_applied']]
                current[key]['applied_subset']=summarize(applied) if applied else None
                if budget==1 and any(not r['truth_preserved'] or r['falsely_unique'] for r in rows):
                    raise AssertionError('bounded-noise compatible-set invariant failed')
        metrics[str(length)]=dict(worlds=len(worlds),public_groups=len(groups),queries_available=len(qq),
            ambiguous_public_groups=len(minimum_distance),cross_source_full_answer_minimum_distances=dict(Counter(minimum_distance)),results=current)
    write_jsonl(output/'simulation_records.jsonl',details)
    report=dict(metrics=metrics,source_sha256=sha256_file(__file__),parents={n:sha256_file(Path(__file__).with_name(n)) for n in ('p5_origin_identifiability.py','p5_identity_query_policy.py')},
        records_sha256=sha256_file(output/'simulation_records.jsonl'),new_model_calls=0,benchmark_labels_read=False,
        assumptions='Explicit two-error chronological simulator. Initial occupancy/edge attributes are perfect. Named identity and terminal identity queries refer to the simulator state. At most one query answer is flipped; erasures impose no constraint. These assumptions are not established for neural readers.',
        scope='Classical bounded-error version-space diagnosis, not new mathematics or measured Who&When gains. Query redundancy does not make LLM errors independent. A source is output only if every world within the declared discrepancy budget agrees; otherwise retain a set/abstain. No test labels or reference answers used.')
    write_json(output/'metrics.json',report)
    print(json.dumps({n:dict(worlds=m['worlds'],minimum_distances=m['cross_source_full_answer_minimum_distances'],results={k:{a:b for a,b in r.items() if a not in ('query_count_distribution','applied_subset')} for k,r in m['results'].items()}) for n,m in metrics.items()},indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True)
    run(p.parse_args().output)
