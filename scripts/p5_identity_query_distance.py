"""Source-separating query control for the explicit bounded-error identity simulator."""
import argparse
from collections import defaultdict
from functools import lru_cache
import json
from pathlib import Path
import time
from fa_exp.io import write_json,write_jsonl,sha256_file
from p5_origin_identifiability import enumerate_worlds,encoding,terminal_source
from p5_identity_query_policy import queries,query_value
from p5_fault_tolerant_identity import update,diagnose,summarize


def distance_pick(ids,mismatches,answers,sources,remaining,budget):
    pairs=[(i,j) for ix,i in enumerate(ids) for j in ids[ix+1:] if sources[i]!=sources[j]]
    gains=[]
    for q in remaining:
        gain=sum(1/(2*budget-mismatches[i]-mismatches[j]+1) for i,j in pairs if answers[i][q]!=answers[j][q])
        gains.append((-gain,q))
    return min(gains)[1] if gains else None


def exact_policy(initial,answers,sources,budget,maximum_seconds=30):
    # Distinct queries with identical truth patterns remain separate: each may be
    # corrupted once in the declared global bounded-error model.
    deadline=time.monotonic()+maximum_seconds;initial=tuple(initial);qcount=len(answers[0]);choices={}
    @lru_cache(None)
    def solve(state,remaining):
        if time.monotonic()>deadline:raise TimeoutError('exact tree budget exceeded; no optimality claim')
        ids=tuple(i for i,d in state)
        if len({sources[i] for i in ids})<=1:return 0
        if not remaining:return float('inf')
        mismatches=dict(state);best=float('inf');picked=None;patterns=set()
        for q in remaining:
            pattern=tuple(answers[i][q] for i in ids)
            # Exchangeable query patterns are equivalent at this state only; the
            # remaining multiplicity is preserved by removing just one query.
            if pattern in patterns:continue
            patterns.add(pattern);rest=tuple(x for x in remaining if x!=q);costs=[]
            for value in (False,True):
                branch,mm=update(ids,mismatches,answers,q,value,budget)
                if branch:costs.append(solve(tuple((i,mm[i]) for i in branch),rest))
            cost=1+max(costs,default=0)
            if cost<best:best=cost;picked=q
        choices[(state,remaining)]=picked
        return best
    start=time.perf_counter();state=tuple((i,0) for i in initial);remaining=tuple(range(qcount))
    value=solve(state,remaining)
    def selector(ids,mismatches,available):
        st=tuple((i,mismatches[i]) for i in ids);rr=tuple(available)
        solve(st,rr)
        return choices.get((st,rr))
    return selector,dict(optimal_worst_queries=value,states=solve.cache_info().currsize,solve_ms=(time.perf_counter()-start)*1000)


def simulate(initial,answers,sources,truth,selector,flip_at=None):
    ids=tuple(initial);mm={i:0 for i in ids};remaining=list(range(len(answers[truth])));asked=[]
    while len({sources[i] for i in ids})>1 and remaining:
        q=selector(ids,mm,remaining)
        if q is None:break
        value=answers[truth][q]
        if len(asked)==flip_at:value=not value
        ids,mm=update(ids,mm,answers,q,value,1);remaining.remove(q)
        asked.append(dict(query_index=q,observed=value,compatible_worlds=len(ids)))
    roots=sorted({sources[i] for i in ids})
    return dict(roots=roots,queries=asked,truth_preserved=truth in ids,empty=not ids,
        correctly_unique=len(roots)==1 and roots[0]==sources[truth],
        falsely_unique=len(roots)==1 and roots[0]!=sources[truth])


def run(output):
    output.mkdir(parents=True,exist_ok=False);metrics={};details=[];optimal_records=[]
    for length in (3,4,5):
        worlds=enumerate_worlds(length);ss=[terminal_source(w) for w in worlds];qq=queries(length)
        answers=[tuple(query_value(w,q) for q in qq) for w in worlds];groups=defaultdict(list)
        for i,w in enumerate(worlds):groups[encoding(w,'independent_properties')].append(i)
        membership={i:ids for ids in groups.values() for i in ids};policies={};exact_status={}
        if length<=4:
            for ids in groups.values():
                if len({ss[i] for i in ids})<=1:continue
                try:
                    policy,status=exact_policy(ids,answers,ss,1)
                    for i in ids:policies[i]=policy
                    exact_status[str(ids)]=status
                    optimal_records.append(dict(length=length,world_ids=ids,**status))
                except TimeoutError as exc:
                    exact_status[str(ids)]=dict(error=str(exc))
        results={}
        methods=('greedy_source','distance')+(('exact',) if length<=4 else ())
        for method in methods:
            for noise in ('none','one_flip'):
                rows=[]
                for truth in range(len(worlds)):
                    ids=membership[truth]
                    if method=='exact' and len({ss[i] for i in ids})>1 and truth not in policies:
                        continue
                    for at in ([None] if noise=='none' else range(len(qq))):
                        if method=='greedy_source':r=diagnose(ids,answers,ss,1,truth,flip_at=at)
                        else:
                            selector=policies.get(truth) if method=='exact' else lambda ii,mm,rr:distance_pick(ii,mm,answers,ss,rr,1)
                            r=simulate(ids,answers,ss,truth,selector,flip_at=at)
                        r.update(length=length,method=method,noise=noise,truth_index=truth,
                            perturbation_applied=at is not None and at<len(r['queries']))
                        if not r['truth_preserved'] or r['falsely_unique']:raise AssertionError('bounded-noise soundness failed')
                        rows.append(r);details.append(r)
                results[method+'_'+noise]=summarize(rows)
                results[method+'_'+noise]['perturbation_applied']=sum(r['perturbation_applied'] for r in rows)
        metrics[str(length)]=dict(worlds=len(worlds),results=results,exact_groups=exact_status,
            exact_scope='Only n<=4; time-limited failures excluded and explicitly shown, never reported as exact optimal results.')
    write_jsonl(output/'simulation_records.jsonl',details);write_json(output/'exact_groups.json',optimal_records)
    report=dict(metrics=metrics,source_sha256=sha256_file(__file__),
        parents={n:sha256_file(Path(__file__).with_name(n)) for n in ('p5_origin_identifiability.py','p5_identity_query_policy.py','p5_fault_tolerant_identity.py')},
        records_sha256=sha256_file(output/'simulation_records.jsonl'),new_model_calls=0,benchmark_labels_read=False,
        scope='Known source-separation and exact decision-tree controls in the I75 explicit single-error simulator. Not a novel theorem, independent-noise assumption, benchmark gain, or actual neural query timing. Initial graph attributes remain perfect.')
    write_json(output/'metrics.json',report)
    print(json.dumps({n:{k:dict(total_queries=v['total_queries'],correctly_unique=v['correctly_unique'],falsely_unique=v['falsely_unique'],perturbation_applied=v['perturbation_applied']) for k,v in m['results'].items()} for n,m in metrics.items()},indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True)
    run(p.parse_args().output)
