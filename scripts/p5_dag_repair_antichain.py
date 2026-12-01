"""Exact minimal repairs for declared monotone binary DAGs, not inferred causality.

Each intervention forces one candidate node's output to good. Operators remain
fixed; repair cannot make a good output bad. Actual agents need not satisfy any
of these assumptions. An edge alone does not determine its operator.
"""
import argparse
from collections import Counter
from itertools import combinations
import json
from pathlib import Path
import random
import time
from p3f_common import ROOT
from fa_exp.io import write_json, write_jsonl, sha256_file


def validate(nodes, sinks, candidates):
    seen = set()
    for node in nodes:
        key, op, parents = node['id'], node['op'], node['parents']
        if key in seen or len(set(parents)) != len(parents) or not set(parents) <= seen:
            raise ValueError('unique topologically ordered nodes/parents required')
        if op not in ('good', 'bad', 'copy', 'any_bad', 'all_bad'):
            raise ValueError('unknown operator')
        required = 0 if op in ('good', 'bad') else 1 if op == 'copy' else None
        if required is not None and len(parents) != required:
            raise ValueError('operator arity differs')
        if required is None and len(parents) < 2:
            raise ValueError('explicit multi-input operator needs >=2 parents')
        seen.add(key)
    if not nodes or not sinks or not set(sinks) <= seen or not set(candidates) <= seen:
        raise ValueError('unknown or missing nodes/sinks/candidates')
    if len(set(sinks)) != len(sinks) or len(set(candidates)) != len(candidates):
        raise ValueError('duplicate sinks/candidates')


def minimal(family):
    """Discard supersets only: all remaining sets are sufficient and minimal."""
    ordered = sorted(set(map(frozenset, family)), key=lambda s: (len(s), sorted(s)))
    kept = []
    for item in ordered:
        if not any(previous <= item for previous in kept):
            kept.append(item)
    return kept


def jointly(families):
    result = [frozenset()]
    for family in families:
        result = minimal(a | b for a in result for b in family)
        if not result:
            break
    return result


def execute(nodes, repairs=()):
    """Independent binary execution oracle used only for declared programs."""
    values = {}
    repairs = set(repairs)
    for n in nodes:
        op = n['op']; pp = [values[p] for p in n['parents']]
        if n['id'] in repairs or op == 'good': value = False
        elif op == 'bad': value = True
        elif op == 'copy': value = pp[0]
        elif op == 'any_bad': value = any(pp)
        elif op == 'all_bad': value = all(pp)
        else: raise ValueError('unknown operator')
        values[n['id']] = value
    return values


def solve(nodes, sinks, candidates):
    validate(nodes, sinks, candidates)
    allowed = set(candidates); families = {}; observed = {}
    for n in nodes:
        key, op, pp = n['id'], n['op'], n['parents']
        if op == 'good':
            bad = False; family = [frozenset()]
        elif op == 'bad':
            bad = True; family = []
        elif op == 'copy':
            bad = observed[pp[0]]; family = families[pp[0]]
        elif op == 'any_bad':
            bad = any(observed[p] for p in pp)
            family = jointly(families[p] for p in pp)
        else:
            bad = all(observed[p] for p in pp)
            family = minimal(item for p in pp for item in families[p])
        # Repair of this output is always an option in this explicit model.
        # If it is already good, the empty repair dominates that intervention.
        families[key] = minimal([*family, frozenset([key])] if key in allowed else family)
        observed[key] = bad
    final = jointly(families[p] for p in sinks)
    singletons = {next(iter(s)) for s in final if len(s) == 1}
    ordered = [n['id'] for n in nodes if n['id'] in singletons]
    failing = any(observed[p] for p in sinks)
    return dict(observed=observed,
        minimal_repairs=[sorted(s) for s in final],
        single_step_repairs=ordered,
        earliest_single_step_repair=ordered[0] if ordered else None,
        status='no_failure' if not failing else 'single_step_repair' if ordered else 'multiple_step_repair_only' if final else 'no_candidate_repair',
        per_node_minimal_repairs={k:[sorted(s) for s in v] for k,v in families.items()})


def exhaustive(nodes, sinks, candidates):
    sufficient = []
    for size in range(len(candidates)+1):
        for subset in combinations(candidates, size):
            observed = execute(nodes, subset)
            if not any(observed[s] for s in sinks):
                sufficient.append(frozenset(subset))
    return [sorted(s) for s in minimal(sufficient)]


def examples():
    return [
        dict(name='old_artifact_reused_after_intermediate_repair',
            nodes=[dict(id='s1',op='bad',parents=[]),dict(id='s2',op='copy',parents=['s1']),
                dict(id='s3',op='good',parents=[]),dict(id='s4',op='copy',parents=['s1'])],
            sinks=['s4'],candidates=['s1','s2','s3','s4']),
        dict(name='same_topology_any_bad_merge',
            nodes=[dict(id='s1',op='bad',parents=[]),dict(id='s2',op='bad',parents=[]),
                dict(id='s3',op='any_bad',parents=['s1','s2'])],sinks=['s3'],candidates=['s1','s2','s3']),
        dict(name='same_topology_all_bad_merge',
            nodes=[dict(id='s1',op='bad',parents=[]),dict(id='s2',op='bad',parents=[]),
                dict(id='s3',op='all_bad',parents=['s1','s2'])],sinks=['s3'],candidates=['s1','s2','s3']),
        dict(name='two_separate_outputs_without_single_repair',
            nodes=[dict(id='s1',op='bad',parents=[]),dict(id='s2',op='bad',parents=[]),
                dict(id='s3',op='copy',parents=['s1']),dict(id='s4',op='copy',parents=['s2'])],
            sinks=['s3','s4'],candidates=['s1','s2','s3','s4']),
        dict(name='independent_same_bad_write',
            nodes=[dict(id='s1',op='bad',parents=[]),dict(id='s2',op='bad',parents=[]),
                dict(id='s3',op='copy',parents=['s2'])],sinks=['s3'],candidates=['s1','s2','s3']),
        dict(name='empty_candidate_pool',nodes=[dict(id='s1',op='bad',parents=[])],sinks=['s1'],candidates=[]),
        dict(name='no_failure',nodes=[dict(id='s1',op='good',parents=[])],sinks=['s1'],candidates=['s1'])]


def run(output):
    if output.exists(): raise FileExistsError(output)
    rng = random.Random(202611150120)
    population = examples()
    for i in range(500):
        count = rng.randint(4,8); nodes=[]
        for at in range(count):
            options = ['good','bad'] + (['copy'] if at else []) + (['any_bad','all_bad'] if at >= 2 else [])
            op = rng.choice(options)
            width = 0 if op in ('good','bad') else 1 if op=='copy' else rng.randint(2,min(at,3))
            parents=sorted(rng.sample([n['id'] for n in nodes],width))
            nodes.append(dict(id=f'n{at+1}',op=op,parents=parents))
        sinks=[n['id'] for n in nodes[-rng.randint(1,min(3,count)):]]
        candidates=[n['id'] for n in nodes if rng.random()<.8]
        population.append(dict(name=f'random_{i:03d}',nodes=nodes,sinks=sinks,candidates=candidates))
    checks=[]
    for case in population:
        start=time.perf_counter_ns();result=solve(case['nodes'],case['sinks'],case['candidates']);elapsed=(time.perf_counter_ns()-start)/1e6
        oracle=exhaustive(case['nodes'],case['sinks'],case['candidates'])
        if result['minimal_repairs']!=oracle or result['observed']!=execute(case['nodes']):
            raise AssertionError(case['name'])
        checks.append(dict(**case,result=result,exhaustive_minimal_repairs=oracle,solver_ms=elapsed))
    output.mkdir(parents=True)
    write_jsonl(output/'checks.jsonl',checks)
    report=dict(source_sha256=sha256_file(__file__),explicit_examples=7,random_dags=500,
        exact_exhaustive_matches=len(checks),status_counts=dict(Counter(c['result']['status'] for c in checks)),
        mean_solver_ms=sum(c['solver_ms'] for c in checks)/len(checks),
        new_model_calls=0,benchmark_labels_read=False,changed_benchmark_predictions=0,heldout_allowed=False,
        proof='For each node maintain an antichain of inclusion-minimal candidate sets that force its output good. A bad constant needs a local intervention; copy inherits its parent antichain; any_bad requires jointly repairing every parent; all_bad requires repairing any parent. Add the current candidate node as a singleton repair option. Supersets can be pruned because the fixed monotone program cannot be made bad by additional good-forcing interventions. Joint sink success combines all sink antichains. Induction over the DAG gives exact sufficiency and completeness within this declared model.',
        limits='Known unconditional monotone binary operators and fixed topology only. No inference of those operators from logs. Conditional re-planning, nonmonotone dependencies, missing outputs and wrong accepted observations are not covered. Antichains may grow exponentially. This is standard monotone circuit/fault-tree reasoning and a CPU correctness diagnostic, not a novelty claim or measured real-agent counterfactual.')
    write_json(output/'audit.json',report)
    print(json.dumps(report,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True)
    run(p.parse_args().output)
