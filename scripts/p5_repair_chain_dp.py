"""Exact counted repair-frontier DP for independent binary copy/constant chains.

The model class is explicit. It does NOT cover arbitrary agents or general DAG
merges. No probabilistic interpretation of equally counted worlds is assumed.
"""
import argparse
from collections import Counter
import hashlib
from itertools import product
import json
from pathlib import Path
import random
import time
from p3f_common import ROOT
from fa_exp.io import read_json, read_jsonl, write_json, write_jsonl, sha256_file
from p5_repair_prior_projection import select
from p5_selective_ownership import PRIMARY, METHODS, worlds, replay as enumerated_replay


def property_counts(values, ownership):
    if not values or len(ownership) != len(values)-1:
        raise ValueError('one operation per adjacent transition required')
    if any(v not in ('yes', 'no', 'unclear') for v in values) or any(o not in ('inherit', 'overwrite', 'unknown') for o in ownership):
        raise ValueError('invalid value or operation')
    allowed = lambda v: (0, 1) if v == 'unclear' else (int(v == 'yes'),)
    # State 0 means currently good; state t>0 is the last bad assignment at t.
    current = Counter({1 if v else 0: 1 for v in allowed(values[0])})
    for t, (value, op) in enumerate(zip(values[1:], ownership), 2):
        after = Counter()
        for previous, multiplicity in current.items():
            for bit in allowed(value):
                if op in ('inherit', 'unknown') and bool(previous) == bool(bit):
                    after[previous] += multiplicity
                if op in ('overwrite', 'unknown'):
                    after[t if bit else 0] += multiplicity
        current = after
    return dict(current)


def counted_roots(values, ownership):
    if not values or len(values) != len(ownership) or len({len(row) for row in values}) != 1:
        raise ValueError('rectangular property matrices required')
    marginals = [property_counts(v, op) for v, op in zip(values, ownership)]
    # In a chain, repairing at t succeeds iff t is at or after every surviving
    # bad assignment. The earliest joint repair is the maximum of their times.
    # Count max via product of cumulative counts, without Cartesian expansion.
    counts = {}; previous = 0; cumulative = [0]*len(marginals)
    for t in range(len(values[0])+1):
        mass = 1
        for q, marginal in enumerate(marginals):
            cumulative[q] += marginal.get(t, 0)
            mass *= cumulative[q]
        difference = mass-previous
        if difference:
            counts['no_failure' if t == 0 else f's{t:04d}'] = difference
        previous = mass
    return counts


def query_counts(values, ownership, edge):
    q, at = edge; branches = {}
    for answer in ('inherit', 'overwrite'):
        changed = [list(row) for row in ownership]; changed[q][at-1] = answer
        branches[answer] = counted_roots(values, changed)
    return branches


def replay(values, ownership_answers, prior, method, key):
    length = len(values[0]); edges = [(q, t) for q in range(len(values)) for t in range(1, length)]
    order = sorted(range(len(edges)), key=lambda i: (edges[i][1], edges[i][0]))
    if method in (PRIMARY, 'reverse', 'world_balance'): order.reverse()
    if method.startswith('random_'):
        seed = int.from_bytes(hashlib.sha256((key+'|'+method).encode()).digest()[:8], 'big')
        random.Random(seed).shuffle(order)
    remaining = list(order); owned = [['unknown']*(length-1) for _ in values]
    current = counted_roots(values, owned); initial = sum(current.values()); asked = []
    while len(current) > 1:
        choices = []
        for i in remaining:
            branches = query_counts(values, owned, edges[i])
            if not all(branches.values()): continue
            counts = [len(b) for b in branches.values()]
            if method == PRIMARY:
                if min(counts) == len(current): continue
                rank = (max(counts), sum(counts), max(sum(b.values()) for b in branches.values()), order.index(i))
            elif method == 'world_balance':
                rank = (max(sum(b.values()) for b in branches.values()), order.index(i))
            else:
                rank = (order.index(i),)
            choices.append((rank, i, branches))
        if not choices: break
        _, i, branches = min(choices, key=lambda x:(x[0],x[1])); q, at = edges[i]
        before = sorted(current); answer = ownership_answers[q][at-1]
        if answer != 'unknown':
            if answer not in branches: raise ValueError('invalid operation answer')
            owned[q][at-1] = answer; current = branches[answer]
        asked.append(dict(property=f'c{q+1}', step_id=f's{at+1:04d}', answer=answer,
            roots_before=before, roots_after=sorted(current), worlds_remaining=sum(current.values())))
        remaining.remove(i)
    return dict(choice=select(current, prior), roots=sorted(current), queries=asked,
        initial_worlds=initial, remaining_worlds=sum(current.values()))


def audit(output):
    if output.exists(): raise FileExistsError(output)
    rng = random.Random(202611141930); checks = []
    # Exhaustive one-property, plus heterogeneous two-property cases.
    samples = [([list(v)], [list(o)]) for v in product(('yes','no','unclear'), repeat=3) for o in product(('inherit','overwrite','unknown'),repeat=2)]
    samples += [([[rng.choice(('yes','no','unclear')) for _ in range(3)] for _ in range(2)],
        [[rng.choice(('inherit','overwrite','unknown')) for _ in range(2)] for _ in range(2)]) for _ in range(300)]
    for values, ops in samples:
        _, bank = worlds(values); flat = [o for row in ops for o in row]
        expected = Counter(w['root'] for w in bank if all(o=='unknown' or w['operations'][i]==o for i,o in enumerate(flat)))
        actual = counted_roots(values,ops)
        if actual != expected: raise AssertionError((values,ops,expected,actual))
        checks.append(dict(values=values,ownership=ops,counts=actual))
    parent=ROOT/'results/p5_selective_ownership_v1'
    seal=read_json(parent/'seal.json')
    if seal['decisions_sha256']!=sha256_file(parent/'decisions.jsonl'):raise ValueError('parent changed')
    priors={r['trace_id']:r['prior']['probabilities'] for r in read_jsonl(ROOT/'results/p5_repair_prior_projection_v1/decisions.jsonl')}
    priors.update({r['trace_id']:r['prior']['probabilities'] for r in read_jsonl(ROOT/'results/p5_fresh_repair_stress_v2/comparison/decisions.jsonl')})
    timings=[];matches=[]
    for row in read_jsonl(parent/'decisions.jsonl'):
        key=row['group']+'__'+row['trace_id']
        for method in METHODS:
            start=time.perf_counter_ns();dp=replay(row['states'],row['ownership'],priors[row['trace_id']],method,key);elapsed=(time.perf_counter_ns()-start)/1e6
            previous=row['methods'][method]
            if any(dp[k]!=previous[k] for k in dp):raise AssertionError('query sequence or count differs')
            matches.append(dict(trace_id=row['trace_id'],group=row['group'],method=method,**dp))
            if method==PRIMARY:
                start=time.perf_counter_ns();enum=enumerated_replay(row['states'],row['ownership'],priors[row['trace_id']],method,key);oldtime=(time.perf_counter_ns()-start)/1e6
                if dp!=enum:raise AssertionError('fresh enumerator parity failed')
                timings.append(dict(trace_id=row['trace_id'],dp_ms=elapsed,enumerated_ms=oldtime))
    scaling=[]
    for length, count in ((8,3),(16,3),(32,6),(64,6),(128,12)):
        values=[['yes']*length for _ in range(count)];ops=[['unknown']*(length-1) for _ in range(count)]
        start=time.perf_counter_ns();result=counted_roots(values,ops);elapsed=(time.perf_counter_ns()-start)/1e6
        total=2**(count*(length-1))
        if sum(result.values())!=total or len(result)!=length:raise AssertionError('scaling closed form differs')
        scaling.append(dict(length=length,properties=count,possible_roots=len(result),explicit_world_count=str(total),dp_ms=elapsed,
            scope='Exact counted-root computation only; not full adaptive query policy, and no enumerator timing for these large cases.'))
    output.mkdir(parents=True)
    write_jsonl(output/'small_world_checks.jsonl',checks);write_jsonl(output/'query_parity.jsonl',matches)
    write_jsonl(output/'paired_cpu_times.jsonl',timings)
    result=dict(source_sha256=sha256_file(__file__),parent_decision_sha256=sha256_file(parent/'decisions.jsonl'),
        exhaustive_one_property_checks=243,random_two_property_checks=300,exact_query_sequence_matches=len(matches),
        paired_cpu_mean_ms={k:sum(t[k] for t in timings)/len(timings) for k in ('dp_ms','enumerated_ms')},scaling=scaling,
        labels_read=False,new_model_calls=0,changed_attributions=0,heldout_allowed=False,
        proof='Each independent property is either currently good (root0) or bad with a last assignment time r. Copy preserves r; a constant write resets r to current t when bad and to0 when good. At terminal, a repair at t clears all properties exactly when t>=each surviving r, hence joint earliest repair=max(r). Independent property worlds factor, so product cumulative counts gives the exact distribution of this maximum. This counts model worlds, not calibrated probabilities.',
        limitation='Only unconditional independent-property copy/constant CHAIN semantics. General DAG branches, conditional tool responses, unknown public task schemas and incorrect accepted observations are outside this proof. Identical predictions mean zero accuracy evidence; novelty is not established.')
    write_json(output/'audit.json',result);print(json.dumps(result,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True)
    audit(p.parse_args().output)
