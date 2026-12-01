"""Preserve unknown requirement histories until source-level selection.

This is a belief-function diagnostic under an explicit factorized score model,
not a calibrated probability guarantee or a new graph-theory result.
"""
import argparse
from itertools import product
import json
from pathlib import Path
import time
from p3f_common import ROOT
from fa_exp.io import read_json, read_jsonl, write_json, write_jsonl, sha256_file
from p5_context_pilot import sealed_run
from p5_requirement_identity import GATE

PARENT = ROOT / 'results/p5_requirement_identity_v1'
DEST = ROOT / 'results/p5_requirement_belief_v2'
VALUES = ('yes', 'no', 'unclear')
SOURCES = ('s0001', 's0002', 's0003', 'unclear')


def compatible_sources(values):
    """Enumerate all Boolean completions; unknown never means satisfied."""
    if len(values) != 6 or any(v not in VALUES for v in values):
        raise ValueError('two requirements, three observations each required')
    result = set()
    for bits in product(*[(False, True) if v == 'unclear' else (v == 'yes',) for v in values]):
        histories = (bits[:3], bits[3:])
        final = [h for h in histories if h[-1]]
        if len(final) != 1:
            result.add('unclear')
            continue
        h = final[0]
        at = 2
        while at > 0 and h[at - 1]:
            at -= 1
        result.add(f's{at + 1:04d}')
    return tuple(s for s in SOURCES if s in result)


FOCAL_SETS = [(vv, compatible_sources(vv)) for vv in product(VALUES, repeat=6)]


def belief_source(matrix):
    pp = [a['probabilities'] for c in ('c1', 'c2') for a in matrix[c]]
    if len(pp) != 6 or any(set(p) != set(VALUES) or any(v < 0 or v > 1 for v in p.values())
                          or abs(sum(p.values()) - 1) > len(p) * .000051 + .00001 for p in pp):
        raise ValueError('invalid local scores')
    # Native probabilities are rounded to four decimals. Normalize only within
    # the original API's declared rounding tolerance; do not recalibrate scores.
    pp = [{k: v / sum(values.values()) for k, v in values.items()} for values in pp]
    belief = dict.fromkeys(SOURCES, 0.0)
    plausibility = dict.fromkeys(SOURCES, 0.0)
    total = 0.0
    for vv, possible in FOCAL_SETS:
        mass = 1.0
        for p, value in zip(pp, vv, strict=True):
            mass *= p[value]
        total += mass
        for source in possible:
            plausibility[source] += mass
        if len(possible) == 1:
            belief[possible[0]] += mass
    if abs(total - 1) > 1e-4:
        raise ValueError('focal score mass not normalized')
    best = max(SOURCES, key=lambda s: belief[s])
    robust_margin = belief[best] - max(plausibility[s] for s in SOURCES if s != best)
    selected = best if belief[best] >= .55 and robust_margin >= .15 else 'unclear'
    return selected, dict(belief=belief, plausibility=plausibility,
                          best=best, robust_margin=robust_margin, mass_sum=total)


def source_hashes():
    return {n: sha256_file(ROOT / 'scripts' / n) for n in
            (Path(__file__).name, 'p5_requirement_identity.py', 'p5_identity_survival.py')}


def freeze():
    DEST.mkdir(parents=True, exist_ok=False)
    parents = [PARENT / 'inputs/plan.json', PARENT / 'freeze.json']
    write_json(DEST / 'freeze.json', dict(source=source_hashes(),
        parents={str(p.relative_to(ROOT)): sha256_file(p) for p in parents},
        primary='source_belief', probability=.55, margin=.15, gate=GATE,
        rule='Each ternary local state contributes its existing score to a focal set of all compatible Boolean histories. Product scores over six queries; aggregate singleton source support and source plausibility. Accept only singleton belief >= .55 and belief minus every rival plausibility >= .15; otherwise unclear.',
        assumptions='Product factorization of correlated model scores is a diagnostic assumption, not empirical independence, calibrated source probability, or a coverage guarantee. Unknown is a set of possible states, never a negative answer. Zero or multiple terminal violations are unresolved.',
        promotion='Original I80 presence gate plus source >=28/32, each class >=6, <=1 regression from I72 direct, <=1 false-certain unknown, and no fewer correct than I80 hard lineage. Passing only permits fresh mechanism confirmation; no immediate real-log or heldout evaluation.',
        scope='Frozen before I80 predictions. Reuses all 192 actual local calls, no prompt, evidence, candidate, threshold or backbone changes. This is standard uncertainty propagation, not a novelty claim.'))
    print(json.dumps(dict(freeze_sha256=sha256_file(DEST / 'freeze.json'), status='prepared_not_scored')))


def score(output):
    f = read_json(DEST / 'freeze.json')
    if f['source'] != source_hashes() or f['gate'] != GATE:
        raise ValueError('frozen implementation changed')
    for p, h in f['parents'].items():
        if sha256_file(ROOT / p) != h:
            raise ValueError('parent changed')
    status, raw = sealed_run(PARENT / 'run')
    plan = read_json(PARENT / 'inputs/plan.json')
    if status['plan_sha256'] != sha256_file(PARENT / 'inputs/plan.json') or list(raw) != [c['trace_id'] for c in plan['cases']]:
        raise ValueError('complete sealed parent run required')
    old = list(read_jsonl(PARENT / 'comparison/decisions.jsonl'))
    parent_seal = read_json(PARENT / 'comparison/seal.json')
    if parent_seal['decisions_sha256'] != sha256_file(PARENT / 'comparison/decisions.jsonl') or parent_seal['prediction_sha256'] != status['prediction_sha256']:
        raise ValueError('parent decisions are not sealed')
    pending = []
    for r in old:
        started = time.perf_counter_ns()
        selected, audit = belief_source(r['matrix'])
        pending.append(dict(trace_id=r['trace_id'], family=r['family'],
            choices={**r['choices'], 'source_belief': selected}, audit=audit,
            cpu_ms=(time.perf_counter_ns() - started) / 1e6))
    output.mkdir(parents=True, exist_ok=False)
    write_jsonl(output / 'decisions.jsonl', pending)
    write_json(output / 'seal.json', dict(decisions_sha256=sha256_file(output / 'decisions.jsonl'),
        prediction_sha256=status['prediction_sha256'], freeze_sha256=sha256_file(DEST / 'freeze.json'),
        labels_read=False))
    labels = read_json(ROOT / 'results/p5_identity_survival_v1/local_labels.json')
    if sha256_file(ROOT / 'results/p5_identity_survival_v1/local_labels.json') != read_json(PARENT / 'freeze.json')['parent_root_labels_sha256']:
        raise ValueError('local scoring labels changed')
    scored = [{**r, 'label': labels[r['trace_id']]['source']} for r in pending]
    metrics = {}
    for method in pending[0]['choices']:
        per = {c: sum(r['label'] == c and r['choices'][method] == c for r in scored) for c in SOURCES}
        regress = sum(r['choices']['i72_direct'] == r['label'] and r['choices'][method] != r['label'] for r in scored)
        false_unknown = sum(r['label'] == 'unclear' and r['choices'][method] != 'unclear' for r in scored)
        metrics[method] = dict(n=32, correct=sum(per.values()), per_class=per,
            regressions_from_i72_direct=regress, false_certain_unknown=false_unknown,
            passed=sum(per.values()) >= GATE['root_correct'] and min(per.values()) >= GATE['root_per_class']
            and regress <= GATE['regressions_from_i72_direct'] and false_unknown <= GATE['false_certain_unknown'])
    parent_metrics = read_json(PARENT / 'comparison/metrics.json')
    result = dict(metrics=metrics, actual_new_model_calls=0, reused_actual_calls=len(raw),
        mean_reused_local_ms_per_episode=sum(r['latency_ms'] for r in raw.values()) / 32,
        mean_cpu_ms=sum(r['cpu_ms'] for r in pending) / 32,
        peak_allocated_mib=parent_metrics['peak_allocated_mib'],
        fresh_confirmation_allowed=parent_metrics['presence']['passed'] and metrics['source_belief']['passed']
        and metrics['source_belief']['correct'] >= metrics['requirement_lineage']['correct'],
        heldout_allowed=False, assumptions=f['assumptions'])
    write_jsonl(output / 'scored.jsonl', scored)
    write_json(output / 'metrics.json', result)
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=('freeze', 'score'))
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    if args.phase == 'freeze':
        freeze()
    else:
        score(args.output)
