"""Frozen role/position/length-only prior and paired evaluation on the known development set."""
import argparse
from collections import Counter, defaultdict
from time import perf_counter_ns

import numpy as np
from p3f_common import OUT, ROOT, frozen
from fa_exp.io import digest, read_json, read_jsonl, sha256_file, write_json, write_jsonl
from p2_common import public_actor
from p5_transport_calibrate import DEST, evaluate, verify_features
from prepare_p3_pilot import selected_labels

TARGET = ROOT/'results/paper_readiness_v1/controls'
FIELD = ROOT/'results/p5_field_witness_v2b'
SEED = 20261118
SHRINKAGE = 8


def features(row, candidates):
    roles = {h['step_id']:public_actor(h['agent_id']).casefold() for h in row['headers']}
    n = len(candidates)
    for i, step in enumerate(candidates):
        role = roles[step]
        yield step, (min(i, 15),), (n, i), (role, n, i)


def prepare():
    manifest = verify_features()
    splits = frozen()['splits']
    records = {s:list(read_jsonl(DEST/f'features/{s}_features.jsonl')) for s in ('train','dev')}
    audit = {r['trace_id']:r for r in read_jsonl(OUT/'input_audit.jsonl') if r['split'] in records}
    if any(set(splits[s])!={r['trace_id'] for r in records[s]} for s in records):
        raise ValueError('unexpected split')
    tr, dv = [{r['group_id'] for r in records[s]} for s in ('train','dev')]
    if tr & dv:
        raise ValueError('train and development task groups overlap')
    labels = selected_labels(set(splits['train']))
    positives, exposure = Counter(), Counter()
    for r in records['train']:
        tid = r['trace_id']
        pool = audit[tid]['candidate_order']
        for step, *levels in features(r, pool):
            for level in [(),*levels]:
                exposure[level] += 1
                positives[level] += step in labels[tid]['gold_step_ids']
    def prior(levels):
        p = (positives[()]+1)/(exposure[()]+2)
        for level in levels:
            p = (positives[level]+SHRINKAGE*p)/(exposure[level]+SHRINKAGE)
        return p
    old_paths = {tag:OUT/f'evaluation/{tag}/dev/predictions.jsonl' for tag in ('lr2e-5_s42',)}
    old = {tag:{r['trace_id']:r for r in read_jsonl(p)} for tag,p in old_paths.items()}
    # Use archived decisions only. The postprocessor stores earlier gold-free input records.
    field = {r['trace_id']:r for r in read_jsonl(FIELD/'dev_predictions.jsonl')}
    paths = read_json(FIELD/'dev.json')
    strict = {r['trace_id']:r for r in paths['records']}
    rows = []
    for r in records['dev']:
        tid = r['trace_id']
        base = r['base_answer']['choice']
        pool = audit[tid]['candidate_order']
        for model in old.values():
            if model[tid]['public_request_sha256']!=r['base_request_sha256'] or model[tid]['candidate_order']!=pool or not model[tid]['valid_output']:
                raise ValueError('archived native result does not match public request')
        if old['lr2e-5_s42'][tid]['pred_step_id']!=base:
            raise ValueError('P3 mismatch')
        start = perf_counter_ns()
        scores = {s:prior(levels) for s,*levels in features(r,pool)}
        independent = max(pool,key=scores.__getitem__)
        gated = max((s for s in pool if s in r['pool']),key=scores.__getitem__) if r['route']=='review' else base
        elapsed = (perf_counter_ns()-start)/1e6
        q = strict[tid]
        decisions = dict(p3=base,
                         structure=independent, gated_structure=gated, strict=q['strict'],
                         field_v2=field[tid]['selected'])
        rows.append(dict(trace_id=tid, group_id=r['group_id'], route=r['route'], scores=scores,
                         decisions=decisions, cpu_ms=elapsed))
    TARGET.mkdir(parents=True, exist_ok=False)
    write_jsonl(TARGET/'predictions.jsonl', rows)
    write_json(TARGET/'seal.json',dict(source_sha256=sha256_file(__file__), predictions_sha256=sha256_file(TARGET/'predictions.jsonl'),
            train_label_digest=digest(labels), source_files={str(p.relative_to(ROOT)):sha256_file(p) for p in [*old_paths.values(),FIELD/'dev_predictions.jsonl',FIELD/'dev.json']},
            feature_hashes=[manifest[k] for k in ('training_feature_sha256','development_feature_sha256')],
            seed=SEED, shrinkage=SHRINKAGE, train_n=len(labels), dev_n=len(rows), levels=['global','absolute_position_capped_at_15','length_position','role_length_position'],
            train_task_groups=len(tr), dev_task_groups=len(dv), overlap=0))


def paired(scored, features, left, right):
    groups = defaultdict(list)
    for i,r in enumerate(features):
        groups[r['group_id']].append(i)
    sizes = np.array([len(ix) for ix in groups.values()])
    samples = np.random.default_rng(SEED).integers(len(groups),size=(2000,len(groups)))
    intervals = {}
    for axis in ('agent','step','joint'):
        delta = np.array([int(a[axis+'_correct'])-int(b[axis+'_correct']) for a,b in zip(scored[left],scored[right],strict=True)])
        by_group = np.array([delta[ix].sum() for ix in groups.values()])
        pct = 100*by_group[samples].sum(axis=1)/sizes[samples].sum(axis=1)
        intervals[axis] = dict(delta_pp=100*float(delta.mean()), ci95_pp=np.percentile(pct,[2.5,97.5]).tolist())
    return intervals


def score():
    seal = read_json(TARGET/'seal.json')
    if seal['predictions_sha256']!=sha256_file(TARGET/'predictions.jsonl') or seal['source_sha256']!=sha256_file(__file__):
        raise ValueError('predictions or script changed')
    rows = list(read_jsonl(TARGET/'predictions.jsonl'))
    feats = list(read_jsonl(DEST/'features/dev_features.jsonl'))
    if [r['trace_id'] for r in feats]!=[r['trace_id'] for r in rows]:
        raise ValueError('row alignment')
    labels = selected_labels({r['trace_id'] for r in rows})
    scored, summary = {},{}
    for m in rows[0]['decisions']:
        summary[m], s = evaluate(feats,{r['trace_id']:r['decisions'][m] for r in rows},labels)
        summary[m]['agent'] = sum(r['agent_correct'] for r in s)
        scored[m] = s
    write_jsonl(TARGET/'scored.jsonl',({**r,'method':m} for m,s in scored.items() for r in s))
    pairs = [('p3','structure'),('strict','p3'),('gated_structure','p3'),('field_v2','strict')]
    write_json(TARGET/'metrics.json',dict(metrics=summary, differences={f'{a} minus {b}':paired(scored,feats,a,b) for a,b in pairs},
        new_model_calls=0, stand_alone_cpu_mean_ms=float(np.mean([r['cpu_ms'] for r in rows])),
        groups=seal['dev_task_groups'], heldout_evaluated=False))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase',choices=('prepare','score'))
    {'prepare':prepare,'score':score}[parser.parse_args().phase]()
