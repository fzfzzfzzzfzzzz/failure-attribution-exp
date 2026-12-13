"""Offline evaluation of one complete split of cached KEV predictions.

One observation is a trace, not a seed, loop round or candidate. All models
must cover the same trace IDs and full menus. Accuracy intervals resample
original task groups with replacement, after averaging seeds within a trace.
They describe sampling variability conditional on the fitted checkpoints.
"""
from itertools import combinations
from pathlib import Path
import csv
import json
import math

import numpy as np

REPS, SEED = 5000, 20261213


def _require(ok, message):
    if not ok:
        raise ValueError(message)


def _scores(order, logits, qid):
    _require(len(logits) == len(order) and all(map(math.isfinite, logits)),
             f"{qid}: invalid or missing logits")
    return dict(zip(order, logits))


def _rank(a, b):
    """Pair-order agreement, on common IDs only. Ties on one side earn half."""
    if len(b) < 2:
        return None
    # Most equivariant views preserve the entire weak ordering.
    ids = sorted(b, key=b.get)
    if all(a[x] < a[y] if b[x] < b[y] else a[x] == a[y]
           for x, y in zip(ids, ids[1:])):
        return 1.
    points = 0.
    for x, y in combinations(ids, 2):
        if (a[x] == a[y]) != (b[x] == b[y]):
            points += .5
        elif a[x] <= a[y]:
            points += 1.
    return points / math.comb(len(ids), 2)


def _view(kind, view, qid, gold, ref, choice):
    if view is None:
        return dict(choice=None, correct=None, same=None, common_same=None, rank=None)
    order = view["order"]
    keep = set(order)
    _require(len(order) == len(keep) and gold <= keep, f"{qid}: {kind} duplicate or lost gold")
    if kind == "shuffle":
        _require(keep == ref.keys(), f"{qid}: shuffle changed the menu")
    else:
        _require(keep < ref.keys(), f"{qid}: delete must drop at least one non-gold candidate")
    scores = _scores(order, view["logits"], qid)
    top = max(scores, key=scores.get)  # first maximum in the actual presentation order
    restricted = max((x for x in ref if x in keep), key=ref.get)
    return dict(choice=top, correct=int(top in gold), same=int(top == choice),
                common_same=int(top == restricted), rank=_rank(ref, scores))


def _case(row, label, baseline, name, seed):
    qid, order, rounds = row["qid"], row["order"], row["rounds"]
    gold = set(label["gold"])
    strict = set(label.get("strict_gold", gold))
    _require(label.get("qid", qid) == qid and strict and strict <= gold <= set(order),
             f"{qid}: invalid gold IDs")
    _require(len(order) == len(set(order)) and set(order) == set(baseline["order"]),
             f"{qid}: duplicate or unmatched candidates")
    _require(len(rounds) and row["tokens"] == baseline["tokens"] and row["tokens"] > 0,
             f"{qid}: missing rounds or inconsistent trace length")
    tops = []
    for logits in rounds:
        scores = _scores(order, logits, qid)
        tops.append(max(scores, key=scores.get))
    tree = _scores(baseline["order"], baseline["rounds"][-1], qid)
    tree_top = max(tree, key=tree.get)
    hits = [int(top in gold) for top in tops]
    case = dict(model=name, seed=seed, qid=qid, group=label["group"],
                benchmark=label.get("benchmark"), framework=label.get("framework"),
                tokens=row["tokens"], steps=len(order), gold=" ".join(sorted(gold)),
                tree=tree_top, initial=tops[0], final=tops[-1], path=" ".join(tops),
                correct=hits[-1], strict_correct=int(tops[-1] in strict),
                tree_correct=int(tree_top in gold), initial_correct=hits[0],
                margin=max(scores.values()) - max(scores[x] for x in gold))
    for view in ("shuffle", "delete"):
        details = _view(view, row.get(view), qid, gold, scores, tops[-1])
        case.update({view + "_" + k: v for k, v in details.items()})
    return case, hits


def _changes(before, after, nseed, prefix=""):
    """Counts averaged over seeds. Rates pooled over eligible trace-seed pairs."""
    right, total = int(before.sum()), before.size
    wrong = total - right
    cw = int(np.count_nonzero(before & ~after))
    wc = int(np.count_nonzero(~before & after))
    return {prefix + "cw": cw / nseed, prefix + "wc": wc / nseed,
            prefix + "cw_rate": cw / right if right else None,
            prefix + "wc_rate": wc / wrong if wrong else None}


def _summarize(cases, hits, seeds, groups):
    nseed, n, _ = hits.shape
    final = hits[:, :, -1]
    stats = dict(n=n, groups=groups, seeds=seeds, accuracy=float(final.mean()),
                 strict_accuracy=sum(x["strict_correct"] for x in cases) / len(cases),
                 round_accuracy=hits.mean(axis=(0, 1)).tolist())
    stats.update(_changes(hits[:, :, 0], final, nseed))
    tree = np.array([x["tree_correct"] for x in cases], dtype=bool).reshape(final.shape)
    stats.update(_changes(tree, final, nseed, "tree_"))
    for view in ("shuffle", "delete"):
        prefix = view + "_"
        scored = [x for x in cases if x[prefix + "correct"] is not None]
        stats[prefix + "n"] = len(scored) / nseed
        for key, field in (("accuracy", "correct"), ("consistency", "same"),
                           ("common_consistency", "common_same"), ("rank", "rank")):
            values = [x[prefix + field] for x in scored if x[prefix + field] is not None]
            stats[prefix + key] = sum(values) / len(values) if values else None
        start = np.array([x["correct"] for x in scored], dtype=bool)
        end = np.array([x[prefix + "correct"] for x in scored], dtype=bool)
        stats.update(_changes(start, end, nseed, prefix))
        if not scored:
            stats.update({prefix + "wc": None, prefix + "cw": None})
    return stats


def _bootstrap(groups, values):
    """Same draws for every column. Retain each sampled group's trace count."""
    ids, cluster = np.unique(groups, return_inverse=True)
    n = len(ids)
    sampled = np.random.default_rng(SEED).integers(n, size=(REPS, n))
    sampled += np.arange(REPS)[:, None] * n
    weights = np.bincount(sampled.ravel(), minlength=REPS * n).reshape(REPS, n).astype(float)
    totals = np.zeros((n, values.shape[1]))
    np.add.at(totals, cluster, values)
    return (weights @ totals) / (weights @ np.bincount(cluster).astype(float))[:, None]


def _contrast(delta, draws):
    lo, hi = np.quantile(100 * draws, [.025, .975])
    return dict(delta_pp=float(100 * delta), low_pp=float(lo), high_pp=float(hi))


def _strata(qids, labels, tree):
    for field in ("benchmark", "framework", "truncated", "steps", "tokens"):
        buckets = {}
        for i, q in enumerate(qids):
            if field == "steps":
                k = len(tree[q]["order"])
                value = "1-5" if k <= 5 else "6-10" if k <= 10 else "11-20" if k <= 20 else "21+"
            elif field == "tokens":
                t = tree[q]["tokens"]
                value = ("1-2048" if t <= 2048 else "2049-4096" if t <= 4096
                         else "4097-6144" if t <= 6144 else "6145+")
            else:
                value = labels[q].get(field)
            if value is not None:
                buckets.setdefault(value, []).append(i)
        for value, indices in buckets.items():
            yield field, value, indices


def _write_csv(path, rows):
    with path.open("x", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def _paired(names, means, samples):
    # Output both directions for lookup. Calculate intervals in small batches.
    pairs = list(combinations(range(len(names)), 2))
    rows = []
    for start in range(0, len(pairs), 64):
        left, right = np.array(pairs[start:start + 64]).T
        delta = 100 * (means[left] - means[right])
        lo, hi = np.quantile(100 * (samples[:, left] - samples[:, right]), [.025, .975], axis=0)
        for i, j, d, l, h in zip(left, right, delta, lo, hi):
            rows.append(dict(model=names[i], baseline=names[j], delta_pp=d, low_pp=l, high_pp=h))
            rows.append(dict(model=names[j], baseline=names[i], delta_pp=-d, low_pp=-h, high_pp=-l))
    return rows


def evaluate(predictions, labels, outdir):
    """Score one split. predictions[model][seed] holds a complete row list.

    Rows contain qid, order, tokens, rounds (P0 through final logits) and
    optional shuffle/delete dicts with order and logits. Labels are keyed
    by qid with group and gold fields. The fixed 'tree' has exactly one seed.
    Returns the same mapping as summary.json. Existing files are never replaced.
    """
    out = Path(outdir)
    out.mkdir(parents=True, exist_ok=True)
    _require(labels and len(predictions.get("tree", {})) == 1, "need labels and one tree baseline")
    qids = sorted(labels)
    groups = [labels[q]["group"] for q in qids]
    ngroups = len(set(groups))
    tree = {x["qid"]: x for x in next(iter(predictions["tree"].values()))}
    _require(set(tree) == set(qids), "tree and labels have different qids")
    names = list(predictions)
    summary, by_seed, rounds = {}, {}, []
    per_trace, single = [], {}
    with (out / "cases.csv").open("x", encoding="utf-8", newline="") as f:
        writer = None
        for name, runs in predictions.items():
            seeds = sorted(runs)
            _require(seeds, f"{name}: no seeds")
            cases, matrix = [], []
            by_seed[name] = {}
            for seed in seeds:
                index = {x["qid"]: x for x in runs[seed]}
                _require(len(index) == len(runs[seed]) and index.keys() == tree.keys(),
                         f"{name}/{seed}: missing, extra or repeated qids")
                local, outcomes = [], []
                for q in qids:
                    case, hits = _case(index[q], labels[q], tree[q], name, seed)
                    local.append(case)
                    outcomes.append(hits)
                if writer is None:
                    writer = csv.DictWriter(f, fieldnames=local[0].keys())
                    writer.writeheader()
                writer.writerows(local)
                cases.extend(local)
                hits = np.array(outcomes, dtype=bool)
                matrix.append(hits)
                by_seed[name][str(seed)] = _summarize(local, hits[None], [seed], ngroups)
                single[name, seed] = hits[:, -1]
            hits = np.stack(matrix)
            summary[name] = _summarize(cases, hits, seeds, ngroups)
            per_trace.append(hits[:, :, -1].mean(axis=0))
            for j, value in enumerate(summary[name]["round_accuracy"]):
                prev = hits[:, :, max(j - 1, 0)]
                this = hits[:, :, j]
                rounds.append(dict(model=name, round=j, accuracy=value,
                                   **_changes(prev, this, len(seeds)),
                                   **_changes(hits[:, :, 0], this, len(seeds), "initial_")))
    values = np.column_stack(per_trace)
    means = values.mean(axis=0)
    draws = _bootstrap(groups, np.column_stack([values, *single.values()]))
    ref = names.index("tree")
    for i, name in enumerate(names):
        summary[name].update(_contrast(means[i] - means[ref], draws[:, i] - draws[:, ref]))
    for i, ((name, seed), column) in enumerate(single.items(), start=len(names)):
        by_seed[name][str(seed)].update(
            _contrast(column.mean() - means[ref], draws[:, i] - draws[:, ref]))
    strata = []
    for field, value, ix in _strata(qids, labels, tree):
        ids = {groups[i] for i in ix}
        acc = values[ix].mean(axis=0)
        for i, name in enumerate(names):
            strata.append(dict(model=name, field=field, value=value, n=len(ix), groups=len(ids),
                               accuracy=acc[i], delta_pp=100 * (acc[i] - acc[ref])))
    _write_csv(out / "rounds.csv", rounds)
    _write_csv(out / "strata.csv", strata)
    paired = _paired(names, means, draws)
    if paired:
        _write_csv(out / "paired.csv", paired)
    protocol = dict(repeats=REPS, seed=SEED, reference="tree", primary="any annotated step",
                    ci="95% paired percentile, resample original task groups, average seeds per trace",
                    rates="fractions, null for empty denominators, counts averaged over seeds",
                    transitions="P0 to final, tree to final, full final to each perturbed final",
                    rank="mean common-pair agreement per trace, one-sided tie scores 0.5",
                    ties="first in displayed order", margin="winning logit minus best gold logit")
    for stem, data in (("protocol", protocol), ("by_seed", by_seed), ("summary", summary)):
        with (out / f"{stem}.json").open("x", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, allow_nan=False, indent=2)
            f.write("\n")
    return summary
