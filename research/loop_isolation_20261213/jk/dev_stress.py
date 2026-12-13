"""Dev-only, label-constructed three-choice diagnostics for independent J/K heads.

Run python -B dev_stress.py --self-test for a synthetic check with no file access.
After sealing predictions, run python -B dev_stress.py for the local dev reports.
"""
import argparse
from collections import Counter, defaultdict
import csv
import hashlib
from itertools import combinations
import json
import os
from pathlib import Path
import re

if __name__ == "__main__":
    for name in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
        os.environ[name] = "1"

import numpy as np


HERE = Path(__file__).resolve().parent
OUT = HERE / "dev_stress"
SEEDS = (41, 42, 43)
HEADS = ("j0", "j1", "j2", "j3", "k0", "k3", "k_local")
PAIRS = (("j3", "j2"), ("j3", "j1"), ("j3", "j0"), ("k3", "j3"),
         ("k3", "k_local"), ("k3", "k0"), ("j2", "j0"), ("j1", "j0"), ("k0", "j0"))
CONDITIONS = ("two_earlier", "mixed", "two_later")
SELECTION = ("uniform", "hard")
BOOT_SEED, REPS = 20261213, 10_000


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def records(path, expected, only_dev=False):
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != expected:
        raise ValueError(f"Checksum mismatch: {path}")
    rows = {}
    for line in raw.splitlines():
        # The predictions archive also contains other splits. Decode only dev.
        if only_dev and not re.search(rb'"split"\s*:\s*"dev"', line):
            continue
        row = json.loads(line)
        assert row["qid"] not in rows and row.get("split", "dev") == "dev"
        rows[row["qid"]] = row
    return rows


def load(audit):
    pro = HERE.parent / "pro"
    protocol = json.loads((HERE.parent / "frozen/protocol.json").read_bytes())
    assert sha(pro / "manifest.json") == protocol["pro_manifest"]
    meta = json.loads((pro / "manifest.json").read_bytes())["partitions"]["dev"]
    manifest = json.loads((HERE / "manifest.json").read_bytes())
    assert tuple(manifest["seeds"]) == SEEDS and set(HEADS) <= set(manifest["heads"])
    preds = records(HERE / "predictions.jsonl", manifest["predictions_sha256"], only_dev=True)
    miner = records(HERE / "dev_miner.jsonl", manifest["dev_miner_sha256"])
    inputs = records(pro / "dev/inputs.jsonl", meta["inputs_sha256"])
    labels = records(pro / "dev/labels.jsonl", meta["labels_sha256"])
    assert preds.keys() == miner.keys() == inputs.keys() == labels.keys()
    assert len(inputs) == meta["n"] == protocol["counts"]["dev"] == 134
    assert len({y["group"] for y in labels.values()}) == meta["groups"]
    audit["sha256"] = dict(manifest=sha(HERE / "manifest.json"), pro_manifest=protocol["pro_manifest"],
                           predictions=manifest["predictions_sha256"], miner=manifest["dev_miner_sha256"],
                           inputs=meta["inputs_sha256"], labels=meta["labels_sha256"])
    data = []
    for q, x in inputs.items():
        y, p, m = labels[q], preds[q], miner[q]
        order = list(x["menu"])
        assert order == sorted(order) == p["order"] == m["order"] and p["split"] == "dev"
        assert set(y["gold"]) <= set(order) and len(set(y["gold"])) == len(y["gold"]) > 0
        z, frozen = np.asarray([p["scores"][h] for h in HEADS]), np.asarray(m["logits"])
        assert z.shape == (len(HEADS), len(SEEDS), len(order)) and frozen.shape == (len(order),)
        assert all(t.dtype.kind in "fiu" and np.isfinite(t).all() for t in (z, frozen))
        data.append((q, y["group"], order, [order.index(g) for g in y["gold"]], z, frozen))
    return data


def choose2(n):
    return n * (n - 1) // 2


def evaluate_gold(g, negatives, z):
    """Negatives are pre-ranked by the fixed miner. z has axes head, seed, step."""
    left = [i for i in negatives if i < g]
    right = [i for i in negatives if i > g]
    a, b = len(left), len(right)
    # A tied challenger wins iff it came before g in the original order.
    beats = (z < z[..., g, None]) | ((z == z[..., g, None]) & (np.arange(z.shape[-1]) > g))
    u, v = (beats[..., side].sum(-1) for side in (left, right))
    totals = (choose2(a), a*b, choose2(b))
    wins = (choose2(u), u*v, choose2(v))
    hard = (left[:2], left[:1]+right[:1], right[:2])
    assert sum(totals) == choose2(len(negatives))
    result = {}
    for condition, n, w, pair in zip(CONDITIONS, totals, wins, hard, strict=True):
        if n:
            assert len(set(pair)) == 2 and np.all((0 <= w) & (w <= n))
            result[condition] = (n, w, sorted(pair), beats[..., pair].all(-1))
    return result


def cells(data):
    """One row per feasible (query, positive, condition), with exact integer counts."""
    cases, panels = [], {}
    for q, group, order, gold, z, miner in data:
        neg = sorted(set(range(len(order))) - set(gold), key=lambda i: (-float(miner[i]), i))
        for g in gold:
            outcomes = evaluate_gold(g, neg, z)
            key = (q, order[g])
            assert key not in panels
            panels[key] = (group, outcomes)
            for cond, (n, w, hard, hit) in outcomes.items():
                row = dict(qid=q, group=group, gold=order[g], condition=cond,
                           paired=int(len(outcomes) == 3), combinations=n,
                           hard_negatives=" ".join(order[i] for i in hard))
                for i, method in enumerate(HEADS):
                    for j, seed in enumerate(SEEDS):
                        row[f"{method}_{seed}_wins"] = int(w[i, j])
                        row[f"{method}_{seed}_hard"] = int(hit[i, j])
                cases.append(row)
    return panels, cases


def aggregate(panels, conds):
    """Average positive-level expectations within each query before resampling."""
    by_q, groups = defaultdict(list), {}
    combos = Counter()
    for (q, _), (group, results) in panels.items():
        if not set(conds) <= results.keys():
            continue
        assert groups.setdefault(q, group) == group
        values = []
        for c in conds:
            total, wins, _, hit = results[c]
            combos[c] += total
            values.append(np.stack((wins/total, hit)))
        by_q[q].append(np.stack(values))
    x = np.asarray([np.mean(rows, axis=0) for rows in by_q.values()])
    golds = sum(map(len, by_q.values()))
    support = []
    for c in conds + (("balanced",) if len(conds) == 3 else ()):
        support.append(dict(scope="paired" if len(conds) == 3 else "eligible", condition=c,
                            n=len(by_q), groups=len(set(groups.values())), golds=golds,
                            combinations=sum(combos.values()) if c == "balanced" else combos[c],
                            hard_lists=golds*(3 if c == "balanced" else 1)))
    if by_q and len(conds) == 3:
        x = np.concatenate([x, x.mean(axis=1, keepdims=True)], axis=1)
    return support, [groups[q] for q in by_q], x


def bootstrap(groups, x, reps):
    """One draw per task group slot, shared across conditions, seeds, heads and mining rules."""
    _, ids = np.unique(groups, return_inverse=True)
    sizes = np.bincount(ids)
    n = len(sizes)
    totals = np.zeros((n, x[0].size))
    np.add.at(totals, ids, x.reshape(len(x), -1))
    draws = np.random.default_rng(BOOT_SEED).integers(n, size=(reps, n))
    weights = np.bincount((draws + n*np.arange(reps)[:, None]).ravel(),
                          minlength=n*reps).reshape(reps, n).astype(float)
    boot = (weights @ totals) / (weights @ sizes)[:, None]
    return boot.reshape(reps, *x.shape[1:])


def report(panels, reps=REPS):
    reports = {name: [] for name in ("support", "summary", "contrasts", "paired_conditions")}
    for conds in [(c,) for c in CONDITIONS] + [CONDITIONS]:
        support, groups, x = aggregate(panels, conds)
        reports["support"].extend(support)
        if not groups:
            continue
        # Seed mean averages successes, not logits or ranked choices.
        x = np.concatenate([x, x.mean(axis=-1, keepdims=True)], axis=-1)
        avg = x.mean(axis=0)
        boots = bootstrap(groups, x, reps)

        def interval(values):
            if support[0]["groups"] == 1:
                return "", ""
            return np.quantile(values, [.025, .975])

        def compare(target, info, a, b):
            lo, hi = interval(100*(boots[(slice(None), *a)] - boots[(slice(None), *b)]))
            reports[target].append(dict(**info, accuracy=avg[a], baseline_accuracy=avg[b],
                                        delta_pp=100*(avg[a]-avg[b]), low_pp=lo, high_pp=hi))

        for i, meta in enumerate(support):
            for r, rule in enumerate(SELECTION):
                for s, seed in ((-1, "mean"), *enumerate(SEEDS)):
                    fields = dict(**meta, selection=rule, seed=seed)
                    for h, method in enumerate(HEADS):
                        a = (i, r, h, s)
                        lo, hi = interval(boots[:, i, r, h, s])
                        reports["summary"].append(dict(**fields, method=method, accuracy=avg[a],
                                                       accuracy_low=lo, accuracy_high=hi))
                        # No across-condition comparisons between different sets of positives.
                        for j in range(i+1, len(conds)):
                            pair = dict(**fields, method=method, baseline_condition=conds[j],
                                        baseline_combinations=support[j]["combinations"])
                            compare("paired_conditions", pair, a, (j, r, h, s))
                    for method, base in PAIRS:
                        compare("contrasts", dict(**fields, method=method, baseline=base),
                                (i, r, HEADS.index(method), s), (i, r, HEADS.index(base), s))
    return reports


def self_test():
    rng = np.random.default_rng(72)
    checked = 0
    for k in range(3, 12):
        z = rng.integers(-2, 3, size=(len(HEADS), len(SEEDS), k))
        miner = rng.integers(-1, 2, size=k)
        for g in range(k):
            gold = {g, (g+1) % k}
            neg = sorted(set(range(k)) - gold, key=lambda j: (-int(miner[j]), j))
            results = evaluate_gold(g, neg, z)
            # Independent reference enumerates sorted triples and breaks ties via argmax.
            expected = defaultdict(list)
            for a, b in combinations(sorted(neg), 2):
                c = CONDITIONS[2 - int(a < g) - int(b < g)]
                menu = sorted([a, b, g])
                hit = z[..., menu].argmax(-1) == menu.index(g)
                expected[c].append(((a, b), hit))
                checked += 1
            assert results.keys() == expected.keys()
            for c, pairs in expected.items():
                n, w, hard, h = results[c]
                assert len(pairs) == n and not set(hard).intersection(gold)
                np.testing.assert_array_equal(w, np.sum([v for _, v in pairs], axis=0))
                pair, correct = min(pairs, key=lambda p: (-int(miner[list(p[0])].sum()), *p[0]))
                assert tuple(hard) == pair
                np.testing.assert_array_equal(h, correct)

    # Unequal gold and group sizes, partially feasible rows, one impossible row.
    def toy(q, group, k, positive, logits):
        z = np.zeros((len(HEADS), len(SEEDS), k))
        for g, value in zip(positive, logits, strict=True):
            z[..., g] = value
        return q, group, [str(i) for i in range(k)], positive, z, np.zeros(k)

    rows = [toy("a", "A", 7, [2, 4], [1, -1]), toy("b", "A", 5, [2], [1]),
            toy("c", "B", 5, [2], [[1, -1, -1]]), toy("d", "C", 4, [0], [0]),
            toy("e", "C", 3, [0, 1], [1, 1])]
    panels, cases = cells(rows)
    assert len(cases) == 13 and len(panels) == 7
    tables = report(panels, reps=200)
    support = tables["support"]
    assert [r["n"] for r in support] == [3, 3, 4, 3, 3, 3, 3]
    assert [r["combinations"] for r in support] == [6, 20, 9, 6, 20, 6, 32]
    assert support[-1]["golds"] == 4 and support[-1]["groups"] == 2
    for row in tables["summary"]:
        if row["condition"] == "balanced" and row["seed"] == "mean":
            np.testing.assert_allclose(row["accuracy"], (.5 + 1 + 1/3)/3)
            np.testing.assert_allclose([row["accuracy_low"], row["accuracy_high"]], [1/3, .75])
    assert len(tables["paired_conditions"]) == 3 * len(HEADS) * len(SELECTION) * (len(SEEDS)+1)
    assert all(row["delta_pp"] == 0 for r in ("contrasts", "paired_conditions") for row in tables[r])
    print(f"PASS: {checked} enumerated triples, ties, multiple positives, hard mining, "
          "matching, seed means, query weights and paired group resampling.")


def main():
    if not __debug__:
        raise RuntimeError("Run without -O to keep verification enabled.")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test", action="store_true")
    if parser.parse_args().self_test:
        self_test()
        return
    audit = dict(split="dev", script_sha256=sha(Path(__file__)), seeds=SEEDS, heads=HEADS,
                 boot_seed=BOOT_SEED, replicates=REPS, numpy=np.__version__,
                 task="Three choices, exactly one official gold step. All other positives excluded. "
                      "Fixed trace and independent full-menu scores. Earlier step wins ties.",
                 conditions="Counts refer to negatives before/after gold. two_earlier puts gold last, "
                            "mixed puts gold second, two_later puts gold first.",
                 uniform="Exact fraction of unordered negative pairs won, conditional on the time stratum.",
                 hard="Highest frozen original independent pointer logits within required sides. "
                      "Same hard lists for all heads and seeds. The miner is not evaluated.",
                 scopes="eligible uses all feasible positives per condition. paired uses identical "
                        "positives with >=2 negatives on each side. balanced averages those three "
                        "paired condition accuracies equally.",
                 weighting="Seed hit indicators averaged within positive, positives equally within query, "
                           "queries equally across dataset. n counts queries. golds counts supported "
                           "query-positive pairs. Neither combinations nor hard_lists are sample sizes.",
                 ci="Percentile 95% bootstrap of complete task groups with replacement. Seeds fixed, "
                    "paired across methods and matched conditions. Blank if one group. Unadjusted.",
                 units="Accuracy as fraction. delta_pp = 100*(accuracy - baseline_accuracy). "
                       "In paired_conditions the baseline is the other condition for the same head.",
                 limitation="Labels are used to construct menus. This is a diagnostic, not pruning performance.")
    data = load(audit)
    panels, cases = cells(data)
    audit["population"] = dict(n=len(data), groups=len({d[1] for d in data}), golds=len(panels),
                               feasible_conditions=Counter(len(v) for _, v in panels.values()))
    reports = report(panels)
    reports["cases"] = cases
    OUT.mkdir(exist_ok=True)
    files = {}
    for name, rows in reports.items():
        path = OUT / f"{name}.csv"
        with path.open("w", encoding="utf-8-sig", newline="") as f:
            if rows:
                writer = csv.DictWriter(f, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
        files[path.name] = sha(path)
    audit["files"] = files
    (OUT / "audit.json").write_text(json.dumps(audit, indent=2)+"\n", encoding="utf-8")
    for row in reports["support"]:
        print(row)


if __name__ == "__main__":
    main()
