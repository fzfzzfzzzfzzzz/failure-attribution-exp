"""Measure how strict bidirectional wins transfer across disjoint opponent sets."""
import argparse
from collections import Counter, defaultdict
from itertools import combinations
import json
from pathlib import Path

import numpy as np
from scipy.special import softmax
from scipy.stats import rankdata

from kev4b_signal_analysis import gold_table
from kev4b_signal_design import dump, frozen, read, rowkey
from kev4b_three_design import sha


ROOT = Path(__file__).resolve().parents[1]
PREVIOUS = ROOT / "results/kev4b_probability_20261202"
CURRENT = ROOT / "results/kev4b_complement_20261202"
DEST = CURRENT / "stability"
PLAN = DEST / "plan.json"
DRAWS = 10000
SEED = 21222026
RANK_GROUPS = {"all": (1, 2, 3, 4, 5), "1": (1,), "2": (2,), "3-5": (3, 4, 5)}


def json_bytes(value):
    return (json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2) + "\n").encode()


def manifest():
    return {
        "script_sha256": sha(Path(__file__)),
        "plan_sha256": sha(PLAN),
        "n_bootstrap": DRAWS,
        "seed": SEED,
    }


def analyze_ring(views, pool):
    """Return strict winner per edge regardless of the order of records in the input."""
    directions = defaultdict(dict)
    for view in views:
        ordered = tuple(view["order"])
        assert len(ordered) == len(set(ordered)) == 2
        assert list(ordered) == view["display"] and set(ordered) <= set(pool)
        edge = tuple(sorted(ordered))
        assert ordered not in directions[edge]
        scores = dict(zip(ordered, view["logits"], strict=True))
        gap = float(scores[edge[0]] - scores[edge[1]])
        assert np.isfinite(gap)
        directions[edge][ordered] = gap
    assert len(views) == 10 and len(directions) == 5
    assert Counter(c for edge in directions for c in edge) == Counter({c: 2 for c in pool})
    wins = Counter()
    outcomes = {}
    for (left, right), by_order in directions.items():
        x, y = by_order[(left, right)], by_order[(right, left)]
        if min(x, y) > 0:
            winner = left
        elif max(x, y) < 0:
            winner = right
        elif x * y < 0:
            winner = "flip"
        else:
            winner = "tie"
        outcomes[(left, right)] = winner
        if winner in pool:
            wins[winner] += 1
    return [wins[c] for c in pool], outcomes


def diagnose(row):
    pool = row["pool"]
    assert pool == list("ABCDE")
    z = dict(zip(row["original"]["order"], row["original"]["logits"], strict=True))
    order = sorted(pool, key=lambda c: (-z[c], c))
    p = softmax([z[c] for c in pool])
    wins_a, edges_a = analyze_ring(row["pairs_a"], pool)
    wins_b, edges_b = analyze_ring(row["pairs_b"], pool)
    assert set(edges_a).isdisjoint(edges_b)
    edges = edges_a | edges_b
    assert set(edges) == set(combinations(pool, 2))
    top_edge = tuple(sorted(order[:2]))
    head_to_head = edges[top_edge]
    return {
        **{k: row[k] for k in ("dataset", "qid", "group", "split", "pool")},
        "rank": [order.index(c) + 1 for c in pool],
        "original_p": p.tolist(),
        "A": wins_a, "B": wins_b,
        "edge_flip_A": sum(v == "flip" for v in edges_a.values()),
        "edge_flip_B": sum(v == "flip" for v in edges_b.values()),
        "edge_tie_A": sum(v == "tie" for v in edges_a.values()),
        "edge_tie_B": sum(v == "tie" for v in edges_b.values()),
        "runner_vs_original_top": {
            "ring": "A" if top_edge in edges_a else "B",
            "outcome": {order[0]: "top_wins", order[1]: "runner_wins"}.get(head_to_head, head_to_head),
        },
    }


def blind():
    bundles = CURRENT / "new_bundles.jsonl"
    existing = PREVIOUS / "binary/blind.jsonl"
    assert sha(existing) == (existing.parent / "blind.sha256").read_text().strip()
    first = {rowkey(q): q for q in read(existing)}
    rows = [diagnose(r) for r in read(bundles)]
    assert len(rows) == 278 and len({r["group"] for r in rows}) == 278
    assert set(first) == {rowkey(q) for q in rows}
    for q in rows:
        a = first[rowkey(q)]
        assert q["A"] == a["robust_wins"]
        assert np.allclose(q["original_p"], a["probs"]["raw"], atol=1e-14, rtol=1e-13)
    frozen(DEST / "blind.jsonl", dump(rows))
    frozen(DEST / "blind_manifest.json", json_bytes({
        **manifest(), "bundles_sha256": sha(bundles), "old_ring_sha256": sha(existing),
        "features_sha256": sha(DEST / "blind.jsonl"), "questions": len(rows),
    }))


def bootstrap_weights(rows):
    rng = np.random.default_rng(SEED)
    panels = np.array([r["split"] for r in rows])
    weights = np.zeros((DRAWS, len(rows)), dtype=np.float64)
    for split in sorted(set(panels)):
        ix = np.flatnonzero(panels == split)
        weights[:, ix] = rng.multinomial(len(ix), np.ones(len(ix)) / len(ix), size=DRAWS)
    return weights


def cell(mask, hit, p):
    n = int(mask.sum())
    correct = int(hit[mask].sum())
    return {
        "correct": correct, "candidates": n, "questions": int(mask.any(axis=1).sum()),
        "rate": correct / n if n else None,
        "mean_original_p": float(p[mask].mean()) if n else None,
    }


def cell_table(group, hit, p, a, b):
    perfect_a, perfect_b = a == 2, b == 2
    perfect_masks = {
        "A_perfect": perfect_a, "B_perfect": perfect_b, "both": perfect_a & perfect_b,
        "only_A": perfect_a & ~perfect_b, "only_B": ~perfect_a & perfect_b,
        "exactly_one": perfect_a ^ perfect_b, "either": perfect_a | perfect_b,
        "neither": ~(perfect_a | perfect_b),
    }
    out = {"perfect": {k: cell(group & m, hit, p) for k, m in perfect_masks.items()}}
    for ring, wins, limit in (("A", a, 2), ("B", b, 2), ("full", a + b, 4)):
        out[ring] = {str(k): cell(group & (wins == k), hit, p) for k in range(limit + 1)}
    out["joint"] = {
        str(i): {str(j): cell(group & (a == i) & (b == j), hit, p) for j in range(3)}
        for i in range(3)
    }
    matches = int((group & (a == b)).sum())
    n = int(group.sum())
    out["agreement"] = {"same_win_count": matches, "candidates": n, "rate": matches / n}
    return out


def rate_draws(mask, hit, weights):
    num = (mask & hit).sum(axis=1)
    den = mask.sum(axis=1)
    numerator, denominator = (weights @ np.column_stack([num, den])).T
    with np.errstate(invalid="ignore", divide="ignore"):
        draws = numerator / denominator
    return (float(num.sum() / den.sum()) if den.sum() else None), draws


def describe_contrast(value, draws):
    valid = draws[np.isfinite(draws)]
    return {
        "rate_difference": value,
        "ci95": np.quantile(valid, [.025, .975]).tolist() if len(valid) else None,
        "valid_bootstraps": len(valid), "all_bootstraps": DRAWS,
    }


def differences(group, a, b, hit, weights, runner_robust=None):
    results = {}
    gradients = {}
    comparisons = [
        ("A_2_minus_0", a == 2, a == 0), ("B_2_minus_0", b == 2, b == 0),
        ("full_4_minus_0", a + b == 4, a + b == 0),
    ]
    if runner_robust is not None:
        comparisons += [
            ("both_perfect_minus_exactly_one", (a == 2) & (b == 2), (a == 2) ^ (b == 2)),
            ("runner_beats_original_top_minus_other", runner_robust, ~runner_robust),
        ]
    for name, pos, neg in comparisons:
        pos_rate, pos_draws = rate_draws(group & pos, hit, weights)
        neg_rate, neg_draws = rate_draws(group & neg, hit, weights)
        value = pos_rate - neg_rate if pos_rate is not None and neg_rate is not None else None
        delta = pos_draws - neg_draws
        results[name] = describe_contrast(value, delta)
        gradients[name] = value, delta
    av, ad = gradients["A_2_minus_0"]
    bv, bd = gradients["B_2_minus_0"]
    results["B_gradient_minus_A_gradient"] = describe_contrast(
        bv - av if av is not None and bv is not None else None, bd - ad
    )
    return results


def within_question_agreement(a, b, weights):
    arank, brank = rankdata(a, axis=1), rankdata(b, axis=1)
    az = arank - arank.mean(axis=1)[:, None]
    bz = brank - brank.mean(axis=1)[:, None]
    denom = np.linalg.norm(az, axis=1) * np.linalg.norm(bz, axis=1)
    valid = denom > 0
    rho = np.divide((az * bz).sum(axis=1), denom, out=np.zeros(len(a)), where=valid)
    numer, den = (weights @ np.column_stack([rho, valid])).T
    valid_draws = den > 0
    left, right = np.triu_indices(a.shape[1], k=1)
    da = a[:, left] - a[:, right]
    db = b[:, left] - b[:, right]
    orderable = (da != 0) & (db != 0)
    return {
        "n_questions": len(a), "correlatable_questions": int(valid.sum()),
        "uncorrelatable_questions": int((~valid).sum()),
        "mean_question_spearman": float(rho[valid].mean()) if valid.any() else None,
        "mean_spearman_ci95": np.quantile(numer[valid_draws] / den[valid_draws], [.025, .975]).tolist() if valid_draws.any() else None,
        "candidate_pairs": int(da.size), "strictly_orderable_in_both": int(orderable.sum()),
        "strict_order_reversals": int(((da * db) < 0).sum()),
        "tied_in_either": int((~orderable).sum()),
    }


def summarize(rows, labels):
    n = len(rows)
    a, b, p, ranks = (np.array([r[k] for r in rows]) for k in ("A", "B", "original_p", "rank"))
    hit = np.array([[labels[rowkey(q)] == c for c in q["pool"]] for q in rows], dtype=bool)
    assert np.all(hit.sum(axis=1) == 1)
    weights = bootstrap_weights(rows)
    runner_outcomes = np.array([r["runner_vs_original_top"]["outcome"] for r in rows])
    rgroup = ranks == 2
    runner_robust = (runner_outcomes == "runner_wins")[:, None]
    tables = {k: cell_table(np.isin(ranks, allowed), hit, p, a, b) for k, allowed in RANK_GROUPS.items()}
    head_masks = {k: runner_outcomes == k for k in ("runner_wins", "top_wins", "flip", "tie")}
    head_masks["other"] = ~head_masks["runner_wins"]
    return {
        "n": n, "candidate_tables": tables,
        "contrasts": {
            "all": differences(np.ones_like(hit), a, b, hit, weights),
            "2": differences(rgroup, a, b, hit, weights, runner_robust),
        },
        "runner_versus_original_top": {k: cell(rgroup & m[:, None], hit, p) for k, m in head_masks.items()},
        "within_question": within_question_agreement(a, b, weights),
        "order_changes": {
            ring: {
                "pairs": 5 * n,
                "strict_reversals": sum(r[f"edge_flip_{ring}"] for r in rows),
                "tied_in_at_least_one_order": sum(r[f"edge_tie_{ring}"] for r in rows),
            } for ring in ("A", "B")
        },
    }


def evaluate():
    check = json.loads((DEST / "blind_manifest.json").read_bytes())
    assert all(check[k] == v for k, v in manifest().items())
    predictions = DEST / "blind.jsonl"
    assert check["features_sha256"] == sha(predictions)
    rows = read(predictions)
    labels_file = PREVIOUS / "labels.jsonl"
    labels = gold_table(labels_file)
    assert {rowkey(r) for r in rows} == set(labels)
    panels = {}
    old_results = json.loads((PREVIOUS / "binary/rank_wins.json").read_bytes())["results"]
    for ds in sorted({r["dataset"] for r in rows}):
        panels[ds] = {}
        for split in ("main", "external", "confirm", "reserve"):
            allowed = ("confirm", "reserve") if split == "main" else (split,)
            selected = [r for r in rows if r["dataset"] == ds and r["split"] in allowed]
            if not selected:
                continue
            summary = summarize(selected, labels)
            for group, table in summary["candidate_tables"].items():
                for k, entries in table["A"].items():
                    ref = old_results[ds][split][group][k]
                    assert all(ref[metric] == entries[metric] for metric in ("correct", "candidates"))
            panels[ds][split] = summary
    frozen(DEST / "summary.json", json_bytes({
        "frozen_diagnostics": check["features_sha256"], "labels_sha256": sha(labels_file),
        "definition_sha256": check["plan_sha256"], "panels": panels,
    }))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["freeze", "blind", "evaluate"])
    action = parser.parse_args().stage
    if action == "freeze":
        frozen(DEST / "code_manifest.json", json_bytes(manifest()))
    else:
        assert json.loads((DEST / "code_manifest.json").read_bytes()) == manifest()
        if action == "blind":
            blind()
        else:
            evaluate()
