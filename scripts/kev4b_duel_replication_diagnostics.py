"""Lock secondary strict-win decisions, audit dense menus, then score closed banks."""
import argparse
from collections import Counter, defaultdict
from itertools import combinations, permutations
import json
from pathlib import Path

import numpy as np

from kev4b_complement_cycles import TEMPLATES, cycle_edges, predictions_for
from kev4b_complement_stability import diagnose
from kev4b_complement_switch import make_rows as archived_switch
from kev4b_probability_design import SEED as RING_SEED
from kev4b_signal_design import dump, frozen, read, rowkey, signature
from kev4b_three_design import sha


ROOT = Path(__file__).resolve().parents[1] / "results"
OLD = ROOT / "kev4b_complement_20261202"
BASE = ROOT / "kev4b_probability_20261202"
STUDY = ROOT / "kev4b_duel_replication_20261202"
OUT = STUDY / "diagnostics"
KEYS = ROOT / "kev4b_invariance_replication_20261202"
SIZES = {"natural": 1280, "matched": 480}
LETTERS = list("ABCDE")
A = TEMPLATES.index((0, 1, 2, 3, 4))
B = TEMPLATES.index((0, 2, 4, 1, 3))
TOL = 1e-12
DRAWS = 10000
SEED = 52122026


def save(path, obj):
    frozen(path, (json.dumps(obj, ensure_ascii=False, allow_nan=False, indent=2) + "\n").encode())


def lock():
    save(OUT / "implementation_manifest.json", {
        "protocol": sha(OUT / "protocol.json"), "implementation": sha(Path(__file__)),
        "inputs": {s: sha(STUDY / s / "inputs.jsonl") for s in SIZES},
        "templates": TEMPLATES, "ring_a": A, "ring_b": B, "bootstrap": DRAWS,
    })


def content_top(values):
    return int(np.flatnonzero(np.max(values) - values <= TOL)[0])


def by_wins(counts, raw):
    return max(range(5), key=lambda i: (counts[i], raw[i], -i))


def project_cycle(cycle, mean_margin):
    # A consistent cycle has zero sum. Subtract the average closure residual
    # to project the edge vector, then integrate differences around the cycle.
    edges = cycle_edges(cycle)
    diffs = np.asarray([mean_margin[i, j] for i, j in edges])
    corrected = diffs - diffs.mean()
    z = np.zeros(5)
    for (i, j), v in zip(edges[:-1], corrected[:-1], strict=True):
        z[j] = z[i] - v
    assert np.isclose(z[edges[-1][0]] - z[edges[-1][1]], corrected[-1], atol=1e-12)
    return z - z.mean()


def predict(q):
    assert q["pool"] == q["original"]["order"] == LETTERS
    ring = sorted(range(5), key=lambda i: signature(RING_SEED, *rowkey(q), LETTERS[i]))
    raw = np.asarray(q["original"]["logits"])
    assert raw.shape == (5,) and np.isfinite(raw).all()
    lookup = {}
    all_orders = set(permutations(range(5), 2))
    physical = []
    for name, idx in (("pairs_a", A), ("pairs_b", B)):
        cycle = tuple(ring[i] for i in TEMPLATES[idx])
        expected = set(cycle_edges(cycle)) | {(j, i) for i, j in cycle_edges(cycle)}
        observed = set()
        for v in q[name]:
            assert v["display"] == v["order"] and len(v["logits"]) == 2
            i, j = [LETTERS.index(c) for c in v["order"]]
            assert (i, j) not in lookup and (i, j) in expected
            a, b = v["logits"]
            assert np.isfinite([a, b]).all()
            if "forwards" in v:
                assert v["forwards"] == 2
            physical.append(v.get("input_ids_sha256"))
            observed.add((i, j))
            lookup[i, j] = a - b
        assert observed == expected and len(q[name]) == 10
    assert set(lookup) == all_orders
    if all(physical):
        assert len(set(physical)) == 20
    mean_margin = np.zeros((5, 5))
    strict = np.zeros((5, 5), dtype=bool)
    ties = 0
    flips = 0
    for i, j in combinations(range(5), 2):
        a, b = lookup[i, j], -lookup[j, i]
        mean_margin[i, j] = (a + b) / 2
        mean_margin[j, i] = -mean_margin[i, j]
        strict[i, j] = a > 0 and b > 0
        strict[j, i] = a < 0 and b < 0
        ties += int(a == 0 or b == 0)
        flips += int(a * b < 0)
    assert int(strict.sum()) + ties + flips == 10
    # In each local cycle, candidates encounter the two adjacent opponents.
    all_counts, all_scores = [], []
    for template in TEMPLATES:
        cycle = tuple(ring[i] for i in template)
        counts = np.zeros(5, dtype=int)
        for i, j in cycle_edges(cycle):
            counts[i] += strict[i, j]
            counts[j] += strict[j, i]
        all_counts.append(counts)
        all_scores.append(project_cycle(cycle, mean_margin))
    counts = strict.sum(axis=1)
    dense = mean_margin.mean(axis=1)
    assert np.array_equal(all_counts[A] + all_counts[B], counts)
    assert np.allclose(np.mean(all_scores, axis=0), dense, rtol=1e-12, atol=1e-12)
    assert np.array_equal(np.sum(all_counts, axis=0), 6 * counts)
    perfect = np.flatnonzero(counts == 4)
    assert len(perfect) <= 1
    winner = int(perfect[0]) if len(perfect) else None
    original = int(np.argmax(raw))
    row = {k: q[k] for k in ("dataset", "qid", "split", "group")}
    row.update(source_split=q.get("source_split"), original=original,
               four_winner=winner, four_override=winner if winner is not None else original,
               counts_a=all_counts[A].tolist(), counts_b=all_counts[B].tolist(),
               counts=counts.tolist(), cycle_counts=[v.tolist() for v in all_counts],
               cycle_wins=[by_wins(v, raw) for v in all_counts], dense_wins=by_wins(counts, raw),
               cycle_utils=[content_top(v) for v in all_scores], dense_utils=content_top(dense),
               order_flip_edges=flips, tied_edges=ties, menus=len(lookup), native_hashes=sum(bool(h) for h in physical))
    return row, np.asarray(all_scores), dense


def history():
    lock()
    archived = {rowkey(r): r for r in archived_switch()}
    stored = {rowkey(r): r for r in read(OLD / "cycles/blind.jsonl")}
    assert archived.keys() == stored.keys() and len(stored) == 278
    audit = {"stages": {}, "max_absolute_utility_difference": 0., "cycle_solver_tied_winner_choices": 0}
    for stage in ("old", "new"):
        baseline = {rowkey(r): r for r in read(BASE / f"{stage}_bundles.jsonl")}
        bundles = read(OLD / f"{stage}_bundles.jsonl")
        assert {rowkey(r) for r in bundles} == baseline.keys()
        for q in bundles:
            independent, utilities, dense = predict(q)
            reference = predictions_for(q, baseline[rowkey(q)])
            check = diagnose(q)
            assert independent["counts_a"] == check["A"] and independent["counts_b"] == check["B"]
            assert independent["order_flip_edges"] == check["edge_flip_A"] + check["edge_flip_B"]
            assert independent["tied_edges"] == check["edge_tie_A"] + check["edge_tie_B"]
            assert independent["original"] == check["rank"].index(1)
            for arr, key in ((utilities[A], "ring_a"), (utilities[B], "ring_b"), (dense, "full_graph")):
                delta = float(np.max(np.abs(arr - reference["scores"][key])))
                assert delta < TOL
                audit["max_absolute_utility_difference"] = max(audit["max_absolute_utility_difference"], delta)
            for idx, (a, b) in enumerate(zip(independent["cycle_utils"], reference["cycle_winners"], strict=True)):
                if a != b:
                    assert abs(utilities[idx][a] - utilities[idx][b]) <= TOL
                    audit["cycle_solver_tied_winner_choices"] += 1
            if stage == "new":
                old = archived[rowkey(q)]["comparisons"]["four_vs_original"]
                assert old == [LETTERS[independent["four_override"]], LETTERS[independent["original"]]]
                assert stored[rowkey(q)]["cycle_winners"] == reference["cycle_winners"]
        audit["stages"][stage] = {"questions": len(bundles), "ordered_menus": 20 * len(bundles),
                                  "source_sha256": sha(OLD / f"{stage}_bundles.jsonl")}
    assert sum(r["questions"] for r in audit["stages"].values()) == 702
    save(OUT / "historical_audit.json", audit)
    print(json.dumps(audit))


def blind(stage):
    lock()
    assert (OUT / "historical_audit.json").exists()
    path = STUDY / f"{stage}_bundles.jsonl"
    qs = read(path)
    inputs = read(STUDY / stage / "inputs.jsonl")
    assert list(map(rowkey, qs)) == list(map(rowkey, inputs)) and len(set(map(rowkey, qs))) == SIZES[stage]
    pred = []
    for q, src in zip(qs, inputs, strict=True):
        assert all(src[k] == q[k] for k in ("dataset", "qid", "split", "group", "source_split"))
        row = predict(q)[0]
        assert row["native_hashes"] == 20
        pred.append(row)
    result = OUT / f"{stage}_blind.jsonl"
    frozen(result, dump(pred))
    blocks = Counter((q["split"], q["source_split"], q["group"]) for q in pred)
    assert set(blocks.values()) == {5 if stage == "matched" else 1}
    save(OUT / f"{stage}_blind_manifest.json", {
        "questions": len(pred), "blocks": len(blocks), "predictions_sha256": sha(result),
        "native_bundle_sha256": sha(path), "ordered_menus": 20 * len(pred),
        "implementation_manifest_sha256": sha(OUT / "implementation_manifest.json")})
    print(stage, len(pred), "predictions frozen", sha(result))


def weights(qs, matched):
    # One draw per question/block. Twelve correlated cycles share every draw.
    strata = defaultdict(lambda: defaultdict(list))
    for i, q in enumerate(qs):
        strata[q["split"], q["source_split"] if matched else ""][q["group"]].append(i)
    rng = np.random.default_rng(SEED)
    out = np.zeros((DRAWS, len(qs)), dtype=np.float32)
    for _, group_map in sorted(strata.items()):
        groups = list(group_map.values())
        assert set(map(len, groups)) == {5 if matched else 1}
        k = len(groups)
        multipliers = rng.multinomial(k, np.ones(k)/k, size=DRAWS)
        ix = np.asarray(groups)
        out[:, ix.ravel()] = np.repeat(multipliers, ix.shape[1], axis=1)
    assert np.all(out.sum(axis=1) == len(qs))
    return out / len(qs)


def evaluate(qs, gold, matched):
    n = len(qs)
    matrix, names = [], []
    def metric(name, values):
        assert name not in names and np.asarray(values).shape == (n,)
        names.append(name)
        matrix.append(values)

    y = np.asarray([gold[rowkey(q)] for q in qs])
    original = np.asarray([q["original"] for q in qs])
    override = np.asarray([q["four_override"] for q in qs])
    has_four = np.asarray([q["four_winner"] is not None for q in qs])
    def changes(pred, other):
        return {"changed": int(sum(pred != other)), "rescues": int(sum((pred == y) & (other != y))),
                "harms": int(sum((pred != y) & (other == y))),
                "both_wrong_after_change": int(sum((pred != other) & (pred != y) & (other != y)))}
    raw_hit, gate_hit = (original == y).astype(int), (override == y).astype(int)
    metric("original", raw_hit)
    metric("four_override", gate_hit)
    metric("four_override_minus_original", gate_hit - raw_hit)
    metric("four_rescue_per_question", (gate_hit - raw_hit) == 1)
    metric("four_harm_per_question", (gate_hit - raw_hit) == -1)
    result = {"questions": n, "independent_blocks": len({q["group"] for q in qs}),
              "original_correct": int(raw_hit.sum()), "four_override_correct": int(gate_hit.sum()),
              "strict_four_winners": int(has_four.sum()), "four_winner_correct": int((gate_hit * has_four).sum()),
              "four_override_vs_original": changes(override, original), "rules": {}}
    for method in ("wins", "utils"):
        p = np.asarray([q[f"cycle_{method}"] for q in qs])
        dense = np.asarray([q[f"dense_{method}"] for q in qs])
        hit = (p == y[:, None]).astype(int)
        dh = (dense == y).astype(int)
        pair_agree = np.mean([p[:, a] == p[:, b] for a,b in combinations(range(12), 2)], axis=0)
        unique = np.asarray([len(set(row)) for row in p])
        prefix = method + "_"
        metric(prefix+"dense", dh)
        metric(prefix+"dense_minus_original", dh - raw_hit)
        metric(prefix+"random_ring", hit.mean(axis=1))
        metric(prefix+"random_ring_minus_original", hit.mean(axis=1) - raw_hit)
        metric(prefix+"dense_minus_random_ring", dh - hit.mean(axis=1))
        metric(prefix+"pairwise_ring_agreement", pair_agree)
        metric(prefix+"original_AB_agreement", p[:, A] == p[:, B])
        for k in range(12):
            metric(prefix+f"ring_{k}", hit[:, k])
            metric(prefix+f"dense_minus_ring_{k}", dh - hit[:, k])
        result["rules"][method] = {
            "ring_a_template": A, "ring_b_template": B, "ring_correct": hit.sum(axis=0).tolist(),
            "ring_descriptive_accuracy_range": [float(hit.mean(axis=0).min()), float(hit.mean(axis=0).max())],
            "dense_correct": int(dh.sum()), "dense_vs_original": changes(dense, original),
            "dense_vs_a": changes(dense, p[:, A]), "dense_vs_b": changes(dense, p[:, B]),
            "a_vs_b_changed": int(sum(p[:, A] != p[:, B])),
            "distinct_ring_answers_per_question": dict(sorted(Counter(int(v) for v in unique).items())),
            "unanimous_ring_questions": int(sum(unique == 1)), "unanimous_ring_correct": int(sum((unique == 1) & hit[:, 0].astype(bool))),
        }
    w = weights(qs, matched)
    values = np.asarray(matrix, dtype=np.float64).T
    draws = w.astype(np.float64) @ values
    estimates = values.mean(axis=0)
    bounds = np.quantile(draws, [.0125, .025, .975, .9875], axis=0)
    result["estimates"] = {name: {"mean": float(v), "ci95": [lo, hi], "ci97_5": [l2, h2]}
                           for name, v, (l2,lo,hi,h2) in zip(names, estimates, bounds.T.tolist(), strict=True)}
    return result


def score():
    lock()
    panels = {}
    for part in SIZES:
        blind_path = OUT / f"{part}_blind.jsonl"
        m = json.loads((OUT / f"{part}_blind_manifest.json").read_bytes())
        assert m["predictions_sha256"] == sha(blind_path)
        assert m["implementation_manifest_sha256"] == sha(OUT / "implementation_manifest.json")
        assert m["native_bundle_sha256"] == sha(STUDY / f"{part}_bundles.jsonl")
        panels[part] = read(blind_path)
    save(OUT / "both_blind_manifest.json", {s:sha(OUT / f"{s}_blind_manifest.json") for s in SIZES})
    for s, qs in panels.items():
        path = KEYS / f"{s}_labels.jsonl"
        keys = {rowkey(q): LETTERS.index(q["gold"][0]) for q in read(path)}
        assert keys.keys() == set(map(rowkey, qs)) and len(qs) == SIZES[s]
        res = {w: evaluate(qs if w == "all" else [q for q in qs if q["split"] == w],
                          keys, s == "matched") for w in ("all", "confirm", "reserve")}
        save(OUT / f"{s}_results.json", {"keys_sha256": sha(path), "wave": res})
        print(s, res["all"]["four_override_vs_original"], res["all"]["estimates"]["four_override_minus_original"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("lock", "history", "blind", "score"))
    p.add_argument("part", nargs="?", choices=SIZES)
    args = p.parse_args()
    if args.action == "blind":
        blind(args.part)
    else:
        {"lock": lock, "history": history, "score": score}[args.action]()
