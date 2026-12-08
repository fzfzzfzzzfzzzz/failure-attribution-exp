"""Measure the variation over all opponent cycles and compare equal menu budgets."""
import argparse
import itertools
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import logsumexp, softmax

from kev4b_signal_design import dump, frozen, read, rowkey
from kev4b_three_design import sha


ROOT = Path(__file__).resolve().parents[1]
PREVIOUS = ROOT / "results/kev4b_probability_20261202"
STUDY = ROOT / "results/kev4b_complement_20261202"
OUT = STUDY / "cycles"
TEMPLATES = [(0,) + p for p in itertools.permutations(range(1, 5)) if p[0] < p[-1]]
ARMS = ("original", "ring_a", "ring_b", "full_graph", "menus10", "menus11", "menus20", "menus21")


def stored_json(path, obj):
    frozen(path, (json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode())


def incidence(edges):
    matrix = np.zeros((len(edges), 5))
    for i, (a, b) in enumerate(edges):
        matrix[i, a], matrix[i, b] = 1, -1
    return matrix


def cycle_edges(template):
    return list(zip(template, template[1:] + template[:1]))


def complete_menu_means(prior):
    views = {}
    for field in ("permutations", "orthogonal", "labels", "positions"):
        for v in prior[field]:
            key = (tuple(v["order"]), tuple(v["display"]))
            views.setdefault(key, v)
    assert len(views) == 22 and len(prior["permutations"]) == 11
    ps = []
    for v in views.values():
        lookup = dict(zip(v["order"], v["logits"], strict=True))
        ps.append(softmax([lookup[c] for c in prior["pool"]]))
    return {f"menus{k}": np.log(np.mean(ps[:k], axis=0)) for k in (10, 11, 20, 21)}


def predictions_for(q, prior):
    ids = q["pool"]
    assert q["original"]["order"] == prior["original"]["order"] == ids == list("ABCDE")
    assert q["pairs_a"] == prior["pairs"]
    order = [v["order"][0] for v in q["pairs_a"][::2]]
    a_template = (0, 1, 2, 3, 4)
    b_template = (0, 2, 4, 1, 3)
    matrix = np.zeros((5, 5))
    used = set()
    for group, template in (("pairs_a", a_template), ("pairs_b", b_template)):
        seen = set()
        for forward, reverse in zip(q[group][::2], q[group][1::2], strict=True):
            x, y = (order.index(c) for c in forward["order"])
            assert forward["order"] == reverse["order"][::-1] and forward["display"] == forward["order"]
            assert reverse["display"] == reverse["order"]
            margin = (forward["logits"][0] - forward["logits"][1] + reverse["logits"][1] - reverse["logits"][0]) / 2
            edge = tuple(sorted((x, y)))
            assert edge not in used
            used.add(edge)
            seen.add(edge)
            matrix[x, y], matrix[y, x] = margin, -margin
        assert seen == {tuple(sorted(edge)) for edge in cycle_edges(template)}
    assert len(used) == 10
    semantic_order = [order.index(c) for c in ids]
    cycle_scores = []
    for template in TEMPLATES:
        edges = cycle_edges(template)
        margins = [matrix[x, y] for x, y in edges]
        scores = np.linalg.lstsq(incidence(edges), margins, rcond=None)[0]
        cycle_scores.append(scores[semantic_order])
    # For a complete graph L = 5 I - 11', so centered least squares has this closed form.
    full_scores = (matrix.sum(axis=1) / 5)[semantic_order]
    zs = {"original": q["original"]["logits"], "ring_a": cycle_scores[TEMPLATES.index(a_template)],
          "ring_b": cycle_scores[TEMPLATES.index(b_template)], "full_graph": full_scores,
          **complete_menu_means(prior)}
    return {**{k: q[k] for k in ("dataset", "qid", "split")},
            "scores": {k: np.asarray(v).tolist() for k, v in zs.items()},
            "cycle_winners": np.argmax(cycle_scores, axis=1).tolist()}


def build_scores(split):
    base = {rowkey(q): q for q in read(PREVIOUS / f"{split}_bundles.jsonl")}
    rows = read(STUDY / f"{split}_bundles.jsonl")
    assert len(rows) == len(base) == len({rowkey(q) for q in rows})
    return [predictions_for(q, base[rowkey(q)]) for q in rows]


def labels(path):
    return {rowkey(q): ord(q["gold"][0]) - ord("A") for q in read(path)}


def fit():
    old = build_scores("old")
    keys = labels(PREVIOUS / "old_labels.jsonl")
    temperatures = {}
    for ds in sorted({q["dataset"] for q in old}):
        qs = [q for q in old if q["dataset"] == ds]
        gold = np.array([keys[rowkey(q)] for q in qs])
        task = {}
        for arm in ARMS:
            z = np.asarray([q["scores"][arm] for q in qs])
            def loss(log_temperature):
                s = z * np.exp(-log_temperature)
                return np.mean(logsumexp(s, axis=1) - s[np.arange(len(qs)), gold])
            res = minimize_scalar(loss, method="bounded", bounds=(-3, 3))
            assert res.success
            task[arm] = float(np.exp(res.x))
        temperatures[ds] = task
    stored_json(OUT / "temperatures.json", temperatures)


def predict():
    rows = build_scores("new")
    dest = OUT / "blind.jsonl"
    frozen(dest, dump(rows))
    stored_json(OUT / "blind_manifest.json", {"questions": len(rows), "predictions_sha256": sha(dest),
                "temperatures_sha256": sha(OUT / "temperatures.json")})


def estimate(values, ix):
    return [float(np.mean(values)), *np.quantile(np.asarray(values)[ix].mean(axis=1), [.025, .975]).tolist()]


def panel(qs, temperatures, keys):
    y = np.array([keys[rowkey(q)] for q in qs])
    winners = np.stack([q["cycle_winners"] for q in qs])
    rng = np.random.default_rng(202612025)
    splits = np.asarray([q["split"] for q in qs])
    ix = np.hstack([rng.choice(np.flatnonzero(splits == s), size=(10000, sum(splits == s))) for s in sorted(set(splits))])
    metrics = {}
    values = {}
    for arm in ARMS:
        z = np.asarray([q["scores"][arm] for q in qs])
        p = softmax(z / temperatures[arm], axis=1)
        hit = (np.argmax(z, axis=1) == y).astype(float)
        nll = -np.log(p[np.arange(len(y)), y])
        brier = ((p - np.eye(5)[y]) ** 2).sum(axis=1)
        values[arm] = {"accuracy": hit, "nll": nll, "brier": brier}
        metrics[arm] = {"correct": int(hit.sum()), "nll": float(nll.mean()), "brier": float(brier.mean())}
    comparisons = {}
    for arm, ref in (("ring_a","menus10"), ("ring_b","menus10"), ("full_graph","menus20"),
                     ("ring_b","ring_a"), ("full_graph","ring_a"), ("full_graph","ring_b"),
                     ("full_graph","original")):
        comparisons[arm + " minus " + ref] = {key: estimate(values[arm][key] - base, ix)
                                               for key, base in values[ref].items()}
    distinct = np.array([len(set(v)) for v in winners])
    n_correct = (winners == y[:, None]).sum(axis=1)
    by_template = (winners == y[:, None]).sum(axis=0)
    return {"n": len(y), "arms": metrics, "comparisons": comparisons,
            "different_winners_per_question": dict(sorted(Counter(map(int, distinct)).items())),
            "unanimous_correct": int(((distinct == 1) & (n_correct == 12)).sum()),
            "unanimous_n": int(sum(distinct == 1)),
            "accuracy_averaged_over_12": estimate(n_correct / 12, ix),
            "correct_per_template": by_template.tolist(),
            "full_minus_average_cycle_accuracy": estimate(values["full_graph"]["accuracy"] - n_correct / 12, ix),
            "all_12_template_order": TEMPLATES}


def evaluate():
    manifest = json.loads((OUT / "blind_manifest.json").read_bytes())
    assert manifest["predictions_sha256"] == sha(OUT / "blind.jsonl")
    assert manifest["temperatures_sha256"] == sha(OUT / "temperatures.json")
    rows = read(OUT / "blind.jsonl")
    keys = labels(PREVIOUS / "labels.jsonl")
    temperatures = json.loads((OUT / "temperatures.json").read_bytes())
    report = defaultdict(dict)
    for ds in temperatures:
        data = [q for q in rows if q["dataset"] == ds]
        for part in ["confirm", "reserve", "external", "main"]:
            qs = [q for q in data if q["split"] == part or (part == "main" and q["split"] != "external")]
            if qs:
                report[ds][part] = panel(qs, temperatures[ds], keys)
    stored_json(OUT / "summary.json", report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("freeze", "fit", "predict", "evaluate"))
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if args.action == "freeze":
        stored_json(OUT / "plan.json", {"script": sha(Path(__file__)),
                    "plan": sha(ROOT / "configs/kev4b_complement_20261202.json"), "arms": ARMS,
                    "n_templates": len(TEMPLATES)})
    else:
        plan = json.loads((OUT / "plan.json").read_bytes())
        assert plan["script"] == sha(Path(__file__)) and len(TEMPLATES) == 12
        {"fit": fit, "predict": predict, "evaluate": evaluate}[args.action]()
