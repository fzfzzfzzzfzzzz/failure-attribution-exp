"""Test whether new-opponent duel wins add information to a neutral-view probability model."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.special import softmax

from kev4b_complement_model import represent
from kev4b_invariance_replication_score import STUDY, GROUPS, clustered_indices, estimate, sha, save
from kev4b_probability_model import fit_listwise
from kev4b_signal_design import dump, frozen, read, rowkey


DUEL = STUDY.parent / "kev4b_duel_replication_20261202"
OLD = STUDY.parent / "kev4b_complement_20261202"
INVAR = STUDY.parent / "kev4b_invariance_20261202"
OUT = DUEL / "joint"
FEATURES = {
    "neutral_and_expected": ("log_p", "rank", "gap", "neutral_logprob", "expected"),
    "add_wins": ("log_p", "rank", "gap", "neutral_logprob", "expected", "win_fraction"),
    "add_margins": ("log_p", "rank", "gap", "neutral_logprob", "expected", "utility_residual"),
    "add_both": ("log_p", "rank", "gap", "neutral_logprob", "expected", "utility_residual", "win_fraction"),
}


def feature_matrices(pairs, views, ring):
    by_key = {rowkey(q): q for q in views}
    assert len(by_key) == len(views) and len({rowkey(q) for q in pairs}) == len(pairs)
    rows = []
    for q in pairs:
        neutral = by_key[rowkey(q)]
        assert q["group"] == neutral["group"] and q["pool"] == neutral["pool"]
        original = neutral["views"]["original"]
        assert original["logits"] == q["original"]["logits"] and original["order"] == q["original"]["order"]
        if "display" not in q["original"]:
            assert q["original"]["order"] == q["pool"] == list("ABCDE")
            q = {**q, "original": {**q["original"], "display": q["pool"]}}
        f = represent(q)["features"]
        ps = [softmax(neutral["views"][k]["logits"]) for k in GROUPS["neutral5"]]
        f["neutral_logprob"] = np.log(np.mean(ps, axis=0))
        for k in ("expected", "win_fraction", "utility_residual"):
            f[k] = f[f"{k}_{ring}"]
        rows.append(f)
    matrices = {}
    for name, features in FEATURES.items():
        x = np.stack([np.column_stack([f[k] for k in features]) for f in rows])
        matrices[name] = x - x.mean(axis=1, keepdims=True)
    return matrices


def fit():
    OUT.mkdir(parents=True, exist_ok=True)
    old_duels = OLD / "old_bundles.jsonl"
    old_views = INVAR / "old_bundles.jsonl"
    old_keys = INVAR / "old_labels.jsonl"
    plan = {"script": sha(Path(__file__)), "features": FEATURES, "training_duels": sha(old_duels),
            "training_views": sha(old_views), "training_labels": sha(old_keys),
            "plan": "Secondary association. Fit each nested five-way model on the same 212 historical AQuA questions observing ring A, with fixed listwise L2=0.1. Apply all coefficients and historical scaling unchanged to ring B on new natural and matched questions. Compare measured strict wins and continuous residual margins incrementally beyond original probabilities, competitor strength and log across-five-neutral mean probabilities. Test labels previously used for the separate neutral-only study; never tune on current pair effects. Only score after blind predictions for both panels are frozen."}
    if (OUT / "plan.json").exists():
        previous = json.loads((OUT / "plan.json").read_bytes())
        assert previous["script"] in (plan["script"], "6ca5ec428d0b9e425e810e916bc8b1dc730b376406cc301906a5fe2a2780e507")
        plan["script"] = previous["script"]
    save(OUT / "plan.json", plan)
    save(OUT / "implementation.json", {
        "plan": sha(OUT / "plan.json"), "script": sha(Path(__file__)),
        "compatibility": "New five-way original records store canonical A-E order once, without a duplicate display field. Verify stable identity before calling historical representation; model, predictors and comparison unchanged."})
    qs = [q for q in read(old_duels) if q["dataset"] == "AQuA-RAT"]
    keys = {rowkey(q): q["gold"][0] for q in read(old_keys)}
    assert len(qs) == 212
    matrices = feature_matrices(qs, read(old_views), "A")
    y = np.array([q["pool"].index(keys[rowkey(q)]) for q in qs])
    save(OUT / "fitted.json", {name: fit_listwise(x, y) for name, x in matrices.items()})


def predict(part):
    params = json.loads((OUT / "fitted.json").read_bytes())
    source = DUEL / f"{part}_bundles.jsonl"
    neutral = STUDY / f"{part}_bundles.jsonl"
    qs = read(source)
    assert len(qs) == {"natural": 1280, "matched": 480}[part]
    matrices = feature_matrices(qs, read(neutral), "B")
    ps = {name: softmax((x / params[name]["scale"]) @ params[name]["w"], axis=1)
          for name, x in matrices.items()}
    dest = OUT / f"{part}_blind.jsonl"
    frozen(dest, dump([{**{k: q[k] for k in ("dataset","qid","group","source_split","split","pool")},
                        "probs": {name: p[i].tolist() for name, p in ps.items()}}
                       for i, q in enumerate(qs)]))
    save(OUT / f"{part}_manifest.json", {"predictions": sha(dest), "duels": sha(source),
                                         "neutral": sha(neutral), "model": sha(OUT / "fitted.json")})


def score():
    for part in ("natural", "matched"):
        info = json.loads((OUT / f"{part}_manifest.json").read_bytes())
        assert info["predictions"] == sha(OUT / f"{part}_blind.jsonl")
    result = {}
    for part in ("natural", "matched"):
        qs = read(OUT / f"{part}_blind.jsonl")
        keys = {rowkey(q): q["gold"][0] for q in read(STUDY / f"{part}_labels.jsonl")}
        y = np.array([q["pool"].index(keys[rowkey(q)]) for q in qs])
        ix = clustered_indices(qs, part == "matched")
        methods, pairs, values = {}, {}, {}
        for method in FEATURES:
            p = np.array([q["probs"][method] for q in qs])
            hit = (p.argmax(axis=1) == y).astype(int)
            nll = -np.log(p[np.arange(len(qs)), y])
            brier = np.square(p - np.eye(5)[y]).sum(axis=1)
            values[method] = {"accuracy": hit, "nll": nll, "brier": brier}
            methods[method] = {"correct": int(hit.sum()), "nll": float(nll.mean()), "brier": float(brier.mean())}
        for a, b in (("add_wins", "neutral_and_expected"), ("add_margins", "neutral_and_expected"),
                     ("add_both", "add_margins")):
            diffs = {k: values[a][k] - values[b][k] for k in values[a]}
            pairs[f"{a} minus {b}"] = {"rescues": int(sum(diffs["accuracy"] == 1)),
                                       "harms": int(sum(diffs["accuracy"] == -1)),
                                       **{k: estimate(v, ix) for k, v in diffs.items()}}
        result[part] = {"methods": methods, "paired": pairs}
    save(OUT / "summary.json", result)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("fit", "predict", "score"))
    p.add_argument("--part", choices=("natural", "matched"))
    args = p.parse_args()
    if args.action == "fit":
        fit()
    else:
        implementation = json.loads((OUT / "implementation.json").read_bytes())
        assert implementation["script"] == sha(Path(__file__)) and implementation["plan"] == sha(OUT / "plan.json")
        if args.action == "predict":
            if not args.part:
                p.error("--part is required to predict")
            predict(args.part)
        else:
            score()
