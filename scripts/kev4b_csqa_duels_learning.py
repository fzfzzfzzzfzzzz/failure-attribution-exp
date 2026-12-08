"""Replicate the fixed CommonsenseQA full-duel model and independently audit the direct decisions."""
import argparse
from itertools import combinations
import json
from pathlib import Path
import numpy as np
from scipy.special import expit, log_softmax, softmax
from scipy.stats import rankdata

import kev4b_complement_model as historic
from kev4b_signal_design import dump, frozen, read, rowkey
from kev4b_signal_challenge import json_bytes
from kev4b_three_design import sha

ROOT = Path(__file__).resolve().parents[1]
OLD = ROOT / "results/kev4b_complement_20261202"
STUDY = ROOT / "results/kev4b_csqa_duels_20261202"
DEST = STUDY / "scoring_learning"
MODEL = OLD / "model/fitted.json"
PARTS = ("dev", "train")
IDS = list("ABCDE")
PLAN = DEST / "plan.json"
CONFIG = json.loads(PLAN.read_bytes())
ARMS = CONFIG["arms"]
CONTRASTS = CONFIG["contrasts"]
TOL = 1e-12


def check_versions():
    assert sha(MODEL) == CONFIG["old_model"]
    assert sha(OLD / "old_bundles.jsonl") == CONFIG["old_bundles"]
    assert sha(Path(historic.__file__)) == CONFIG["historical_code"]
    assert sha(ROOT / "scripts/kev4b_probability_model.py") == CONFIG["historical_feature_extraction"]
    frozen(DEST / "implementation.json", json_bytes(dict(
        plan=sha(PLAN), script=sha(Path(__file__)), old_model=sha(MODEL),
        crosscheck="Independently reconstruct all four historical five-way distributions, integer strict wins and both the direct least-squares and closed-form utility in every question. Check all direct choices, counts, raw logits and utilities against the primary blind files.")))


def independent(q, params):
    ids = q["pool"]
    original = q["original"]
    assert ids == original["order"] == IDS
    z = np.asarray(original["logits"], dtype=float)
    assert z.shape == (5,) and np.isfinite(z).all()
    observed = {}
    for menu in q["pairs_a"] + q["pairs_b"]:
        order = tuple(ids.index(v) for v in menu["order"])
        values = np.array(menu["logits"], dtype=float)
        assert list(menu["display"]) == menu["order"] and order[0] != order[1]
        assert values.shape == (2,) and np.isfinite(values).all() and order not in observed
        observed[order] = dict(zip(order, values, strict=True))
    assert len(observed) == 20
    incidence, margins = [], []
    wins = np.zeros(5, dtype=int)
    margin_sum = np.zeros(5)
    for i, j in combinations(range(5), 2):
        both = [view[i] - view[j] for view in (observed[i, j], observed[j, i])]
        wins[i] += all(d > 0 for d in both)
        wins[j] += all(d < 0 for d in both)
        edge = np.zeros(5)
        edge[i], edge[j] = 1, -1
        incidence.append(edge)
        mean = sum(both) / 2
        margins.append(mean)
        margin_sum[i] += mean
        margin_sum[j] -= mean
    utilities = np.linalg.lstsq(incidence, margins, rcond=None)[0]
    analytic = margin_sum / 5
    assert np.max(np.abs(utilities - analytic)) < TOL
    prior = np.array([sum(expit(z[i] - z[j]) for j in range(5) if j != i) / 4 for i in range(5)])
    gap = np.array([z[i] - max(z[k] for k in range(5) if i != k) for i in range(5)])
    common = [log_softmax(z), rankdata(-z), gap, prior]
    residual = utilities - (z - z.mean())
    features = dict(
        expected_AB=common, wins_AB=[*common, wins / 4], continuous_AB=[*common, residual],
        continuous_wins_AB=[*common, residual, wins / 4])
    probs = {}
    for arm in ARMS:
        f = np.column_stack(features[arm])
        par = params[arm]
        probs[arm] = softmax(((f - f.mean(axis=0)) / par["scale"]) @ par["w"]).tolist()
    max_util = utilities.max()
    decisions = dict(original=IDS[np.argmax(z)],
                     wins=IDS[max(range(5), key=lambda i: (wins[i], z[i], -i))],
                     margin=IDS[next(i for i in range(5) if max_util - utilities[i] <= TOL)])
    return dict(choices=decisions, probabilities=probs, win_counts=wins.tolist(),
                original_logits=z.tolist(), utilities=utilities.tolist())


def make(qs):
    params = json.loads(MODEL.read_bytes())["params"]["CommonsenseQA"]
    represented = []
    for q in qs:
        assert q["dataset"] == "CommonsenseQA"
        orig = q["original"]
        represented.append(historic.represent(q | {"original": {"display": orig["order"]} | orig}))
    baseline = historic.predict(represented, params)
    rows = []
    max_error = 0.0
    for q, ref in zip(qs, baseline, strict=True):
        independently = independent(q, params)
        canonical = {m: ref["probs"][m] for m in ARMS}
        for m in ARMS:
            p, p2 = canonical[m], independently["probabilities"][m]
            diff = np.max(np.abs(np.array(p) - p2))
            max_error = max(max_error, float(diff))
            assert diff < TOL and np.argmax(p) == np.argmax(p2)
        independently.update(probabilities=canonical)
        rows.append({k: q[k] for k in ("qid", "dataset", "split", "group", "source_split", "pool")} | independently)
    return rows, max_error


def replay():
    old = [q for q in read(OLD / "old_bundles.jsonl") if q["dataset"] == "CommonsenseQA"]
    assert len(old) == CONFIG["old_questions"]
    qset = [q for q in read(OLD / "new_bundles.jsonl") if q["dataset"] == "CommonsenseQA"]
    archive = {rowkey(q): q for q in read(OLD / "model/blind.jsonl") if q["dataset"] == "CommonsenseQA"}
    rows, internal_error = make(qset)
    assert len(rows) == len(archive)
    for row in rows:
        gold_free_archive = archive[rowkey(row)]["probs"]
        assert all(row["probabilities"][arm] == gold_free_archive[arm] for arm in ARMS)
    frozen(DEST / "archive_replay.json", json_bytes(dict(
        historical_training_n=len(old), archived_blind_n=len(rows),
        fitted_probabilities_exact=len(rows)*len(ARMS)*5,
        independent_reconstruction_max_probability_error=internal_error)))


def public_inputs(part):
    for source in (STUDY / f"{part}_inputs.jsonl", STUDY / part / "inputs.jsonl"):
        if source.exists():
            return source
    raise FileNotFoundError(f"No public inputs for {part}")


def predict(part):
    source = STUDY / f"{part}_bundles.jsonl"
    public = public_inputs(part)
    items = read(source)
    inputs = {rowkey(q): q for q in read(public)}
    assert len(items) == len(inputs) and {rowkey(q) for q in items} == inputs.keys()
    for q in items:
        assert all(q[k] == inputs[rowkey(q)][k] for k in ("split", "source_split", "group"))
    rows, error = make(items)
    path = DEST / f"{part}_blind.jsonl"
    frozen(path, dump(rows))
    frozen(DEST / f"{part}_manifest.json", json_bytes(dict(
        n=len(rows), source=sha(source), public_inputs=sha(public), model=sha(MODEL),
        script=sha(Path(__file__)), predictions=sha(path), independent_max_probability_error=error)))


def crosscheck(part):
    primary = STUDY / "scoring" / f"{part}_blind.jsonl"
    reference = {rowkey(q): q for q in read(primary)}
    independent_rows = read(DEST / f"{part}_blind.jsonl")
    assert len(independent_rows) == len(reference)
    max_error = 0.0
    ties = 0
    for q in independent_rows:
        r = reference[rowkey(q)]
        for k in ("pool", "split", "source_split", "group", "win_counts", "original_logits"):
            assert r[k] == q[k], (q["qid"], k)
        error = np.max(np.abs(np.array(r["utilities"]) - q["utilities"]))
        max_error = max(max_error, float(error))
        assert error < TOL and all(q["choices"][m] == r["choices"][m] for m in ("original", "wins", "margin"))
        u = np.array(q["utilities"])
        ties += int(np.sum(u.max()-u < TOL) > 1)
    frozen(DEST / f"{part}_primary_qa.json", json_bytes(dict(n=len(reference),
        matches_original=len(reference), matches_max_wins=len(reference), matches_margin=len(reference),
        matches_all_five_raw_logits_and_integer_wins=len(reference), maximum_utility_difference=max_error,
        tied_best_utility_questions=ties, primary=sha(primary), independent=sha(DEST / f"{part}_blind.jsonl"))))


def panel(rows, labels):
    n = len(rows)
    y = np.array([IDS.index(labels[rowkey(row)]) for row in rows])
    rng = np.random.default_rng(9085310)
    weights = np.zeros((10000, n))
    for split in sorted({q["split"] for q in rows}):
        columns = [i for i,q in enumerate(rows) if q["split"] == split]
        size = len(columns)
        weights[:, columns] = rng.multinomial(size, np.full(size, 1/size), len(weights))
    methods = {}
    metrics = {}
    choices = {}
    for arm in ARMS:
        p = np.array([q["probabilities"][arm] for q in rows])
        chosen = p.argmax(axis=1)
        choices[arm] = chosen
        metrics[arm, "accuracy"] = (chosen == y).astype(float)
        metrics[arm, "nll"] = -np.log(p[np.arange(n), y].clip(min=1e-300))
        metrics[arm, "brier"] = np.sum((p - np.eye(5)[y])**2, axis=1)
        methods[arm] = dict(correct=int((chosen == y).sum()))
        methods[arm].update({k: float(metrics[arm,k].mean()) for k in ("accuracy", "nll", "brier")})
    draw_means = weights @ np.stack(list(metrics.values()),axis=1) / n
    bootstrap = dict(zip(metrics, draw_means.T, strict=True))
    contrasts = {}
    for method, ref in CONTRASTS:
        dhit = metrics[method, "accuracy"] - metrics[ref, "accuracy"]
        delta = dict(rescued=int(sum(dhit > 0)), harmed=int(sum(dhit < 0)), changed=int(sum(choices[method] != choices[ref])))
        for k in ("accuracy", "nll", "brier"):
            ci = np.quantile(bootstrap[method,k] - bootstrap[ref,k], [.0125,.025,.975,.9875])
            v = metrics[method,k] - metrics[ref,k]
            delta[k] = dict(value=float(v.mean()), ci95=ci[[1,2]].tolist(), ci97_5=ci[[0,3]].tolist())
        contrasts[f"{method} minus {ref}"] = delta
    return dict(n=n, methods=methods, contrasts=contrasts)


def score(part):
    for stage in PARTS:
        m = json.loads((DEST / f"{stage}_manifest.json").read_bytes())
        assert m["script"] == sha(Path(__file__)) and m["predictions"] == sha(DEST / f"{stage}_blind.jsonl")
    keyfile = STUDY / f"{part}_labels.jsonl"
    rows = read(DEST / f"{part}_blind.jsonl")
    labeled = read(keyfile)
    labels = {rowkey(q): q["gold"][0] for q in labeled}
    assert all(len(q["gold"]) == 1 for q in labeled) and len(rows) == len(labeled) == len(labels)
    assert {rowkey(q) for q in rows} == labels.keys() and {q["split"] for q in rows} == {"confirm", "reserve"}
    out = {key:panel([q for q in rows if key == "all" or q["split"] == key], labels) for key in ("all", "confirm", "reserve")}
    frozen(DEST / f"{part}_summary.json", json_bytes(out))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("freeze","predict","qa","score"))
    parser.add_argument("part", choices=PARTS, nargs="?")
    args = parser.parse_args()
    check_versions()
    if args.action == "freeze":
        replay()
    elif args.action == "predict":
        predict(args.part)
    elif args.action == "qa":
        crosscheck(args.part)
    else:
        score(args.part)
