"""Freeze, fit and test five-way KEV rankings from two complementary comparison graphs."""
import argparse
from itertools import combinations
import json
from pathlib import Path

import numpy as np
from scipy.special import expit, log_softmax, softmax
from scipy.stats import rankdata

from choice_response_analysis import digest
from kev4b_probability_model import fit_listwise, gap, verify
from kev4b_probability_pairs import ci, resample
from kev4b_signal_challenge import json_bytes, keys_for
from kev4b_signal_design import DATASETS, dump, frozen, read, rowkey, signature


ROOT = Path(__file__).resolve().parents[1] / "results"
OUT = ROOT / "kev4b_complement_20261202"
PREVIOUS = ROOT / "kev4b_probability_20261202"
DEST = OUT / "model"
ARMS = ("A", "B", "AB")
BASE = ("log_p", "rank", "gap")
FEATURES = {"base": BASE}
TRANSPORT = {}
CONTRASTS = []
for arm in ARMS:
    opponent = (*BASE, f"expected_{arm}")
    continuous = (*opponent, f"utility_residual_{arm}")
    FEATURES[f"expected_{arm}"] = opponent
    FEATURES[f"wins_{arm}"] = (*opponent, f"win_fraction_{arm}")
    FEATURES[f"continuous_{arm}"] = continuous
    FEATURES[f"continuous_wins_{arm}"] = (*continuous, f"win_fraction_{arm}")
    CONTRASTS.extend([
        (f"wins_{arm}", f"expected_{arm}"),
        (f"wins_{arm}", "base"),
        (f"wins_{arm}", "original"),
        (f"continuous_{arm}", f"expected_{arm}"),
        (f"continuous_wins_{arm}", f"continuous_{arm}"),
        (f"continuous_wins_{arm}", f"wins_{arm}"),
        (f"direct_{arm}", "original"),
    ])
for name in ("expected", "wins", "continuous", "continuous_wins"):
    TRANSPORT[f"transfer_{name}_B"] = (f"{name}_A", f"{name}_B")
    CONTRASTS.append((f"transfer_{name}_B", f"{name}_B"))
CONTRASTS.extend([
    ("transfer_wins_B", "transfer_expected_B"),
    ("transfer_continuous_wins_B", "transfer_continuous_B"),
])
for name in ("wins", "continuous", "continuous_wins", "direct"):
    CONTRASTS.extend([(f"{name}_B", f"{name}_A"),
                      (f"{name}_AB", f"{name}_A"), (f"{name}_AB", f"{name}_B")])


def plan():
    DEST.mkdir(parents=True, exist_ok=True)
    frozen(DEST / "plan.json", json_bytes({
        "code_sha256": digest(Path(__file__)), "features": FEATURES,
        "transport": TRANSPORT, "contrasts_method_minus_reference": CONTRASTS,
        "unit": "One equally weighted original question, with five candidates and one official key. Source cohorts separate.",
        "primary": "wins_B vs expected_B and wins_AB vs expected_AB on five-way NLL. Also test old-A coefficients applied unchanged to B against similarly transported expected-B controls.",
        "win": "Strictly beating the same opponent in both display orders counts one; divide by number of distinct opponents (2,2,4).",
        "expected": "Mean sigmoid of the original candidate logit minus each encountered opponent logit. A baseline for how easy the sampled opponents look to KEV before it sees binary menus, not an estimate of the joint event of winning in both orders.",
        "continuous": "Least squares node utilities using the mean content-oriented log odds in two orders on each unordered edge. Add centered utility minus centered original logits to the baseline.",
        "fit": "Model per task on prior 212 labeled questions, grouped five-fold historical OOF also reported. Within-item centered features standardized with historical RMS, shared-candidate softmax, fixed L2=0.1. No hyperparameter or threshold selection.",
        "evaluation": "Save predictions for previously scored 278 questions without keys before filling scores. Ring A results and the question labels were already known in the original research. Intervals are 10,000 paired stratified question bootstraps (nominal, no familywise adjustment), without refitting.",
        "directions": "Negative NLL or sum-of-five-errors Brier differences improve probabilities; positive accuracy difference improves decisions.",
    }))


def read_ring(views, ids):
    if len(views) != 10:
        raise ValueError("Expected ten directed matchups per ring")
    by_pair = {}
    for view in views:
        order = view["order"]
        if order != view["display"] or len(order) != 2 or order[0] == order[1]:
            raise ValueError("Two distinct, stable content labels must be present")
        i, j = (ids.index(k) for k in order)
        logits = np.array(view["logits"], dtype=float)
        if logits.shape != (2,) or not np.isfinite(logits).all():
            raise ValueError("Invalid binary scores")
        key = tuple(sorted((i, j)))
        oriented = float((logits[0]-logits[1]) * (1 if i < j else -1))
        scores = by_pair.setdefault(key, {})
        if i in scores:
            raise ValueError("Repeated directed edge")
        scores[i] = oriented
    if len(by_pair) != 5 or any(set(scores) != set(edge) for edge, scores in by_pair.items()):
        raise ValueError("Incomplete bidirectional ring")
    return {edge: [scores[k] for k in edge] for edge, scores in by_pair.items()}


def graph_features(edges, logits):
    degree = 2*len(edges)//5
    design = np.zeros((len(edges), 5))
    margins = np.zeros(len(edges))
    wins = np.zeros(5)
    expected = np.zeros(5)
    for column, ((i, j), pair) in enumerate(sorted(edges.items())):
        design[column, i], design[column, j] = 1, -1
        margins[column] = np.mean(pair)
        wins[i] += min(pair) > 0
        wins[j] += max(pair) < 0
        expected[i] += expit(logits[i]-logits[j])
        expected[j] += expit(logits[j]-logits[i])
    if not np.all(np.abs(design).sum(axis=0) == degree) or np.linalg.matrix_rank(design) != 4:
        raise ValueError("Graph is not regular and connected")
    utility = np.linalg.lstsq(design, margins, rcond=None)[0]
    return utility, wins/degree, expected/degree


def represent(row):
    ids = row["pool"]
    if ids != list("ABCDE") or row["original"]["order"] != ids or row["original"]["display"] != ids:
        raise ValueError("Canonical original needed")
    logits = np.array(row["original"]["logits"], dtype=float)
    if logits.shape != (5,) or not np.isfinite(logits).all():
        raise ValueError("Invalid original scores")
    ring_a = read_ring(row["pairs_a"], ids)
    ring_b = read_ring(row["pairs_b"], ids)
    if set(ring_a) & set(ring_b) or set(ring_a) | set(ring_b) != set(combinations(range(5), 2)):
        raise ValueError("The two sets of opponents must partition all ten pairs")
    features = dict(log_p=log_softmax(logits), rank=rankdata(-logits,method="average"), gap=gap(logits))
    direct = {"original": softmax(logits)}
    for arm, edges in zip(ARMS, (ring_a, ring_b, ring_a | ring_b)):
        utility, fraction, expected = graph_features(edges, logits)
        features[f"utility_residual_{arm}"] = utility - (logits-logits.mean())
        features[f"win_fraction_{arm}"] = fraction
        features[f"expected_{arm}"] = expected
        direct[f"direct_{arm}"] = softmax(utility)
    return {k: row[k] for k in ("dataset","qid","group","split","source_split","pool")} | {
        "features": features, "direct": direct,
    }


def matrix(rows, arm):
    x = np.stack([np.column_stack([r["features"][k] for k in FEATURES[arm]]) for r in rows])
    return x-x.mean(axis=1, keepdims=True)


def targets(rows, keys):
    return np.array([r["pool"].index(keys[rowkey(r)]) for r in rows])


def train(rows, keys):
    y = targets(rows, keys)
    return {name: fit_listwise(matrix(rows, name), y) for name in FEATURES}


def predict(rows, params):
    methods = {name: np.stack([r["direct"][name] for r in rows]) for name in rows[0]["direct"]}
    specs = {key:(key,key) for key in FEATURES} | TRANSPORT
    for name, (fit_arm, test_arm) in specs.items():
        fitted = params[fit_arm]
        x = matrix(rows, test_arm)
        methods[name] = softmax((x / fitted["scale"]) @ fitted["w"], axis=1)
    return [{k:r[k] for k in ("dataset","qid","group","split","source_split","pool")} | {
        "probs":{name:p[i].tolist() for name,p in methods.items()}
    } for i,r in enumerate(rows)]


def evaluate_question_scores(rows, keys, intervals=True):
    y = targets(rows, keys)
    n = len(y)
    methods = {}
    values = {}
    for name in rows[0]["probs"]:
        p = np.array([r["probs"][name] for r in rows])
        if not np.isfinite(p).all() or not np.allclose(p.sum(axis=1), 1):
            raise ValueError("Invalid five-way predictions")
        hit = (p.argmax(axis=1)==y).astype(int)
        nll = -np.log(p[np.arange(n),y].clip(min=1.e-300))
        brier = np.square(p-np.eye(5)[y]).sum(axis=1)
        values[name] = {"accuracy":hit, "nll":nll, "brier":brier}
        methods[name] = {k:float(v.mean()) for k,v in values[name].items()} | {"correct":int(hit.sum())}
    out = {"n": n, "methods":methods}
    if not intervals:
        return out
    ix = resample(rows)
    out["contrasts"] = {}
    for method, reference in CONTRASTS:
        v, ref = values[method], values[reference]
        change = v["accuracy"]-ref["accuracy"]
        out["contrasts"][f"{method} minus {reference}"] = {
            "rescued_vs_reference":int((change>0).sum()), "harmed_vs_reference":int((change<0).sum()),
            **{k:ci(v[k]-ref[k],ix) for k in v},
        }
    return out


def historical_oof(rows, keys):
    folds = np.zeros(len(rows), dtype=int)
    for source in sorted({r["source_split"] for r in rows}):
        indices = sorted((i for i,r in enumerate(rows) if r["source_split"]==source),
                         key=lambda i:signature("probability-old-oof-v1",rows[i]["dataset"],rows[i]["group"]))
        for index, i in enumerate(indices):
            folds[i] = index%5
    out = []
    for fold in range(5):
        train_rows = [r for i,r in enumerate(rows) if folds[i] != fold]
        test_rows = [r for i,r in enumerate(rows) if folds[i] == fold]
        out.extend(predict(test_rows,train(train_rows,keys)))
    if set(map(rowkey,out)) != set(map(rowkey,rows)):
        raise ValueError("Incomplete out-of-fold coverage")
    return evaluate_question_scores(out,keys,intervals=False)


def main(action):
    plan()
    if action == "plan":
        return
    old = OUT / "old_bundles.jsonl"
    new = OUT / "new_bundles.jsonl"
    blind = DEST / "blind.jsonl"
    model = DEST / "fitted.json"
    if action == "fit":
        rows = [represent(r) for r in read(old)]
        verify(rows, True)
        keys = keys_for(PREVIOUS / "old_labels.jsonl")
        if set(map(rowkey, rows)) != set(keys):
            raise ValueError("Historical keys do not match")
        params, oof = {}, {}
        for dataset in sorted(DATASETS):
            rs = [r for r in rows if r["dataset"] == dataset]
            params[dataset] = train(rs, keys)
            oof[dataset] = historical_oof(rs, keys)
        frozen(model,json_bytes({"old_sha256":digest(old), "params":params}))
        frozen(DEST / "historical_oof.json",json_bytes(oof))
    elif action == "predict":
        rows = [represent(r) for r in read(new)]
        verify(rows, False)
        historic = read(old)
        if {r["group"] for r in rows} & {r["group"] for r in historic} or set(map(rowkey,rows)) & set(map(rowkey,historic)):
            raise ValueError("Historical data overlap held-out questions")
        fitted = json.loads(model.read_bytes())
        if fitted["old_sha256"] != digest(old):
            raise ValueError("Historical bundle changed")
        out = []
        for ds in sorted(DATASETS):
            out.extend(predict([r for r in rows if r["dataset"] == ds], fitted["params"][ds]))
        frozen(blind,dump(out))
        frozen(DEST/"blind_manifest.json",json_bytes({
            "n":len(out),"code_sha256":digest(Path(__file__)),"source_sha256":digest(new),
            "model_sha256":digest(model),"predictions_sha256":digest(blind),
        }))
    else:
        manifest = json.loads((DEST/"blind_manifest.json").read_bytes())
        if manifest["predictions_sha256"] != digest(blind) or manifest["source_sha256"] != digest(new):
            raise ValueError("Scored predictions or input changed")
        rows = read(blind)
        keys = keys_for(PREVIOUS / "labels.jsonl")
        if set(map(rowkey, rows)) != set(keys):
            raise ValueError("Evaluation keys do not match")
        results = {}
        for ds in sorted(DATASETS):
            results[ds] = {}
            for panel in ("confirm","reserve","main","external"):
                splits = ("confirm","reserve") if panel=="main" else (panel,)
                rs = [r for r in rows if r["dataset"]==ds and r["split"] in splits]
                if rs:
                    results[ds][panel] = evaluate_question_scores(rs, keys)
        frozen(DEST/"summary.json", json_bytes(results))
    print(action, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("plan","fit","predict","evaluate"))
    main(parser.parse_args().action)
