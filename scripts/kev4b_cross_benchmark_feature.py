"""Fit a strict-wins feature on historical CommonsenseQA, transport unchanged to four-choice tests."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp
from kev4b_cross_benchmark_score import IDS, OUT, PARTS, ROOT, STUDY, save
from kev4b_signal_design import dump, frozen, read, rowkey
from kev4b_three_design import sha


OLD = ROOT / "results/kev4b_csqa_duels_20261202"
DEST = STUDY / "feature_transfer"
FIT_FILE = DEST / "csqa_fit.json"


def features(z, w):
    z = np.asarray(z, dtype=float)
    w = np.asarray(w, dtype=float)/(len(z)-1)
    return np.stack([z-z.mean(),w-w.mean()],axis=1)


def fit():
    DEST.mkdir(parents=True, exist_ok=True)
    source = OLD / "scoring/train_blind.jsonl"
    key_file = OLD / "train_labels.jsonl"
    rows, keys = read(source), {rowkey(q):q["gold"][0] for q in read(key_file)}
    assert len(rows) == len(keys) == 1280
    x = np.array([features(q["original_logits"],q["win_counts"]) for q in rows])
    y = np.array([q["pool"].index(keys[rowkey(q)]) for q in rows])
    ix = np.arange(len(x))
    models = {}
    for name, width in (("original",1), ("original_plus_wins",2)):
        terms = x[:,:,:width]
        def objective(beta):
            scores = terms @ beta
            logp = scores - logsumexp(scores, axis=1,keepdims=True)
            residual = np.exp(logp)
            residual[ix,y] -= 1.
            loss = -logp[ix,y].mean() + .0001*(beta@beta)/2
            grad = (terms*residual[:,:,None]).sum(axis=1).mean(axis=0) + .0001*beta
            return loss, grad
        result = minimize(objective, np.ones(width), jac=True, method="L-BFGS-B",
                          bounds=[(1e-6,None)] + [(None,None)]*(width-1),
                          options={"gtol":1e-10,"ftol":1e-14})
        assert result.success and np.isfinite(result.x).all()
        models[name] = result.x.tolist()
    save(FIT_FILE, {"historical_questions":len(rows), "features":["within-question centered original logit",
         "within-question centered strict win count divided by number of opponents"],
         "objective":"Mean conditional multinomial NLL plus 0.0001/2 times squared coefficient norm",
         "models":models,"scorer_sha256":sha(Path(__file__)),"source_sha256":sha(source),"labels_sha256":sha(key_file),
         "evaluation":"Secondary only. Compare top-1 accuracy, multiclass log loss and Brier score with each rule frozen. No coefficients estimated on ARC or RACE."})


def freeze(part):
    models = json.loads(FIT_FILE.read_bytes())["models"]
    rows = read(OUT / f"{part}_blind.jsonl")
    outputs = []
    for q in rows:
        x = features([q["original_logits"][i] for i in IDS],[q["win_counts"][i] for i in IDS])
        dist = {}
        for name,beta in models.items():
            scores = x[:,:len(beta)] @ beta
            dist[name] = (scores - logsumexp(scores)).tolist()
        assert IDS[np.argmax(dist["original"])] == q["choices"]["original"]
        outputs.append({"dataset":q["dataset"],"qid":q["qid"],"split":q["split"],"group":q["group"],"log_prob":dist})
    frozen(DEST / f"{part}_blind.jsonl", dump(outputs))


def score():
    predictions = {p:read(DEST / f"{p}_blind.jsonl") for p in PARTS}
    assert all(len(v)==600 for v in predictions.values())
    out = {}
    for part,rows in predictions.items():
        key = {rowkey(r):r["gold"][0] for r in read(STUDY / f"{part}_labels.jsonl")}
        y = np.array([IDS.index(key[rowkey(q)]) for q in rows])
        metrics = {}
        for name in rows[0]["log_prob"]:
            logp = np.array([q["log_prob"][name] for q in rows])
            probs = np.exp(logp)
            metrics[name] = {"correct":int((logp.argmax(axis=1)==y).sum()),
                             "log_loss":float(-logp[np.arange(len(rows)),y].mean()),
                             "brier":float(((probs-np.eye(len(IDS))[y])**2).sum(axis=1).mean())}
        out[part] = metrics
    save(DEST / "metrics.json", out)
    print(out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("action", choices=("fit","freeze","score"))
    ap.add_argument("part", nargs="?", choices=PARTS)
    args = ap.parse_args()
    if args.action == "fit":
        fit()
    elif args.action == "freeze":
        freeze(args.part)
    else:
        score()
