"""Post-hoc probability comparisons using fixed group-out folds and a temperature-only control."""
import argparse
import csv
from collections import defaultdict
import itertools
import json
import math
from pathlib import Path

import numpy as np
from scipy.optimize import brentq
from scipy.special import softmax

from choice_pair_rerank import DEST, MODELS, TASKS, fold_by_group


METHODS = ("single", "temperature", "B3", "pair_mask", "pair_real")
BOOTSTRAP_SEED = 20261201
DRAWS = 2000


def scaled_p(logp, beta):
    if math.isinf(beta):
        top = (logp == logp.max()).astype(float)
        return top / top.sum()
    return softmax(beta * (logp - logp.max()))


def fit_beta(training):
    """Solve for the inverse temperature minimizing equal-question mean NLL."""
    if all(np.ptp(lp) == 0 for lp, _ in training):
        return 1.0
    if all(lp[y] == lp.max() for lp, y in training):
        return math.inf

    def gradient(beta):
        return sum(float(scaled_p(lp, beta) @ lp) - lp[y] for lp, y in training)

    if gradient(0.) >= 0:
        return 0.
    upper = 1.
    while gradient(upper) < 0:
        upper *= 2.
    return brentq(gradient, 0., upper)


def probability_metrics(p, y):
    if not (np.isclose(sum(p), 1.) and np.all(np.isfinite(p)) and min(p) >= 0.):
        raise ValueError("Invalid predicted distribution")
    errors = np.array(p, dtype=float)
    errors[y] -= 1
    return -np.log(max(float(p[y]), 1.e-300)), errors @ errors


def compare(records):
    ordered = sorted(records, key=lambda r:r["qid"])
    n = len(ordered)
    assignment = fold_by_group(ordered)
    if len(assignment) != n or len({r["qid"] for r in ordered}) != n:
        raise ValueError("This paired bootstrap expects one original question per source group")
    if any(assignment[r["group"]] != r["fold"] for r in ordered):
        raise ValueError("Reported group split differs from the pair study freeze")
    rows = []
    for r in ordered:
        p = np.asarray(r["p"]["single"], dtype=float)
        if len(r["gold"]) != 1 or len(p) != len(r["pool"]) or min(p) <= 0:
            raise ValueError("Single positive-probability scores and a unique target are required")
        y = r["pool"].index(r["gold"][0])
        rows.append((np.log(p), y))
    folds = np.array([r["fold"] for r in ordered])
    if set(folds) != set(range(5)):
        raise ValueError("All five frozen folds are required")
    betas = [fit_beta([rows[i] for i in np.flatnonzero(folds != fold)]) for fold in range(5)]
    metrics = {m:[] for m in METHODS}
    correct = {m:0 for m in METHODS}
    for row, (lp, y) in zip(ordered, rows, strict=True):
        raw_winner = row["pred"]["single"]
        for method in METHODS:
            if method == "temperature":
                p = scaled_p(lp, betas[row["fold"]])
                # Every finite beta >= 0 is monotone; for uniform (beta=0) or other
                # exact ties retain original ranking and its existing tie decision.
                choice = raw_winner
                if p[row["pool"].index(choice)] != p.max():
                    raise ValueError("Original winner is incompatible with scalar calibration")
            else:
                p = row["p"][method]
                choice = row["pred"][method]
            point = probability_metrics(p, y)
            if method != "temperature" and not np.allclose(
                    point, [row["nll"][method], row["brier"][method]], rtol=1.e-10, atol=1.e-13):
                raise ValueError("Existing candidate distribution does not reproduce its logged metrics")
            metrics[method].append(point)
            correct[method] += int(choice == row["pool"][y])
    draws = np.random.default_rng(BOOTSTRAP_SEED).integers(n, size=(DRAWS,n))
    for ref, method in itertools.combinations(METHODS, 2):
        a, b = np.array(metrics[ref]), np.array(metrics[method])
        delta = b - a
        lower, upper = np.quantile(delta[draws].mean(axis=1), [.025,.975], axis=0)
        result = dict(dataset=ordered[0]["dataset"], model=ordered[0]["model"], scheme="group_oof_post_hoc",
                      reference=ref, method=method, n=n, ref_correct=correct[ref], correct=correct[method],
                      beta_by_fold=json.dumps(["inf" if math.isinf(v) else v for v in betas]),
                      bootstrap_draws=DRAWS, bootstrap_seed=BOOTSTRAP_SEED)
        for j,name in enumerate(("nll","brier")):
            result["reference_"+name] = a[:,j].mean()
            result[name] = b[:,j].mean()
            result[name+"_delta"] = delta[:,j].mean()
            result[name+"_delta_ci_lo"] = lower[j]
            result[name+"_delta_ci_hi"] = upper[j]
        yield result


def main(source, output):
    grouped = defaultdict(list)
    with source.open(encoding="utf8") as stream:
        for r in map(json.loads, stream):
            if r["scheme"] == "group_oof":
                grouped[r["dataset"],r["model"]].append(r)
    if set(grouped) != set(itertools.product(TASKS, MODELS)):
        raise ValueError("Missing dataset or model")
    output_rows = [s for records in grouped.values() for s in compare(records)]
    with output.open("w", encoding="utf-8-sig", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=list(output_rows[0]))
        writer.writeheader()
        writer.writerows(output_rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions", type=Path, default=DEST/"predictions.jsonl")
    parser.add_argument("--out", type=Path, default=DEST/"probability_control.csv")
    args = parser.parse_args()
    main(args.predictions, args.out)
