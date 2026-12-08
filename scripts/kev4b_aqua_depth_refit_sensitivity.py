"""Paired two-sample bootstrap for sensitivity to the AQuA calibration and evaluation samples."""
import json
from pathlib import Path

import numpy as np
from scipy.special import logsumexp
from threadpoolctl import threadpool_limits

from kev4b_aqua_depth_fit import IDS, STUDY, prepare
from kev4b_probability_model import L2, fit_listwise
from kev4b_signal_design import frozen, read, rowkey
from kev4b_three_design import sha


ARMS = ("P", "R", "D1", "D2", "D3")
CONTRASTS = [(k, "P") for k in ARMS[1:]] + [("D2", "D1"), ("D3", "D2")]
DRAWS = 2000
SEED = 41981302
NAMES = ("alternative_bits_per_original_error", "accuracy_difference")


def load(part):
    rows, matrices = prepare(part)
    keys = {rowkey(q): IDS.index(q["gold"][0]) for q in read(STUDY/f"{part}_labels.jsonl")}
    y = np.array([keys[rowkey(q)] for q in rows])
    return rows, {k: np.array([m[k] for m in matrices]) for k in ARMS}, y


class WeightedReadout:
    """In unscaled coordinates the replicate's RMS induces a diagonal ridge."""
    def __init__(self, x, y, beta):
        self.x = x
        self.xx = (x[:,:,:,None] * x[:,:,None,:]).reshape(x.shape[0]*5, -1)
        self.squares = (x*x).mean(axis=1)
        self.gold = x[np.arange(len(y)),y]
        self.beta = beta

    def fit(self, weights):
        # weights sum to one and reproduce sampling training questions with replacement.
        penalty = L2 * np.where(weights @ self.squares >= 1.e-16, weights @ self.squares, 1.)
        observed = weights @ self.gold
        beta = self.beta.copy()
        for iteration in range(15):
            z = self.x @ beta
            z -= z.max(axis=1,keepdims=True)
            p = np.exp(z)
            p /= p.sum(axis=1,keepdims=True)
            means = np.einsum("nc,ncf->nf",p,self.x)
            gradient = weights @ means - observed + penalty*beta
            if np.max(np.abs(gradient)) < 2.e-9:
                return beta
            e_products = ((p*weights[:,None]).ravel() @ self.xx).reshape(len(beta),len(beta))
            hess = e_products - means.T @ (means*weights[:,None]) + np.diag(penalty)
            beta -= np.linalg.solve(hess, gradient)
        raise RuntimeError("Weighted softmax fit failed to converge.")


def metrics(z, y, top):
    n = len(y)
    hits = (z.argmax(axis=1)==y).astype(float)
    target = z[np.arange(n),y]
    other = z.copy()
    other[np.arange(n),top] = -np.inf
    alt = np.where(top != y, (target - logsumexp(other,axis=1))/np.log(2.), 0.)
    return np.column_stack([alt,hits])


def distribution(estimate, draws):
    return {"estimate":float(estimate), "ci95":np.quantile(draws,[.025,.975]).tolist(),
            "fraction_positive":float(np.mean(draws>0))}


def run():
    _, tx, ty = load("train")
    rows, vx, vy = load("test")
    all_q = read(STUDY/"scoring/test_blind.jsonl")
    assert list(map(rowkey,all_q))==list(map(rowkey,rows))
    top = np.array([IDS.index(q["original_top"]) for q in all_q])
    wrong = (top!=vy).astype(float)
    wave = np.array([q["split"] for q in rows])
    indices = [np.flatnonzero(wave==s) for s in sorted(set(wave))]
    assert [len(ix) for ix in indices]==[800,800] and len(ty)==600
    refits = {}
    central = {}
    max_logp_error = 0.
    decisions = 0
    agreement = 0
    for k in ARMS:
        fitted = fit_listwise(tx[k],ty)
        beta = np.array(fitted["w"]) / fitted["scale"]
        refits[k] = WeightedReadout(tx[k],ty,beta)
        scores = vx[k] @ beta
        lp = scores - logsumexp(scores,axis=1,keepdims=True)
        original = np.array([q["log_prob"][k] for q in all_q])
        max_logp_error = max(max_logp_error, float(np.abs(lp-original).max()))
        decisions += int((lp.argmax(axis=1)==original.argmax(axis=1)).sum())
        newton = refits[k].fit(np.ones(len(ty))/len(ty))
        agreement += int(((vx[k] @ newton).argmax(axis=1)==original.argmax(axis=1)).sum())
        central[k] = metrics(scores,vy,top).sum(axis=0) / np.array([wrong.sum(),len(vy)])
    print(f"Replayed {decisions}/8000 decisions; Newton optimum matched {agreement}/8000, maximum replay log-score difference {max_logp_error:.9g}",flush=True)
    assert decisions==8000 and agreement>=7998 and max_logp_error<1.e-6
    rng = np.random.default_rng(SEED)
    joint = {k:np.empty((DRAWS,2)) for k in ARMS}
    reweighted_raw = np.empty(DRAWS)
    for i in range(DRAWS):
        tw = np.bincount(rng.integers(0,len(ty),len(ty)),minlength=len(ty)).astype(float) / len(ty)
        vw = np.zeros(len(vy))
        for ix in indices:
            vw[ix] = np.bincount(rng.integers(0,len(ix),len(ix)),minlength=len(ix))
        denom = np.array([vw @ wrong, vw.sum()])
        reweighted_raw[i] = (vw @ (1-wrong))/vw.sum()
        for k in ARMS:
            beta = refits[k].fit(tw)
            joint[k][i] = vw @ metrics(vx[k] @ beta,vy,top) / denom
        if (i+1)%500==0:
            print(f"Completed {i+1}/{DRAWS} calibration and test draws",flush=True)
    results = {}
    for a,b in CONTRASTS:
        center = central[a]-central[b]
        draws = joint[a]-joint[b]
        results[f"{a}-{b}"] = {name:distribution(center[j],draws[:,j]) for j,name in enumerate(NAMES)}
    raw_hit = 1-wrong.mean()
    against_raw = {k:distribution(central[k][1]-raw_hit,joint[k][:,1]-reweighted_raw) for k in ARMS}
    out = {"purpose":"Post hoc calibration plus independent held-out question resampling. Percentile intervals are pointwise conditional on this corpus, model and query schedule.",
           "method":"Sample 600 calibration questions with replacement. Recompute feature RMS and refit all five softmax probes with the original fixed ridge on the same draw. Independently sample each 800-question test wave with replacement and evaluate all probes on identical test draws. Use fixed native raw top as error anchor.",
           "seed":SEED,"draws":DRAWS,"frozen_decisions_checked":decisions,"weighted_newton_central_decisions_checked":agreement,
           "maximum_replayed_log_probability_error":max_logp_error,"max_bootstrap_accuracy_difference_P_vs_raw":float(np.max(np.abs(joint["P"][:,1]-reweighted_raw))),
           "source_blind_sha256":sha(STUDY/"scoring/test_blind.jsonl"),"script_sha256":sha(Path(__file__)),
           "readout_vs_raw_accuracy":against_raw,"paired_contrasts":results}
    target = STUDY/"stability/refit.json"
    target.parent.mkdir(parents=True,exist_ok=True)
    frozen(target,(json.dumps(out,indent=2,allow_nan=False)+"\n").encode())
    print(json.dumps(results,indent=2,allow_nan=False))


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        run()
