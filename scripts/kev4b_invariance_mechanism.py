"""Predefined paired checks of KEV's semantic invariance and risk of an original-answer error."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, logsumexp, softmax
from scipy.stats import rankdata

from kev4b_signal_design import dump, frozen, read, rowkey


BASE = Path(__file__).resolve().parents[1] / "results/kev4b_invariance_20261202"
OUT = BASE / "mechanism"
IDS = "ABCDE"
FAMILIES = {"word": ["word1", "word2", "word3"], "format": ["format1", "format2"],
            "sham": ["sham_pro", "sham_con"], "focus": [f"{sign}_{c}" for sign in ("pro", "con") for c in IDS]}
RISK = {"base": 3, "support": 6, "sensitivity": 9}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(path, value):
    frozen(path, (json.dumps(value, indent=2, allow_nan=False) + "\n").encode())


def logodds(logits):
    return np.array([x - logsumexp(np.delete(logits, i)) for i, x in enumerate(logits)])


def features(q):
    assert q["pool"] == list(IDS)
    z = {k: np.asarray(v["logits"], dtype=float) for k, v in q["views"].items()}
    assert all(np.isfinite(x).all() and x.shape == (5,) for x in z.values())
    p = {k: softmax(x) for k, x in z.items()}
    odds = {k: logodds(x) for k, x in z.items()}
    rank = np.argsort(-z["original"], kind="stable")
    a, b = rank[:2]
    pr = np.array([odds[f"pro_{c}"][i] - odds["sham_pro"][i] for i, c in enumerate(IDS)])
    co = np.array([odds[f"con_{c}"][i] - odds["sham_con"][i] for i, c in enumerate(IDS)])
    fs = {}
    for family, names in FAMILIES.items():
        winners = np.array([np.argmax(z[v]) for v in names])
        fs[family] = {"flips": int(sum(winners != a)), "views": len(names),
                      "abs_probability_shift": float(np.mean([abs(p[v][a] - p["original"][a]) for v in names]))}
    other = [v for v in FAMILIES["focus"] if v[-1] != IDS[a]]
    self_names = [f"pro_{IDS[a]}", f"con_{IDS[a]}"]
    nonself = float(np.mean([p[v][a] for v in other]))
    focus_freq = float(np.mean([np.argmax(z[v]) == a for v in FAMILIES["focus"]]))
    entropy = -float(p["original"] @ np.log(np.maximum(p["original"], 1e-250)))
    risk_vars = [float(odds["original"][a]), float(z["original"][a]-z["original"][b]), entropy,
                 nonself, focus_freq, float(np.mean([p[v][a] for v in FAMILIES["word"]+FAMILIES["format"]])),
                 float(pr[a]-co[a]), float(np.std([p[v][a] for v in FAMILIES["focus"]])),
                 float(np.mean([p[v][a] for v in self_names]))-nonself]
    return {**{k: q[k] for k in ("dataset","qid","split","source_split")}, "original": int(a),
            "rank2": int(b), "raw_p": p["original"].tolist(), "families": fs, "risk_x": risk_vars,
            "pro": pr.tolist(), "con": co.tolist(), "valence": (pr-co).tolist(),
            "named_boost": ((pr+co)/2).tolist()}


def fit_model(x, y):
    center, scale = x.mean(axis=0), x.std(axis=0)
    scale = np.where(scale > 1e-7, scale, 1)
    xx = np.column_stack([np.ones(len(y)), (x-center)/scale])
    def obj(w):
        s = xx@w
        return (np.mean(np.logaddexp(0,s)-y*s)+.05*np.sum(w[1:]**2),
                xx.T@(expit(s)-y)/len(y)+.1*np.r_[0,w[1:]])
    res = minimize(obj, np.zeros(xx.shape[1]), method="L-BFGS-B", jac=True, options={"maxiter":300})
    assert res.success
    return {"center": center.tolist(), "scale": scale.tolist(), "w": res.x.tolist()}


def gold(path):
    return {rowkey(q): IDS.index(q["gold"][0]) for q in read(path)}


def fit():
    old = [features(q) for q in read(BASE / "old_bundles.jsonl")]
    keys = gold(BASE / "old_labels.jsonl")
    fitted = {}
    for ds in sorted({q["dataset"] for q in old}):
        qs = [q for q in old if q["dataset"] == ds]
        x = np.array([q["risk_x"] for q in qs])
        y = np.array([keys[rowkey(q)] != q["original"] for q in qs]).astype(float)
        fitted[ds] = {name:fit_model(x[:,:n],y) for name,n in RISK.items()}
    save(OUT/"fitted.json", fitted)


def predict():
    pars = json.loads((OUT/"fitted.json").read_bytes())
    rows = []
    for row in read(BASE/"new_bundles.jsonl"):
        q = features(row)
        ds = q["dataset"] if q["dataset"] in pars else "AQuA-RAT"
        q["risk"] = {}
        for name, n in RISK.items():
            model = pars[ds][name]
            x = (np.array(q["risk_x"][:n])-model["center"])/model["scale"]
            q["risk"][name] = float(expit(np.r_[1,x] @ model["w"]))
        rows.append(q)
    frozen(OUT/"blind.jsonl", dump(rows))
    save(OUT/"blind_manifest.json", {"sha256": sha(OUT/"blind.jsonl"), "fit":sha(OUT/"fitted.json"), "n":len(rows)})


def ci(v, ix):
    x = np.asarray(v)
    return [float(x.mean()), *np.quantile(x[ix].mean(axis=1), [.025,.975]).tolist()]


def auc(risk, error):
    pos = int(error.sum())
    if pos == 0 or pos == len(error):
        return None
    return float((rankdata(risk)[error].sum()-pos*(pos+1)/2)/(pos*(len(error)-pos)))


def panel(qs, keys):
    n = len(qs)
    y = np.array([keys[rowkey(q)] for q in qs])
    err = np.array([q["original"] for q in qs]) != y
    rank2 = np.array([q["rank2"] for q in qs])
    ix0 = np.arange(n)
    strat = np.array([q["source_split"] if q["dataset"]=="ExactMath5" else q["split"] for q in qs])
    rng = np.random.default_rng(2120307)
    ix = np.hstack([rng.choice(np.flatnonzero(strat==s),size=(10000,sum(strat==s))) for s in sorted(set(strat))])
    result = {"n":n, "original_correct":int(sum(~err)), "perturbations":{}, "risk":{}, "candidate":{}}
    for fam in FAMILIES:
        f = np.array([q["families"][fam]["flips"] for q in qs])
        flagged = f>0
        result["perturbations"][fam] = {"any_change":int(flagged.sum()),
            "errors_changed":int(err[flagged].sum()), "errors_stable":int(err[~flagged].sum()),
            "stable":int((~flagged).sum()), "changed_menus":int(f.sum()), "menus":len(FAMILIES[fam])*n}
    losses = {}
    for key in RISK:
        scores = np.array([q["risk"][key] for q in qs])
        losses[key] = -(err*np.log(np.clip(scores,1e-12,1))+(~err)*np.log(np.clip(1-scores,1e-12,1)))
        result["risk"][key] = {"auc":auc(scores,err), "nll":float(losses[key].mean()),
                               "correct_at_75pct":int(sum(~err[np.argsort(scores,kind="stable")[:3*n//4]]))}
    result["risk"]["support_minus_base_nll"] = ci(losses["support"]-losses["base"],ix)
    result["risk"]["sensitivity_minus_support_nll"] = ci(losses["sensitivity"]-losses["support"],ix)
    for feat in ("pro","con","valence","named_boost"):
        x = np.array([q[feat] for q in qs])
        true = x[ix0,y]
        wrong = (x.sum(axis=1)-true)/4
        runner = x[ix0,rank2]
        pos = runner > 0
        result["candidate"][feat] = {"mean":float(x.mean()), "gold_minus_average_other":ci(true-wrong,ix),
                    "rank2_positive_correct_n":[int(sum((rank2==y)&pos)),int(pos.sum())],
                    "rank2_nonpositive_correct_n":[int(sum((rank2==y)&~pos)),int((~pos).sum())]}
    return result


def evaluate():
    meta=json.loads((OUT/"blind_manifest.json").read_bytes())
    assert meta["sha256"]==sha(OUT/"blind.jsonl")
    keys=gold(BASE/"new_labels.jsonl")
    rows=read(OUT/"blind.jsonl")
    result={}
    for ds in sorted({q["dataset"] for q in rows}):
        qs=[q for q in rows if q["dataset"]==ds]
        result[ds]=panel(qs,keys)
    save(OUT/"summary.json",result)


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("freeze","fit","predict","evaluate"))
    args=parser.parse_args()
    OUT.mkdir(exist_ok=True,parents=True)
    if args.stage=="freeze":
        save(OUT/"plan.json",{"script":sha(Path(__file__)), "risk_feature_blocks":RISK,
              "contrast":"candidate own pro vs unspecified pro; own con vs unspecified con; subtract those for valence and average for naming. Original risk uses baseline log-odds, gap and entropy, then nonself support, win fraction and neutral support, then sensitivity. External inherits fixed AQuA coefficients."})
    else:
        assert sha(Path(__file__))==json.loads((OUT/"plan.json").read_bytes())["script"]
        {"fit":fit,"predict":predict,"evaluate":evaluate}[args.stage]()
