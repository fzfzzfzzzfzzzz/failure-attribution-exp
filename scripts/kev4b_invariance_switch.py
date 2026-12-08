"""Freeze and test a historical-fit two-candidate switch when an invariant-view consensus dissents."""
import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np
from scipy.optimize import minimize, minimize_scalar
from scipy.special import expit, logsumexp, softmax

from kev4b_signal_design import dump, frozen, read, rowkey, signature
from kev4b_three_design import sha


ROOT = Path(__file__).resolve().parents[1] / "results/kev4b_invariance_20261202"
OUT = ROOT / "switch"
IDS = list("ABCDE")
ROUTES = ("nonself", "neutral")
TASKS = ("AQuA-RAT", "CommonsenseQA")
METHODS = ("original", "direct", "raw_gate", "features_gate")
L2 = .25
PAIR_FEATURES = ["original_logit_gap", "nonself_logmean_gap", "neutral_logmean_gap",
                 "own_pro_logodds_shift_difference", "own_con_logodds_shift_difference",
                 "jointly_unmentioned_win_fraction", "neutral_win_fraction"]


def save(path, obj):
    frozen(path, (json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode())


def protocol():
    return dict(
        scope="Secondary predeclared switch rule. Five options fixed. Only historical official keys train gates. ExactMath5 uses the AQuA task's frozen models and selected proposing route.",
        routes=ROUTES, features=PAIR_FEATURES,
        challenger="Choose strongest non-original candidate from public normalized mean support over its eight other-mentioned probes, or the five neutral wording/format probes. Act only when the overall consensus's top choice differs from original A; ties break by semantic ID.",
        fit="Original temperature fit on historical question-level five-way NLL. Fit each pairwise ridge logistic gate to gold A versus gold challenger C using histories where one is correct. Each eligible question weight 1; each consensus/original agreement question weight .25 when fitting, to borrow strength. Covariates historical weighted mean/SD. Fixed coefficient penalty 0.25, intercept penalty 0.01; no threshold tuning; switch when probability > .5. Without authorization to switch retain A.",
        output="Pair logistic estimates P(C|gold is A or C). Retain temperature-calibrated original mass p(A)+p(C) to also report unconditional A/C/other probabilities and ternary NLL. Ternary probabilities are scored separately against all possible outcomes. The constrained decision always returns A or C.",
        direct="When eligible always switch to C. Unconditional comparator's conditional probabilities are implied by the two consensus supports. Raw-only gate uses the same proposed C and eligibility, fitting only the original logit gap.",
        selector="Within each task select one of the two challenger routes by feature-gate historical 5-fold OOF final accuracy, then ternary NLL then fixed order. Refit on all 212 historical task questions. Five balanced hash-ordered folds by original question group. Every selected-route evaluation contrast keeps A and C identical across models.",
        contrasts=["features_gate versus original", "features_gate versus raw_gate", "features_gate versus direct", "direct versus original", "raw_gate versus original"],
        uncertainty="10,000 paired original-question percentile bootstrap draws. Stratify natural by fixed confirm/reserve, ExactMath by family and wave where reported together. Intervals are pointwise. Report all rescues, harms and changes between wrong choices.",
        code_sha256=sha(Path(__file__)))


def represent(row):
    assert row["pool"] == IDS
    def get(name):
        view = row["views"][name]
        if isinstance(view, dict):
            assert view.get("order", IDS) == IDS and view.get("display", IDS) == IDS
            view = view["logits"]
        raw = np.asarray(view, dtype=float)
        assert raw.shape == (5,) and np.isfinite(raw).all()
        return raw
    z = get("original")
    a = int(np.argmax(z))
    neutrals = np.stack([get(k) for k in ("word1", "word2", "word3", "format1", "format2")])
    targeted = np.stack([[get(mode + "_" + c) for c in IDS] for mode in ("pro", "con")])
    probs = softmax(targeted, axis=2)
    neutral_mean = softmax(neutrals, axis=1).mean(axis=0)
    others = np.array([probs[:, np.arange(5) != k, k].mean() for k in range(5)])
    others /= others.sum()
    # Each shift compares the same candidate's log odds when it alone is named vs. four other names.
    odds = np.stack([targeted[:,:,i] - logsumexp(np.delete(targeted, i, axis=2), axis=2) for i in range(5)], axis=-1)
    own_shift = np.stack([odds[:, k, k] - odds[:, np.arange(5) != k, k].mean(axis=1) for k in range(5)], axis=1)
    routes = {}
    for mode, support in (("nonself", others), ("neutral", neutral_mean)):
        c = min((i for i in range(5) if i != a), key=lambda i: (-support[i], i))
        third = np.array([i for i in range(5) if i not in (c, a)])
        diff = lambda p: float(np.log(p[c]) - np.log(p[a]))
        routes[mode] = dict(c=c, eligible=int(np.argmax(support)) == c, support_gap=diff(support),
                    x=np.array([z[c]-z[a], diff(others), diff(neutral_mean), *(own_shift[:,c]-own_shift[:,a]),
                               (targeted[:,third,c] > targeted[:,third,a]).mean(),
                               (neutrals[:,c] > neutrals[:,a]).mean()]))
    return {k:row[k] for k in ("dataset", "qid", "group", "split")} | {"a":a, "z":z, "routes":routes}


def gold_map(path):
    qs = read(path)
    answer = {rowkey(q):IDS.index(q["gold"][0]) for q in qs}
    assert len(answer) == len(qs) and all(len(q["gold"]) == 1 for q in qs)
    return answer


def temperature(rows, keys):
    z = np.stack([q["z"] for q in rows])
    y = np.array([keys[rowkey(q)] for q in rows])
    def loss(logt):
        s = z / np.exp(logt)
        return np.mean(logsumexp(s,axis=1) - s[np.arange(len(y)),y])
    result = minimize_scalar(loss, method="bounded", bounds=(-3.,3.))
    assert result.success
    return float(np.exp(result.x))


def logistic(rows, keys, route, width):
    xs, ys, ws = [], [], []
    for q in rows:
        r, key = q["routes"][route], keys[rowkey(q)]
        if key not in (q["a"], r["c"]):
            continue
        xs.append(r["x"][:width])
        ys.append(key == r["c"])
        ws.append(1. if r["eligible"] else .25)
    x, y, sample_weights = np.asarray(xs), np.asarray(ys,dtype=float), np.asarray(ws)
    assert len(y) > 0
    weights = sample_weights / sample_weights.sum()
    center = np.average(x,axis=0,weights=weights)
    scale = np.sqrt(np.average((x-center)**2,axis=0,weights=weights))
    scale = np.where(scale > 1e-8, scale, 1.)
    x = (x-center) / scale
    def loss(w):
        logits = x @ w[1:] + w[0]
        resid = weights * (expit(logits) - y)
        val = weights @ (np.logaddexp(0,logits)-y*logits) + .5*L2*(w[1:]@w[1:]) + .005*w[0]**2
        return val, np.r_[resid.sum()+.01*w[0], x.T@resid+L2*w[1:]]
    res = minimize(loss, np.zeros(width+1), jac=True, method="BFGS", tol=1e-7)
    assert res.success or np.max(np.abs(res.jac)) < 1e-6
    return dict(w=res.x.tolist(), center=center.tolist(), scale=scale.tolist(), n=len(y),
                eligible_count=int(sum(sample_weights==1)), n_challenger=int(y.sum()))


def fit(rows, keys, route):
    return {"temperature":temperature(rows,keys),"raw_gate":logistic(rows,keys,route,1),
            "features_gate":logistic(rows,keys,route,len(PAIR_FEATURES))}


def predict(q, route, params):
    r, a = q["routes"][route], q["a"]
    c = r["c"]
    p = softmax(q["z"] / params["temperature"])
    mass = p[a] + p[c]
    other_mass = float(sum(p[i] for i in range(5) if i not in (a,c)))
    original_condition = p[c] / mass
    methods = {}
    for name in METHODS:
        take = False
        cond = original_condition
        if r["eligible"] and name != "original":
            if name == "direct":
                cond = expit(r["support_gap"])
                take = True
            else:
                model = params[name]
                w = np.asarray(model["w"])
                xx = (r["x"][:len(w)-1] - model["center"]) / model["scale"]
                cond = expit(w[0] + xx @ w[1:])
                take = cond > .5
        prob = [float((1.-cond)*mass),float(cond*mass),other_mass]
        assert np.isclose(sum(prob),1)
        methods[name] = dict(action=int(c if take else a), conditional_c=float(cond), class_probs=prob)
    return {k:q[k] for k in ("dataset","qid","group","split")} | dict(a=a,c=c,route=route,eligible=bool(r["eligible"]),methods=methods)


def score_rows(rows, keys):
    y = np.array([keys[rowkey(q)] for q in rows])
    a = np.array([q["a"] for q in rows])
    c = np.array([q["c"] for q in rows])
    g = np.where(y==a,0,np.where(y==c,1,2))
    v = {}
    for method in METHODS:
        action = np.array([q["methods"][method]["action"] for q in rows])
        ps = np.stack([q["methods"][method]["class_probs"] for q in rows])
        v[method] = dict(actions=action, hit=(action==y).astype(int),
                         nll=-np.log(np.maximum(ps[np.arange(len(rows)),g],1e-300)),
                         brier=((ps - np.eye(3)[g])**2).sum(axis=1))
    return v


def train():
    data = [represent(q) for q in read(ROOT / "old_bundles.jsonl")]
    keys = gold_map(ROOT / "old_labels.jsonl")
    assert len(data) == len(keys) == 424
    fitted, oof = {}, {}
    for ds in TASKS:
        qs = sorted((q for q in data if q["dataset"]==ds), key=lambda q: signature("kev4b-pair-switch-v1",q["group"]))
        assert len(qs) == len({q["group"] for q in qs}) == 212
        full = {}
        summary = {}
        for route in ROUTES:
            forecasts = []
            for fid in range(5):
                training = [q for i,q in enumerate(qs) if i % 5 != fid]
                pars = fit(training,keys,route)
                forecasts.extend(predict(q,route,pars) for q in qs[fid::5])
            scores = score_rows(forecasts, keys)
            summary[route] = {m:{"correct":int(s["hit"].sum()), "nll":float(s["nll"].mean())} for m,s in scores.items()}
            summary[route]["eligible_questions"] = sum(q["eligible"] for q in forecasts)
            full[route] = fit(qs,keys,route)
        winner = min(ROUTES, key=lambda r:(-summary[r]["features_gate"]["correct"],summary[r]["features_gate"]["nll"],ROUTES.index(r)))
        fitted[ds] = {"route":winner, "params":full}
        oof[ds] = {"selected":winner,"routes":summary}
    save(OUT/"fit.json",fitted)
    save(OUT/"development_oof.json",oof)


def blind():
    models = json.loads((OUT/"fit.json").read_bytes())
    all_rows = []
    for row in read(ROOT/"new_bundles.jsonl"):
        task = "AQuA-RAT" if row["dataset"] == "ExactMath5" else row["dataset"]
        pars = models[task]
        route = pars["route"]
        q = represent(row)
        all_rows.append(predict(q,route,pars["params"][route]))
    assert len({rowkey(q) for q in all_rows}) == len(all_rows) == 1040
    frozen(OUT/"blind.jsonl",dump(all_rows))
    save(OUT/"blind_manifest.json",dict(n=len(all_rows), predictions_sha256=sha(OUT/"blind.jsonl"),
                 fit_sha256=sha(OUT/"fit.json"), plan_sha256=sha(OUT/"plan.json"), bundles_sha256=sha(ROOT/"new_bundles.jsonl")))


def summarize(rows, keys):
    vals = score_rows(rows,keys)
    original = vals["original"]["hit"]
    idxs = np.arange(len(rows))
    blocks = [q["qid"].rsplit("-",1)[0] if q["dataset"]=="ExactMath5" else q["split"] for q in rows]
    strata = [idxs[np.array(blocks)==s] for s in sorted(set(blocks))]
    rng = np.random.default_rng(12022026)
    samples = np.hstack([rng.choice(s,size=(10000,len(s))) for s in strata])
    eligible = np.array([q["eligible"] for q in rows])
    gold = np.array([keys[rowkey(q)] for q in rows]); a = np.array([q["a"] for q in rows]); c=np.array([q["c"] for q in rows])
    among = eligible & ((gold==a)|(gold==c))
    report = dict(n=len(rows), eligible=int(eligible.sum()), eligible_gold_original=int(sum(eligible & (gold==a))),
                  eligible_gold_challenger=int(sum(eligible & (gold==c))), eligible_gold_neither=int(sum(eligible & (gold!=a)&(gold!=c))),
                  methods={},contrasts={})
    for m,s in vals.items():
        cond = np.array([q["methods"][m]["conditional_c"] for q in rows])
        equal = s["actions"] == vals["original"]["actions"]
        conditional_nll = None
        if among.any():
            actual_prob = np.where(gold==c,cond,1-cond)
            conditional_nll = float(-np.log(np.maximum(actual_prob[among],1e-300)).mean())
        report["methods"][m] = dict(correct=int(s["hit"].sum()), switches=int((~equal).sum()),
                            rescued=int(sum(s["hit"]>original)), harmed=int(sum(s["hit"]<original)),
                            wrong_to_wrong=int(sum((~equal)&(s["hit"]==0)&(original==0))),
                            nll=float(s["nll"].mean()), brier=float(s["brier"].mean()), eligible_conditional_nll=conditional_nll)
    for m,base in (("features_gate","original"),("features_gate","raw_gate"),("features_gate","direct"),
                   ("direct","original"),("raw_gate","original")):
        contrasts={}
        for metric in ("hit","nll","brier"):
            delta = vals[m][metric] - vals[base][metric]
            contrasts[metric] = [float(delta.mean()), *np.quantile(delta[samples].mean(axis=1),[.025,.975]).tolist()]
        report["contrasts"][m+" minus "+base] = contrasts
    return report


def evaluate():
    man = json.loads((OUT/"blind_manifest.json").read_bytes())
    assert man["predictions_sha256"] == sha(OUT/"blind.jsonl")
    qs = read(OUT/"blind.jsonl")
    keys = gold_map(ROOT/"new_labels.jsonl")
    assert len(qs)==len(keys)==1040
    report = {}
    for ds in (*TASKS, "ExactMath5"):
        subset = [q for q in qs if q["dataset"]==ds]
        panels = {"main":subset}
        if ds == "ExactMath5":
            for wave in ("one", "two"):
                panels[wave]=[q for q in subset if q["qid"].split("-")[1]==wave]
        else:
            for split in ("confirm","reserve"):
                panels[split]=[q for q in subset if q["split"]==split]
        report[ds] = {s:summarize(items,keys) for s,items in panels.items()}
    save(OUT/"summary.json",report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=("plan","fit","predict","score"))
    a=parser.parse_args()
    OUT.mkdir(exist_ok=True)
    if a.action=="plan":
        save(OUT/"plan.json",protocol())
    else:
        assert json.loads((OUT/"plan.json").read_bytes())["code_sha256"]==sha(Path(__file__))
        {"fit":train,"predict":blind,"score":evaluate}[a.action]()
