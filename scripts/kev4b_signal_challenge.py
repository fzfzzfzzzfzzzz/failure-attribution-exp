"""Freeze, blindly predict and evaluate the four-observation challenger test."""
import argparse
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp, softmax

from kev4b_signal_design import DATASETS, OLD, OUT, challenge_plan, dump, frozen, read, rowkey
from choice_response_analysis import digest, winner


L2 = .1
SEED = 20261201
DRAWS = 2000
ROLE = ("A", "X", "other")
FEATURES = [s + "_" + v for s in ("original", "full_mean", "submenu_mean")
            for v in ("log_X_over_A", "log_other_over_A")] + ["X_wins_menu_with_A", "X_beats_A_in_scout"]
NAMES = ("scout", "scout_tri")
PROB_METHODS = ("single", "mean15", *NAMES)
VERS = 1


def json_bytes(value):
    return (json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2) + "\n").encode()


def ordered_probs(view, pool):
    ids = view["order"]
    z = np.asarray(view["logits"], dtype=float)
    if len(set(ids)) != len(ids) or len(ids) != len(z) or not np.isfinite(z).all():
        raise ValueError("Invalid menu scores")
    p = np.full(len(pool), np.nan)
    p[[pool.index(c) for c in ids]] = softmax(z)
    return p


def roles(p, ai, xi, other):
    return np.array([p[ai], p[xi], p[other].sum()])


def representation(b):
    ids = b["pool"]
    full, deletions = b["full"], b["deleted"]
    if (b["condition"] != "full" or b["model"] != "native" or b["base_full"] != 6
            or len(ids) != 5 or len(full) != 15 or len(deletions) != 5 or full[0]["order"] != ids):
        raise ValueError("Expected the frozen five-candidate native design")
    ch = b["challenge"]
    scout = full[:6] + deletions
    plan = dict(full=[m["order"] for m in full], base_full=6, deleted=deletions)
    chosen = challenge_plan(b, plan, {tuple(m["order"]):m for m in scout})
    if (ch["a"],ch["x"],ch["companions"],[m["order"] for m in ch["views"]]) != (
            chosen["a"],chosen["x"],chosen["companions"],chosen["orders"]):
        raise ValueError("Challenger, companions or positions differ from the blind scout rule")
    a,x = ch["a"],ch["x"]
    ai,xi = ids.index(a),ids.index(x)
    other = [i for i in range(len(ids)) if i not in (ai,xi)]
    f = np.stack([ordered_probs(m,ids) for m in full])
    d = np.stack([ordered_probs(m,ids) for m in deletions])
    if not np.isfinite(f).all() or not np.all(np.isfinite(d).sum(axis=0) == 4):
        raise ValueError("Incomplete full or leave-one-out exposures")
    mean_del = np.nanmean(d,axis=0)
    mean_del /= mean_del.sum()
    scout_p = (f[:6].mean(axis=0) + mean_del)/2
    features = []
    for p in (f[0], f[:6].mean(axis=0), mean_del):
        lp = np.log(roles(p,ai,xi,other).clip(min=1.e-300))
        features.extend((lp[1]-lp[0],lp[2]-lp[0]))
    co = [m for m in scout if a in m["order"] and x in m["order"]]
    def ax_margin(m):
        order=m["order"]
        return m["logits"][order.index(x)] - m["logits"][order.index(a)]
    features += [np.mean([winner(m["logits"],m["order"]) == x for m in co]),
                 np.mean([ax_margin(m) > 0 for m in co])]
    margins = [float(ax_margin(m)) for m in ch["views"]]
    signal = all(v > 0 for v in margins)
    return dict(dataset=b["dataset"],qid=b["qid"],group=b["group"],split=b["split"],pool=ids,
                a=a,x=x,ai=ai,xi=xi,other=other,companions=ch["companions"],margins=margins,signal=signal,
                scout_p=scout_p,features=features,single=f[0],mean15=f.mean(axis=0))


def x_matrix(records, method):
    return np.asarray([r["features"] + ([float(r["signal"])] if method == "scout_tri" else [])
                       for r in records],dtype=float)


def fit_model(records, method, keys):
    raw = x_matrix(records,method)
    center,scale = raw.mean(axis=0),raw.std(axis=0)
    scale[scale < 1.e-8] = 1
    x = np.column_stack([np.ones(len(raw)),(raw-center)/scale])
    y = np.array([0 if keys[rowkey(r)] == r["a"] else 1 if keys[rowkey(r)] == r["x"] else 2 for r in records])
    target = np.eye(3)[y]
    def objective(parameters):
        w = parameters.reshape(-1,3)
        logits = x @ w
        nll = (logsumexp(logits,axis=1)-logits[np.arange(len(y)),y]).mean()
        grad = x.T @ (softmax(logits,axis=1)-target)/len(y)
        # Same penalty on each role's coefficients; a lightly regularized intercept
        # also permits finite solutions when a rare target class is absent.
        penalties = np.full(w.shape,L2)
        penalties[0] = 1.e-6
        return nll+(penalties*w*w).sum()/2, (grad+penalties*w).ravel()
    result = minimize(objective,np.zeros(x.shape[1]*3),jac=True,method="L-BFGS-B",
                      options=dict(maxiter=500,ftol=1.e-13))
    if not result.success:
        raise RuntimeError(result.message)
    return dict(center=center.tolist(),scale=scale.tolist(),weights=result.x.reshape(-1,3).tolist(),
                rows=len(y),class_counts=np.bincount(y,minlength=3).tolist())


def predict_one(r, models):
    probs = {m:r[m] for m in ("single","mean15")}
    tail = r["scout_p"][r["other"]]
    tail = tail/tail.sum()
    for m in NAMES:
        model = models[m]
        std = (x_matrix([r],m)[0]-model["center"])/model["scale"]
        role_p = softmax(np.r_[1,std] @ np.array(model["weights"]))
        p = np.empty(5)
        p[r["ai"]],p[r["xi"]] = role_p[0],role_p[1]
        p[r["other"]] = role_p[2]*tail
        if not np.isclose(p.sum(),1) or not (p >= 0).all():
            raise ValueError("Invalid full-pool probabilities")
        probs[m] = p
    chosen = {m:winner(v,r["pool"]) for m,v in probs.items()}
    chosen["direct_4of4"] = r["x"] if r["signal"] else r["a"]
    if chosen["single"] != r["a"]:
        raise ValueError("Original winner lost during alignment")
    return {**{k:r[k] for k in ("dataset","qid","group","split","pool","a","x","companions","margins","signal")},
            "probabilities":{m:p.tolist() for m,p in probs.items()},"prediction":chosen}


def keys_for(path):
    out = {}
    for item in read(path):
        if item["dataset"] not in DATASETS:
            continue
        key = rowkey(item)
        if key in out or len(item["gold"]) != 1:
            raise ValueError("Invalid evaluation identity")
        out[key] = item["gold"][0]
    return out


def load_bundles(path, old):
    rows = sorted(map(representation,read(path)),key=rowkey)
    expected = Counter({(ds,split):n for ds in DATASETS for split,n in (
        (("train",48),("validation",20),("test",48)) if old else (("confirm",64),("reserve",32)))})
    if (Counter((r["dataset"],r["split"]) for r in rows) != expected
            or len({r["group"] for r in rows}) != len(rows) or len({rowkey(r) for r in rows}) != len(rows)):
        raise ValueError("Coverage differs from fixed source groups")
    return rows


def freeze_old(directory):
    path = directory/"old_bundles.jsonl"
    rows = load_bundles(path,True)
    keys = keys_for(OLD/"labels.jsonl")
    if {rowkey(r) for r in rows} != set(keys) or any(keys[rowkey(r)] not in r["pool"] for r in rows):
        raise ValueError("Development labels and bundles disagree")
    fits = {}
    for ds in sorted(DATASETS):
        task = [r for r in rows if r["dataset"] == ds]
        fits[ds] = {m:fit_model(task,m,keys) for m in NAMES}
    manifest = dict(version=VERS,code_sha256=digest(Path(__file__)),bundle_sha256=digest(path),
        labels_sha256=digest(OLD/"labels.jsonl"),training_groups=sorted(r["group"] for r in rows),
        features=FEATURES,tri_increment="one indicator of X > A in all four ordered triads, ties fail",
        tail="remaining three candidates share their role mass in proportion to the half-sum of six full average and five normalized appearance-conditional menu probabilities",
        models=fits,model_spec=dict(role_order=ROLE,L2_slopes=L2,L2_intercepts=1.e-6,
        fitting="question-weighted, within each task, all old source groups", tie="lexicographic original candidate ID"),
        analysis_plan="score 64 confirm and 32 reserve per task separately and combined; stratified paired original-question bootstrap, 2000 draws, seed 20261201. No reselection.")
    frozen(directory/"challenge_frozen.json",json_bytes(manifest))


def blind_predict(directory):
    model_path = directory/"challenge_frozen.json"
    manifest = json.loads(model_path.read_text(encoding="utf8"))
    if manifest["version"] != VERS or manifest["code_sha256"] != digest(Path(__file__)):
        raise ValueError("Implementation differs from frozen study")
    path = directory/"new_bundles.jsonl"
    rows = load_bundles(path,False)
    if {r["group"] for r in rows} & set(manifest["training_groups"]):
        raise ValueError("New source group appears in development set")
    pred = directory/"challenge_blind.jsonl"
    frozen(pred, dump([predict_one(r,manifest["models"][r["dataset"]]) for r in rows]))
    frozen(directory/"challenge_blind_manifest.json",json_bytes(dict(version=VERS,
           model_sha256=digest(model_path),bundles_sha256=digest(path),predictions_sha256=digest(pred),questions=len(rows))))


def sample_draws(records):
    # A source group contributes exactly one item. Preserve dataset and stage counts.
    rng = np.random.default_rng(SEED)
    groups = defaultdict(list)
    for i,r in enumerate(records):
        groups[r["dataset"],r["split"]].append(i)
    return np.column_stack([rng.choice(v,size=(DRAWS,len(v))) for _,v in sorted(groups.items())])


def losses(row, method, y):
    p = np.asarray(row["probabilities"][method])
    j = row["pool"].index(y)
    if y in (row["a"],row["x"]):
        py_role = p[j]
    else:
        py_role = sum(p[i] for i,c in enumerate(row["pool"]) if c not in (row["a"],row["x"]))
    return -np.log(max(p[j],1.e-300)), -np.log(max(py_role,1.e-300))


def interval(delta, draws):
    return np.quantile(delta[draws].mean(axis=1),[.025,.975]).tolist()


def evaluations(records, keys):
    meta, performance = [], []
    contrasts = (("single","scout"),("single","scout_tri"),("single","direct_4of4"),
        ("single","mean15"),("scout","scout_tri"),("mean15","direct_4of4"),
        ("mean15","scout"),("mean15","scout_tri"))
    for ds in [*sorted(DATASETS),"both"]:
        for split in ("confirm","reserve","confirm_and_reserve"):
            selected = [r for r in records if (ds == "both" or r["dataset"] == ds) and
                        (split == "confirm_and_reserve" or r["split"] == split)]
            n = len(selected)
            draws = sample_draws(selected)
            gold = [keys[rowkey(r)] for r in selected]
            for signal in (True, False):
                c = Counter("A" if y==r["a"] else "X" if y==r["x"] else "other"
                            for r,y in zip(selected,gold) if r["signal"] == signal)
                ax = c["A"]+c["X"]
                total = sum(c.values())
                meta.append(dict(dataset=ds,split=split,signal="4/4" if signal else "<4/4",
                    n=total,scheduled=n,gold_A=c["A"],gold_X=c["X"],gold_other=c["other"],gold_A_or_X=ax,
                    p_X_given_A_or_X=c["X"]/ax if ax else None,
                    p_A_given_A_or_X=c["A"]/ax if ax else None,p_X=c["X"]/total if total else None,
                    direct_conditional_accuracy=(c["X"] if signal else c["A"])/ax if ax else None))
            for ref,method in contrasts:
                a = np.array([r["prediction"][ref]==y for r,y in zip(selected,gold)])
                b = np.array([r["prediction"][method]==y for r,y in zip(selected,gold)])
                delta=b.astype(float)-a.astype(float)
                lo,hi = interval(delta,draws)
                rescue,harm = int((~a & b).sum()),int((a & ~b).sum())
                out=dict(dataset=ds,split=split,reference=ref,method=method,n=n,ref_correct=int(a.sum()),
                    correct=int(b.sum()),ref_accuracy=a.mean(),accuracy=b.mean(),rescue=rescue,harm=harm,
                    rescue_rate=rescue/int((~a).sum()) if (~a).sum() else None,
                    harm_rate=harm/int(a.sum()) if a.sum() else None,acc_delta=delta.mean(),acc_ci_lo=lo,acc_ci_hi=hi)
                if method in PROB_METHODS:
                    old=np.array([losses(r,ref,y) for r,y in zip(selected,gold)])
                    new=np.array([losses(r,method,y) for r,y in zip(selected,gold)])
                    for j,name in enumerate(("nll","role_nll")):
                        delta_loss=new[:,j]-old[:,j]
                        low,high=interval(delta_loss,draws)
                        out.update({name:new[:,j].mean(),"reference_"+name:old[:,j].mean(),
                            name+"_delta":delta_loss.mean(),name+"_ci_lo":low,name+"_ci_hi":high})
                performance.append(out)
    return meta, performance


def save_table(path, values):
    with path.open("w", encoding="utf-8-sig",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in values for k in r)))
        writer.writeheader()
        writer.writerows(values)


def assess(directory):
    p=directory/"challenge_blind.jsonl"
    audit=json.loads((directory/"challenge_blind_manifest.json").read_text(encoding="utf8"))
    if (digest(p) != audit["predictions_sha256"] or digest(directory/"challenge_frozen.json") != audit["model_sha256"]
            or digest(directory/"new_bundles.jsonl") != audit["bundles_sha256"]):
        raise ValueError("Blind artifact checksum mismatch")
    records=read(p)
    keys=keys_for(directory/"labels.jsonl")
    if len(keys)!=audit["questions"] or {rowkey(r) for r in records}!=set(keys):
        raise ValueError("Evaluation labels do not match blind predictions")
    rates,metrics=evaluations(records,keys)
    save_table(directory/"challenge_outcomes.csv",rates)
    save_table(directory/"challenge_performance.csv",metrics)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=("fit","predict","evaluate"))
    parser.add_argument("--out",type=Path,default=OUT)
    args=parser.parse_args()
    {"fit":freeze_old,"predict":blind_predict,"evaluate":assess}[args.action](args.out)
