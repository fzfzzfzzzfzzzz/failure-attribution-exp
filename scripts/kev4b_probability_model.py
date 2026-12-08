"""Fit old-only five-way probability readouts; freeze predictions before fresh evaluation."""
import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np
from scipy.optimize import minimize, minimize_scalar
from scipy.special import logsumexp, softmax
from scipy.stats import rankdata

from choice_response_analysis import digest, winner
from kev4b_signal_challenge import json_bytes, keys_for, save_table
from kev4b_signal_design import DATASETS, OLD, dump, frozen, read, rowkey


OUT=OLD.parent/"kev4b_probability_20261202"
L2=.1
SEED=12022026
VIEWS=("original","position5","label5","orth10","perm10")
BASE=["original_log_p","original_rank","original_gap_to_best_other"]
MEAN=["mean_log_p"]
STABILITY=["p_sd","margin_sd","half_mean_abs_diff","js_times_mean_log_p"]
VOTE=["win_fraction"]
FEATURES={"base":BASE}
for arm in ("orth10","perm10"):
    for level,names in (("mean",MEAN),("stability",MEAN+STABILITY),("vote",MEAN+STABILITY+VOTE)):
        FEATURES[f"{arm}_{level}_model"]=BASE+names
MODELS=(*VIEWS,*("temp_"+v for v in VIEWS),*FEATURES)
CONTRASTS=[
    ("original","temp_original"),("temp_original","base"),
    ("position5","temp_position5"),("label5","temp_label5"),
    ("orth10","temp_orth10"),("perm10","temp_perm10"),
    ("position5","label5"),("temp_position5","temp_label5"),
    ("original","position5"),("original","label5"),("original","orth10"),("original","perm10"),
    ("temp_original","temp_position5"),("temp_original","temp_label5"),
    ("temp_original","temp_orth10"),("temp_original","temp_perm10"),
    ("perm10","orth10"),("temp_perm10","temp_orth10"),
    ("orth10_mean_model","orth10_vote_model"),("perm10_mean_model","perm10_vote_model"),
    ("perm10_vote_model","orth10_vote_model"),
    ("temp_perm10","orth10_vote_model"),("temp_orth10","orth10_vote_model"),
    ("temp_perm10","perm10_vote_model"),("original","orth10_vote_model"),("original","perm10_vote_model"),
]
for arm in ("orth10","perm10"):
    CONTRASTS.extend([("base",arm+"_mean_model"),("temp_"+arm,arm+"_mean_model"),
                      (arm+"_mean_model",arm+"_stability_model"),(arm+"_stability_model",arm+"_vote_model")])


def plan(directory):
    dest=directory/"model"
    dest.mkdir(exist_ok=True,parents=True)
    frozen(dest/"plan.json",json_bytes(dict(source_sha256=digest(Path(__file__)),features=FEATURES,
           contrasts=CONTRASTS,temperature="Scalar inverse temperature fit to development NLL using log of the five-way probability vector after any arithmetic aggregation. Positive search range for T: [0.05,20].",
           fit="Per-task candidate-shared listwise softmax, no intercept, within-question centered features standardized by development RMS; mean regularized NLL, fixed L2=.1. Equal influence for each original question.",
           models=list(MODELS),primary="New confirm/reserve and their union. Any external data separately; no tuning on fresh scores. Intervals use 10,000 paired stratified original-question bootstraps. Multiclass Brier=sum over 5 options of squared probability error.",
           hypothesis="Test calibration and reranking from averaged probabilities, then incremental heterogeneity and votes at fixed 10-query budget against identically processed complete-menu reordering controls.")))


def aligned(v,ids):
    z=np.array(v["logits"],float)
    if len(z)!=5 or len(set(v["order"]))!=5 or set(v["order"])!=set(ids) or set(v["display"])!=set(ids) or len(v["display"])!=5 or not np.isfinite(z).all():
        raise ValueError("Invalid complete scored menu")
    scores=dict(zip(v["order"],z))
    return np.array([scores[c] for c in ids])


def gap(z):
    """Score minus strongest alternative for each identity and each menu."""
    return np.stack([z[...,i]-np.max(np.delete(z,i,axis=-1),axis=-1) for i in range(5)],axis=-1)


def summarize(z):
    p=softmax(z,axis=1)
    avg=p.mean(axis=0)
    lp=np.log(avg)
    # H(mean p)-mean H(p), retaining candidate specificity through its interaction.
    js=float((p*np.log(p)).sum(axis=1).mean()-(avg*lp).sum())
    votes=np.zeros_like(p)
    votes[np.arange(len(z)),np.argmax(z,axis=1)]=1
    return {"mean_log_p":lp,"p_sd":p.std(axis=0),"margin_sd":gap(z).std(axis=0),
            "half_mean_abs_diff":abs(p[:5].mean(axis=0)-p[5:].mean(axis=0)),
            "js_times_mean_log_p":js*(lp-lp.mean()),"win_fraction":votes.mean(axis=0)}


def represent(q):
    ids=q["pool"]
    if ids!=list("ABCDE"):
        raise ValueError("Five stable semantic identities in their canonical order are required")
    allv={"position5":q["positions"],"label5":q["labels"],"orth10":q["orthogonal"],"perm10":q["permutations"][:10]}
    if len(q["permutations"])<10:
        raise ValueError("Equal-query control is incomplete")
    for name,views in allv.items():
        if len(views)!=(5 if name in ("position5","label5") else 10):
            raise ValueError("Wrong logical menu count")
        if len({(tuple(v["order"]),tuple(v["display"])) for v in views})!=len(views):
            raise ValueError("Logical budget contains repeated requests")
        for i,v in enumerate(views):
            t=i%5
            rot=ids[t:]+ids[:t]
            if name=="position5":
                expected=(rot,rot)
            elif name=="label5":
                expected=(ids,rot)
            elif name=="orth10":
                b=0 if i<5 else 2
                expected=(rot,[ids[(ids.index(c)+t+b)%5] for c in rot])
            else:
                expected=(v["order"],v["order"])
            if (v["order"],v["display"])!=expected:
                raise ValueError(f"Unexpected {name} order/display mapping")
    z0=aligned(q["original"],ids)
    remembered={}
    for v in [q["original"]]+[v for views in allv.values() for v in views]:
        sig=tuple(v["order"]),tuple(v["display"])
        if remembered.setdefault(sig,v["logits"])!=v["logits"]:
            raise ValueError("Identical scored inputs disagree")
    if any((views[0]["order"],views[0]["display"],views[0]["logits"])!=(ids,ids,q["original"]["logits"]) for views in allv.values()):
        raise ValueError("Every method must include the same original menu")
    z={k:np.stack([aligned(v,ids) for v in vs]) for k,vs in allv.items()}
    direct={"original":softmax(z0),**{k:softmax(v,axis=1).mean(axis=0) for k,v in z.items()}}
    base=dict(zip(BASE,(np.log(direct["original"]),rankdata(-z0,method="average"),gap(z0))))
    feat={"base":base}
    for arm in ("orth10","perm10"):
        feat[arm]=base | summarize(z[arm])
    return dict(**{k:q[k] for k in ("dataset","qid","split","group","pool","source_split")},direct=direct,features=feat)


def matrix(rows,model):
    arm=model.split("_")[0] if model!="base" else model
    x=np.stack([np.column_stack([r["features"][arm][v] for v in FEATURES[model]]) for r in rows])
    # The shared softmax is invariant to a constant offset within each question.
    return x-x.mean(axis=1,keepdims=True)


def fit_listwise(x,y):
    scale=np.sqrt(np.mean(x*x,axis=(0,1)))
    scale[scale<1e-8]=1
    x=x/scale
    n=len(y)
    def objective(w):
        z=x@w
        diff=softmax(z,axis=1)
        diff[np.arange(n),y]-=1.
        return ((logsumexp(z,axis=1)-z[np.arange(n),y]).mean()+L2/2*np.dot(w,w),
                np.einsum("ncf,nc->f",x,diff)/n+L2*w)
    opt=minimize(objective,np.zeros(x.shape[-1]),jac=True,method="L-BFGS-B",options={"ftol":1.e-12,"maxiter":400})
    if not opt.success:
        raise ValueError(opt.message)
    return {"scale":scale.tolist(),"w":opt.x.tolist()}


def fit_temp(ps,y):
    lp=np.log(ps)
    def nll(beta):
        z=beta*lp
        return (logsumexp(z,axis=1)-z[np.arange(len(y)),y]).mean()
    opt=minimize_scalar(nll,method="bounded",bounds=(.05,20.),options={"xatol":1.e-9})
    if not opt.success:
        raise ValueError(opt.message)
    return float(1/opt.x)


def verify(rows,old):
    counts=Counter((r["dataset"],r["split"]) for r in rows)
    if len({r["group"] for r in rows})!=len(rows) or len({rowkey(r) for r in rows})!=len(rows):
        raise ValueError("Repeated source-group or ID")
    if old:
        if Counter(r["dataset"] for r in rows)!={d:212 for d in DATASETS}:
            raise ValueError("Wrong old development set")
    else:
        expected={(d,s):64 for d in DATASETS for s in ("confirm","reserve")}
        expected["AQuA-RAT","external"]=22
        if counts!=expected:
            raise ValueError("Wrong new primary or external evaluation coverage")
        for r in rows:
            source="dev" if r["dataset"]=="CommonsenseQA" else "test" if r["split"]=="external" else "train"
            if r["source_split"]!=source:
                raise ValueError("Unexpected source for the new evaluation panel")


def fit(directory):
    plan(directory)
    dest=directory/"model"
    path=directory/"old_bundles.jsonl"
    rows=list(map(represent,read(path)))
    verify(rows,True)
    goldpath=directory/"old_labels.jsonl"
    keys=keys_for(goldpath)
    if set(keys)!=set(map(rowkey,rows)):
        raise ValueError("Training gold differs from the development manifest")
    fitted={}
    for ds in sorted(DATASETS):
        rs=[r for r in rows if r["dataset"]==ds]
        y=np.array([r["pool"].index(keys[rowkey(r)]) for r in rs])
        temperatures={k:fit_temp(np.stack([r["direct"][k] for r in rs]),y) for k in VIEWS}
        pars={m:fit_listwise(matrix(rs,m),y) for m in FEATURES}
        fitted[ds]=dict(temperatures=temperatures,listwise=pars)
    frozen(dest/"fitted.json",json_bytes(dict(models=fitted,groups=sorted(r["group"] for r in rows),
        plan_sha256=digest(dest/"plan.json"),old_bundles_sha256=digest(path),old_labels_sha256=digest(goldpath))))


def predict(directory):
    dest=directory/"model"
    plan(directory)
    cfg=json.loads((dest/"fitted.json").read_bytes())
    if cfg["plan_sha256"]!=digest(dest/"plan.json"):
        raise ValueError("Fitted probability models and analysis plan disagree")
    p=directory/"new_bundles.jsonl"
    new=list(map(represent,read(p)))
    verify(new,False)
    if set(cfg["groups"])&{r["group"] for r in new}:
        raise ValueError("Development and new groups overlap")
    rows=[]
    for r in new:
        pars=cfg["models"][r["dataset"]]
        pred=dict(r["direct"])
        for name,t in pars["temperatures"].items():
            pred["temp_"+name]=softmax(np.log(pred[name])/t)
        for m,c in pars["listwise"].items():
            pred[m]=softmax((matrix([r],m)[0]/np.asarray(c["scale"]))@np.asarray(c["w"]))
        if set(pred)!=set(MODELS) or any(len(v)!=5 or not np.isclose(v.sum(),1.) or np.min(v)<=0 for v in pred.values()):
            raise ValueError("Invalid five-way probabilities")
        rows.append(dict(**{k:v for k,v in r.items() if k not in ("features","direct")},
                         probabilities={k:v.tolist() for k,v in pred.items()},
                         answers={k:winner(v,r["pool"]) for k,v in pred.items()}))
    path=dest/"blind.jsonl"
    frozen(path,dump(rows))
    frozen(dest/"blind_manifest.json",json_bytes(dict(rows=len(rows),plan_sha256=digest(dest/"plan.json"),
        fitted_sha256=digest(dest/"fitted.json"),bundles_sha256=digest(p),predictions_sha256=digest(path))))


def score(rows,keys,name):
    p=np.stack([r["probabilities"][name] for r in rows])
    y=np.array([r["pool"].index(keys[rowkey(r)]) for r in rows])
    a=np.array([r["pool"].index(r["answers"]["original"]) for r in rows])
    yhat=np.array([r["pool"].index(r["answers"][name]) for r in rows])
    n=np.arange(len(y))
    pa=np.clip(p[n,a],1.e-15,1-1.e-15)
    return dict(nll=-np.log(p[n,y]),brier=np.square(p-np.eye(5)[y]).sum(axis=1),
        accuracy=(yhat==y).astype(float),original_error_nll=-np.log(np.where(y!=a,1-pa,pa)),
        gold_probability=p[n,y],confidence=p[n,yhat])


def evaluate(directory):
    dest=directory/"model"
    proof=json.loads((dest/"blind_manifest.json").read_bytes())
    for name,path in (("predictions_sha256",dest/"blind.jsonl"),("plan_sha256",dest/"plan.json"),
                      ("fitted_sha256",dest/"fitted.json"),("bundles_sha256",directory/"new_bundles.jsonl")):
        if proof[name]!=digest(path):
            raise ValueError("Evidence changed since prediction freeze")
    rows=read(dest/"blind.jsonl")
    path=directory/"labels.jsonl"
    keys=keys_for(path)
    if set(keys)!=set(map(rowkey,rows)):
        raise ValueError("Evaluation gold differs from blind items")
    metrics,paired=[],[]
    for ds in sorted(DATASETS):
        subset=[r for r in rows if r["dataset"]==ds]
        selections={s:[r for r in subset if r["split"]==s] for s in sorted({r["split"] for r in subset})}
        selections["primary"]=[r for r in subset if r["split"] in ("confirm","reserve")]
        for split,rs in selections.items():
            rng=np.random.default_rng(SEED)
            cells=[[i for i,r in enumerate(rs) if r["split"]==s] for s in sorted({r["split"] for r in rs})]
            ix=np.hstack([rng.choice(c,size=(10000,len(c))) for c in cells])
            losses={m:score(rs,keys,m) for m in MODELS}
            orig=losses["original"]["accuracy"].astype(bool)
            for m,loss in losses.items():
                correct=loss["accuracy"].astype(bool)
                metrics.append(dict(dataset=ds,split=split,n=len(rs),method=m,correct=int(sum(correct)),rescue=int(sum(~orig&correct)),
                    harm=int(sum(orig&~correct)),**{k:float(v.mean()) for k,v in loss.items()}))
            for ref,m in CONTRASTS:
                base=losses[ref]["accuracy"].astype(bool)
                current=losses[m]["accuracy"].astype(bool)
                entry=dict(dataset=ds,split=split,n=len(rs),reference=ref,method=m,rescue=int(sum(~base&current)),harm=int(sum(base&~current)))
                for k in ("nll","brier","accuracy","original_error_nll"):
                    dv=losses[m][k]-losses[ref][k]
                    ci=np.quantile(dv[ix].mean(axis=1),[.025,.975])
                    entry.update({k+"_delta":float(dv.mean()),k+"_lo":float(ci[0]),k+"_hi":float(ci[1])})
                paired.append(entry)
    save_table(dest/"metrics.csv",metrics)
    save_table(dest/"paired.csv",paired)
    frozen(dest/"evaluation.json",json_bytes(dict(blind_sha256=proof["predictions_sha256"],labels_sha256=digest(path),
            metrics_sha256=digest(dest/"metrics.csv"),paired_sha256=digest(dest/"paired.csv"))))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command",choices=("plan","fit","predict","evaluate"))
    parser.add_argument("--out",type=Path,default=OUT)
    args=parser.parse_args()
    {"plan":plan,"fit":fit,"predict":predict,"evaluate":evaluate}[args.command](args.out)
