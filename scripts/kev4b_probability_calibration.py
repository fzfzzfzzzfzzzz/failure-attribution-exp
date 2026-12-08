"""Evaluate calibration, risk ranking and the conditional value of probability instability."""
import argparse
from collections import Counter
import csv
import io
import json
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit,softmax,xlogy

from kev4b_probability_design import OUT,dump,frozen,read,rowkey,sha


DIR=OUT/"calibration"
METHODS=("base","support","instability")
NAMES=("original_A_log_odds","top_two_logit_margin","original_entropy","mean_A_probability","A_winner_fraction",
       "A_probability_sd","Jensen_Shannon","winner_vote_entropy")
WIDTH={"base":3,"support":5,"instability":8}
EDGES=np.array([0.,.2,.4,.6,.8,.9,1.])
DRAWS=10000
SEED=20261202
TASKS=("AQuA-RAT","CommonsenseQA")
L2=.1


def jsbytes(x):
    def simple(v):
        if isinstance(v,np.generic):
            return v.item()
        raise TypeError(type(v))
    return (json.dumps(x,ensure_ascii=False,allow_nan=False,indent=2,default=simple)+"\n").encode()


def table(path,records):
    stream=io.StringIO(newline="")
    columns=list(records[0])
    writer=csv.DictWriter(stream,fieldnames=columns,lineterminator="\n")
    writer.writeheader();writer.writerows(records)
    frozen(path,stream.getvalue().encode("utf8"))


def entropy(p):
    return -xlogy(p,p).sum(axis=-1)


def collect(r):
    pool=r["pool"]
    if pool!=list("ABCDE") or len(r["orthogonal"])!=10:
        raise ValueError("Invalid probability assay")
    def logits(v):
        if set(v["order"])!=set(pool) or len(v["display"])!=5 or len(set(v["display"]))!=5:
            raise ValueError("Incomplete five-choice view")
        mapping=dict(zip(v["order"],v["logits"],strict=True))
        return np.array([mapping[i] for i in pool])
    z=logits(r["original"])
    ranks=np.argsort(-z,kind="stable")
    a,b=ranks[:2]
    p=softmax(z)
    zs=np.array([logits(v) for v in r["orthogonal"]])
    views=softmax(zs,axis=1)
    mean=views.mean(axis=0)
    vote=np.bincount(zs.argmax(axis=1),minlength=5)/10
    if (not np.isfinite(views).all() or not np.array_equal(zs[0],z)
            or len({(tuple(v["order"]),tuple(v["display"])) for v in r["orthogonal"]})!=10):
        raise ValueError("Invalid orthogonal views")
    features=[float(np.log(p[a]/max(1-p[a],1e-15))),float(z[a]-z[b]),float(entropy(p)),
              float(mean[a]),float(vote[a]),float(views[:,a].std()),
              float(max(0.,entropy(mean)-entropy(views).mean())),float(entropy(vote))]
    return {**{k:r[k] for k in ("dataset","qid","group","source_split","split","pool")},
            "a":int(a),"b":int(b),"original_p":p.tolist(),"orthogonal_mean_p":mean.tolist(),"features":features}


def load_gold(path):
    rs=read(path)
    ys={rowkey(r):r["gold"][0] for r in rs}
    assert len(ys)==len(rs) and all(len(r["gold"])==1 for r in rs)
    return ys


def fit_model(train,y,method):
    v=np.array([r["features"][:WIDTH[method]] for r in train])
    mu=v.mean(axis=0); sd=v.std(axis=0);sd[sd<1e-8]=1
    x=np.column_stack((np.ones(len(v)),(v-mu)/sd))
    penalty=np.full(x.shape[1],L2);penalty[0]=1e-6
    def objective(w):
        z=x@w
        return np.mean(np.logaddexp(0,z)-y*z)+np.sum(penalty*w*w)/2,x.T@(expit(z)-y)/len(y)+penalty*w
    opt=minimize(objective,np.zeros(x.shape[1]),jac=True,method="L-BFGS-B",options={"maxiter":500,"ftol":1e-13})
    if not opt.success:
        raise RuntimeError(opt.message)
    return dict(mu=mu.tolist(),sd=sd.tolist(),coef=opt.x.tolist())


def plan():
    DIR.mkdir(parents=True,exist_ok=True)
    frozen(DIR/"plan.json",jsbytes(dict(source_sha256=sha(Path(__file__)),features=NAMES,model_widths=WIDTH,L2=L2,
           target="original semantic top1 wrong",selection="Keep floor(75% of questions) with lowest predicted original-answer risk. Stable qid breaks ties; coverage selection is within the reported evaluation cohort, without gold.",
           reliability_bins=EDGES.tolist(),shift="strictly increased, decreased or tied 10-view mean versus original for ranks 1 and 2, also within original probability bins",
           interval="10000 resamples of individual questions stratified by the fixed panel, models fixed. Recompute the selective top-k and AUROC on each bootstrap sample. Candidate rows are weighted equally within a question.",
           cohorts="128 fresh main per task; report comparable confirm and reserve separately and combined. Hold out the 22 AQuA official test items as a separate transport check.")))


def fit():
    if json.loads((DIR/"plan.json").read_text())["source_sha256"]!=sha(Path(__file__)):
        raise ValueError("Calibration plan changed")
    f=OUT/"old_bundles.jsonl";rows=list(map(collect,read(f)))
    keys=load_gold(OUT/"old_labels.jsonl")
    assert len({r["group"] for r in rows})==len(rows)==424 and set(map(rowkey,rows))==set(keys)
    models={}
    for ds in TASKS:
        qs=[r for r in rows if r["dataset"]==ds]
        assert len(qs)==212
        y=np.array([r["pool"][r["a"]]!=keys[rowkey(r)] for r in qs],float)
        models[ds]={m:fit_model(qs,y,m) for m in METHODS}
    frozen(DIR/"frozen.json",jsbytes(dict(models=models,old_bundle_sha256=sha(f),old_labels_sha256=sha(OUT/"old_labels.jsonl"),
            training_groups=[r["group"] for r in rows],plan_sha256=sha(DIR/"plan.json"))))


def predict():
    m=json.loads((DIR/"frozen.json").read_text())
    plan_file=DIR/"plan.json"
    assert m["plan_sha256"]==sha(plan_file) and json.loads(plan_file.read_text())["source_sha256"]==sha(Path(__file__))
    p=OUT/"new_bundles.jsonl"
    rows=sorted(map(collect,read(p)),key=rowkey)
    assert len({r["group"] for r in rows})==len(rows)==278
    assert {r["group"] for r in rows}.isdisjoint(m["training_groups"])
    assert Counter((r["dataset"],r["split"]) for r in rows)=={
            **{(d,s):64 for d in TASKS for s in ("reserve","confirm")},("AQuA-RAT","external"):22}
    for r in rows:
        a=r["a"];risk=dict(raw=1-r["original_p"][a],orthogonal=1-r["orthogonal_mean_p"][a])
        for method,cfg in m["models"][r["dataset"]].items():
            f=(np.array(r["features"][:WIDTH[method]])-cfg["mu"])/cfg["sd"]
            risk[method]=float(expit(np.r_[1.,f]@cfg["coef"]))
        r["risk"]=risk
    dest=DIR/"blind.jsonl"
    frozen(dest,dump(rows))
    frozen(DIR/"blind_manifest.json",jsbytes(dict(rows=len(rows),source_sha256=sha(Path(__file__)),model_sha256=sha(DIR/"frozen.json"),
             input_sha256=sha(p),blind_sha256=sha(dest))))


def ci(x):
    valid=x[np.isfinite(x)]
    return np.quantile(valid,[.025,.975]).tolist() if len(valid) else [None,None]


def resamples(rows):
    n=len(rows);panels=np.array([r["split"] for r in rows]);rng=np.random.default_rng(SEED)
    ix=np.hstack([rng.choice(np.flatnonzero(panels==s),size=(DRAWS,int(sum(panels==s)))) for s in sorted(set(panels))])
    # Keep the first sample equal to the empirical cohort for exact point estimates.
    counts=np.zeros((DRAWS+1,n),int);counts[0]=1
    np.add.at(counts[1:],(np.arange(DRAWS)[:,None],ix),1)
    return counts


def weighted_auc(p,y,weights):
    ix=np.argsort(p,kind="stable")
    starts=np.r_[0,1+np.flatnonzero(np.diff(p[ix])!=0)]
    w=weights[:,ix]
    pos=np.add.reduceat(w*y[ix],starts,axis=1)
    neg=np.add.reduceat(w*(1-y[ix]),starts,axis=1)
    den=pos.sum(axis=1)*neg.sum(axis=1)
    return (pos*(np.cumsum(neg,axis=1)-neg/2)).sum(axis=1)/np.where(den,den,np.nan)


def metrics(p,y,weights):
    p=np.clip(p,1e-15,1-1e-15)
    n=len(y);k=int(n*.75)
    order=np.argsort(p,kind="stable")
    cum=np.minimum(k,np.cumsum(weights[:,order],axis=1))
    picked=np.diff(cum,prepend=0,axis=1)
    nll=-np.log(np.where(y,p,1-p));brier=(p-y)**2
    return dict(NLL=weights@nll/n,Brier=weights@brier/n,AUROC=weighted_auc(p,y,weights),
                accuracy_at_75pct=picked@(1-y[order])/k)


def reliability(prefix,qs,ys):
    reports=[];summary=[]
    target=np.eye(5)[ys]
    a=np.array([r["a"] for r in qs]);ii=np.arange(len(a))
    for name,field in (("original","original_p"),("orthogonal_mean","orthogonal_mean_p")):
        p=np.array([r[field] for r in qs]); top=p.argmax(axis=1)
        for subject,q,y in (("original_winner",p[ii,a],target[ii,a]),("method_winner",p[ii,top],target[ii,top]),
                           ("all_candidates",p.ravel(),target.ravel())):
            bins=np.digitize(q,EDGES[1:-1],right=False)
            ece=0.
            for j in range(len(EDGES)-1):
                mask=bins==j
                if mask.any():
                    confidence=float(q[mask].mean());acc=float(y[mask].mean())
                    ece+=mask.mean()*abs(confidence-acc)
                else:
                    confidence,acc=None,None
                reports.append(dict(**prefix,method=name,subject=subject,lo=EDGES[j],hi=EDGES[j+1],
                                    n=int(mask.sum()),correct=int(y[mask].sum()),mean_p=confidence,empirical_rate=acc))
            summary.append(dict(**prefix,method=name,subject=subject,n=len(q),binned_ECE=float(ece),
                                mean_probability=float(q.mean()),empirical_rate=float(y.mean())))
    return reports,summary


def shifts(prefix,qs,ys):
    records=[]
    for role in ("a","b"):
        index=np.array([r[role] for r in qs]);hit=index==ys
        raw=np.array([r["original_p"][i] for r,i in zip(qs,index)])
        new=np.array([r["orthogonal_mean_p"][i] for r,i in zip(qs,index)])
        bins=np.digitize(raw,EDGES[1:-1])
        for band in [-1,*range(len(EDGES)-1)]:
            for name,side in (("rise",new>raw),("fall",new<raw),("tie",new==raw)):
                m=side if band==-1 else side&(bins==band)
                records.append(dict(**prefix,role=role.upper(),original_p_bin="all" if band==-1 else f"{EDGES[band]}-{EDGES[band+1]}",
                                    direction=name,n=int(m.sum()),correct=int(hit[m].sum()),
                                    rate=float(np.mean(hit[m])) if m.any() else None,
                                    mean_original_p=float(raw[m].mean()) if m.any() else None,
                                    mean_orthogonal_p=float(new[m].mean()) if m.any() else None))
    return records


def evaluate():
    manifest=json.loads((DIR/"blind_manifest.json").read_text())
    assert manifest["source_sha256"]==sha(Path(__file__)) and manifest["blind_sha256"]==sha(DIR/"blind.jsonl")
    assert manifest["model_sha256"]==sha(DIR/"frozen.json")
    rows=read(DIR/"blind.jsonl");gold=load_gold(OUT/"labels.jsonl")
    assert set(map(rowkey,rows))==set(gold)
    all_metrics=[];contrasts=[];bins=[];ece=[];shift_table=[]
    for ds in TASKS:
        stages=("confirm","reserve","main","external") if ds=="AQuA-RAT" else ("confirm","reserve","main")
        for stage in stages:
            qs=[r for r in rows if r["dataset"]==ds and (r["split"] in ("confirm","reserve") if stage=="main" else stage==r["split"])]
            ys=np.array([r["pool"].index(gold[rowkey(r)]) for r in qs])
            error=np.array([r["a"]!=y for r,y in zip(qs,ys)],int)
            w=resamples(qs);n=len(qs);pref=dict(dataset=ds,split=stage);results={}
            for method in ["raw","orthogonal",*METHODS]:
                pred=np.array([r["risk"][method] for r in qs])
                vals=metrics(pred,error,w);results[method]=vals
                for metric,v in vals.items():
                    lo,hi=ci(v[1:])
                    all_metrics.append(dict(**pref,method=method,metric=metric,n=n,estimate=v[0],ci_low=lo,ci_high=hi,
                                            retained=int(n*.75) if metric=="accuracy_at_75pct" else n))
            for ref,method in (("raw","base"),("base","support"),("support","instability"),("base","instability"),("raw","orthogonal")):
                for metric in results[method]:
                    delta=results[method][metric]-results[ref][metric]
                    lo,hi=ci(delta[1:])
                    contrasts.append(dict(**pref,method=method,reference=ref,metric=metric,n=n,
                                          delta=delta[0],ci_low=lo,ci_high=hi))
            report,summ=reliability(pref,qs,ys);bins+=report;ece+=summ
            shift_table+=shifts(pref,qs,ys)
    for name,records in (("metrics",all_metrics),("contrasts",contrasts),("reliability",bins),("calibration_error",ece),("rank_shifts",shift_table)):
        table(DIR/f"{name}.csv",records)
    frozen(DIR/"evaluation.json",jsbytes(dict(assessment_rows=len(rows),labels_sha256=sha(OUT/"labels.jsonl"),
                                blind_sha256=manifest["blind_sha256"],plan_sha256=sha(DIR/"plan.json"))))


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("action",choices=("plan","fit","predict","evaluate"))
    {"plan":plan,"fit":fit,"predict":predict,"evaluate":evaluate}[ap.parse_args().action]()
