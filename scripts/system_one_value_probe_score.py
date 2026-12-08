"""Train template-held-out numerical probes and evaluate paired utterances without menu or answer inputs."""
import argparse
from collections import Counter, defaultdict
import hashlib
import io
import json
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits
import torch

from system_one_partial_prefix_score import ROOT, csv_bytes, frozen, json_bytes, rows, sha


BASE = ROOT/"results/system_one_value_probe_20261203"
REPS = ("last24","last16","mean24","mean16","mean0")
MODALITIES = ("direct","derived")
LABELS = ("true","shuffle101","shuffle211","shuffle307")
LAMBDAS = (1., .1, .01, .001)  # Largest first for deterministic tie-breaking.
BOOT = 10000
BOOT_SEED = 20261203


def prepare(labels,features):
    ids = [r["opaque_id"] for r in labels]
    assert len(ids)==len(set(ids)) and set(ids)==set(features)
    for r in labels:
        assert r["modality"] in MODALITIES and r["split"] in {"train","dev","anchor","transfer"}
        assert np.isfinite(r["value"]) and np.isclose(r["value"],r["value_num"]/r["value_den"],rtol=0,atol=1e-12)
    lookup={r["opaque_id"]:i for i,r in enumerate(labels)}
    x={}
    for rep in REPS:
        arr=torch.stack([features[k][rep] for k in ids])
        assert arr.shape==(len(ids),2560) and torch.isfinite(arr).all()
        assert arr.dtype==(torch.bfloat16 if rep.startswith("last") else torch.float32)
        # Store the original BF16/FP32 exactly as float32; normalize in float64 within each slice.
        x[rep]=arr.float().numpy()
    return lookup,x


def normalize(x):
    x=np.asarray(x,dtype=np.float64)
    rms=np.sqrt(np.square(x).mean(axis=1,keepdims=True))
    assert np.all(rms>0)
    return x/rms


def label_table(quantity,training):
    grouped={m:sorted([r for r in training if r["modality"]==m],key=lambda r:r["pair_id"]) for m in MODALITIES}
    left,right=(grouped[m] for m in MODALITIES)
    for a,b in zip(left,right,strict=True):
        assert all(a[k]==b[k] for k in ("quantity","template_id","pair_id","value"))
    assert len({r["pair_id"] for r in left})==len(left)
    template=np.array([r["template_id"] for r in left])
    support=sorted({float(r["value"]) for r in left})
    templates=sorted(set(template))
    assert len(templates)==2 and len(support)==6
    y=np.tile([r["value"] for r in left],(len(LABELS),1)).T.astype(np.float64)
    labels=[]
    for t in templates:
        ids=np.flatnonzero(template==t)
        assert Counter(y[ids,0])=={v:5 for v in support}
        for j,name in enumerate(LABELS[1:],1):
            identity=json.dumps([quantity,t,name],ensure_ascii=False,separators=(",",":")).encode()
            seed=int.from_bytes(hashlib.sha256(identity).digest()[:8],"big")
            rng=np.random.default_rng(seed)
            y[ids,j]=y[rng.permutation(ids),0]
            assert Counter(y[ids,j])==Counter(y[ids,0])
    for row,v in zip(left,y,strict=True):
        labels.append(dict(quantity=quantity,template_id=row["template_id"],pair_id=row["pair_id"],
                           **{name:float(n) for name,n in zip(LABELS,v,strict=True)}))
    return grouped,template,np.array(support),y,labels


def centered(train_x,query_x):
    avg=train_x.mean(axis=0)
    a=train_x-avg
    gram=a@a.T/a.shape[1]
    query=(query_x-avg)@a.T/a.shape[1]
    return a,avg,gram,query


def solve(gram,z,penalty):
    return np.linalg.solve(gram+penalty*np.eye(len(gram)),z)


def fit_probes(x,y,templates):
    """Only training observations and their assigned labels can reach fit and selection."""
    score=np.zeros((len(LAMBDAS),len(LABELS)))
    for t in sorted(set(templates)):
        val=templates==t
        _,_,gram,kernel=centered(x[~val],x[val])
        yfit=y[~val]
        mu,sigma=yfit.mean(axis=0),yfit.std(axis=0)
        z=(yfit-mu)/sigma
        for i,penalty in enumerate(LAMBDAS):
            estimate=kernel@solve(gram,z,penalty)*sigma+mu
            score[i]+=np.abs(estimate-y[val]).sum(axis=0)/sigma
    score/=len(x)
    which=np.argmax(np.isclose(score,score.min(axis=0),rtol=0,atol=1e-12),axis=0)
    a,avg,gram,_=centered(x,x)
    mu,sigma=y.mean(axis=0),y.std(axis=0)
    z=(y-mu)/sigma
    dual=np.column_stack([solve(gram,z[:,j],LAMBDAS[i]) for j,i in enumerate(which)])
    weights=(a.T@dual/x.shape[1])*sigma
    intercept=mu-avg@weights
    # Fit serialization is in original value units on per-row RMS-normalized features.
    assert np.allclose(x@weights+intercept,gram@dual*sigma+mu,atol=1e-9)
    return weights,intercept,score,which


def closest(v,support):
    # All supports are increasing. At an exact tie take the smaller legal value.
    dist=np.abs(v[...,None]-support)
    return support[dist.argmin(axis=-1)]


def run(labels,features):
    lookup,reps=prepare(labels,features)
    assignments,metadata,predictions=[],[],[]
    weights={}
    for quantity in sorted({r["quantity"] for r in labels}):
        group=[r for r in labels if r["quantity"]==quantity]
        tr=[r for r in group if r["split"]=="train"]
        ev=sorted([r for r in group if r["split"]!="train"],key=lambda r:r["opaque_id"])
        grouped,templates,support,y,assigned=label_table(quantity,tr)
        assignments.extend(assigned)
        true_center,true_sd=y[:,0].mean(),y[:,0].std()
        assert {r["template_id"] for r in tr}.isdisjoint(r["template_id"] for r in ev)
        assert set(r["pair_id"] for r in tr).isdisjoint(r["pair_id"] for r in ev)
        for m in MODALITIES:
            dev=[r for r in ev if r["split"]=="dev" and r["modality"]==m]
            template_ids={r["template_id"] for r in dev}
            assert len(template_ids)==2 and all(Counter(r["value"] for r in dev if r["template_id"]==t)=={v:2 for v in support} for t in template_ids)
        val=np.asarray([r["value"] for r in ev],dtype=np.float64)
        assert set(val)<=set(support)
        ix_test=[lookup[r["opaque_id"]] for r in ev]
        for rep,all_x in reps.items():
            test_x=normalize(all_x[ix_test])
            for m in MODALITIES:
                train_ids=[r["opaque_id"] for r in grouped[m]]
                train_x=normalize(all_x[[lookup[i] for i in train_ids]])
                coef,intercept,cv,chosen=fit_probes(train_x,y,templates)
                model_id=f"model_{len(metadata):04d}"
                weights[model_id+"_weights"]=coef
                weights[model_id+"_intercepts"]=intercept
                in_sample=train_x@coef+intercept
                metadata.append(dict(model_id=model_id,quantity=quantity,train_modality=m,representation=rep,
                    support=support.tolist(),y_train_mean=float(true_center),y_train_sd=float(true_sd),
                    training_ids=train_ids,labels=list(LABELS),lambda_grid=list(LAMBDAS),
                    selected_lambda={name:LAMBDAS[i] for name,i in zip(LABELS,chosen,strict=True)},
                    loto_normalized_mae={name:cv[:,i].tolist() for i,name in enumerate(LABELS)},
                    training_mae=np.abs(in_sample-y).mean(axis=0).tolist(),
                    training_hit_rate=(closest(in_sample,support)==y).mean(axis=0).tolist()))
                estimates=np.column_stack([test_x@coef+intercept,np.full(len(test_x),true_center)])
                ds=closest(estimates,support)
                for idx,(r,guesses,legal) in enumerate(zip(ev,estimates,ds,strict=True)):
                    values={}
                    for name,n,d in zip((*LABELS,"constant"),guesses,legal,strict=True):
                        values[name]=dict(continuous=float(n),decoded=float(d),hit=bool(d==val[idx]),
                                          mae=float(abs(n-val[idx])),normalized_mae=float(abs(n-val[idx])/true_sd))
                    items={k:r[k] for k in ("opaque_id","pair_id","quantity","template_id","split","modality","value","unit")}
                    predictions.append(dict(**items,train_modality=m,representation=rep,model_id=model_id,outputs=values))
    return assignments,metadata,weights,predictions


def bootstrap_indices(rows,include_quantity=False):
    rng=np.random.default_rng(BOOT_SEED)
    bins=defaultdict(list)
    for i,r in enumerate(rows):
        bins[(r["quantity"] if include_quantity else "",r["template_id"])].append(i)
    return np.concatenate([rng.choice(ids,(BOOT,len(ids))) for _,ids in sorted(bins.items())],axis=1)


def value_matrix(data,method):
    def get(row):
        points=[row["outputs"][n] for n in LABELS[1:]] if method=="shuffle_mean" else [row["outputs"][method]]
        return np.mean([[p["hit"],p["mae"],p["normalized_mae"]] for p in points],axis=0)
    return np.array([get(row) for row in data])


def metric_stats(data,meta):
    assert len({r["pair_id"] for r in data})==len(data)
    idx=bootstrap_indices(data,meta["quantity"]=="ALL")
    fields=("hit","mae","normalized_mae")
    summaries,contrasts=[],[]
    matrices={m:value_matrix(data,m) for m in (*LABELS,"shuffle_mean","constant")}
    for name,v in matrices.items():
        mean=v.mean(axis=0)
        summaries.append(dict(**meta,n=len(v),probe=name,**dict(zip(fields,mean,strict=True))))
    for other in ("shuffle_mean","constant"):
        # Positive always means a gain for the trained true-label probe.
        delta=(matrices["true"]-matrices[other])*[1,-1,-1]
        lo,hi=np.quantile(delta[idx].mean(axis=1),[.025,.975],axis=0)
        for j,field in enumerate(fields):
            if field=="mae" and meta["quantity"]=="ALL":
                continue
            contrasts.append(dict(**meta,n=len(data),control=other,metric=field,advantage=float(delta[:,j].mean()),
                                  ci_low=float(lo[j]),ci_high=float(hi[j])))
    return summaries,contrasts


def summarize(predictions):
    grouped=defaultdict(list)
    for r in predictions:
        group=(r["quantity"],r["representation"],r["train_modality"],r["modality"],r["split"])
        grouped[group].append(r)
    summaries,contrasts,stability=[],[],[]
    for (q,rep,train,test,split),data in sorted(grouped.items()):
        data=sorted(data,key=lambda r:r["pair_id"])
        meta=dict(quantity=q,representation=rep,train_modality=train,eval_modality=test,split=split)
        subsets=[("all",data)]+[(t,[r for r in data if r["template_id"]==t]) for t in sorted({r["template_id"] for r in data})]
        strict=[]
        criterion=None
        for t,sub in subsets:
            a,b=metric_stats(sub,dict(**meta,template=t))
            summaries.extend(a); contrasts.extend(b)
            av={r["probe"]:r for r in a}
            if t=="all":
                lower=next(r["ci_low"] for r in b if r["control"]=="shuffle_mean" and r["metric"]=="mae")
                criterion=dict(exact_hit=float(av["true"]["hit"]),continuous_mae_gain_ci_low=lower)
            else:
                strict.append(av["true"]["hit"]>av["constant"]["hit"])
        if split=="dev":
            success=criterion["exact_hit"]>=.5 and all(strict) and criterion["continuous_mae_gain_ci_low"]>0
            stability.append(dict(**meta,**criterion,all_templates_above_constant=all(strict),
                                  stable=success,primary=rep=="last24" and train==test))
    # The combined table only compares quantities after normalizing errors to the training SD.
    macro=defaultdict(list)
    for r in predictions:
        if r["split"] in ("dev","transfer"):
            macro[r["representation"],r["train_modality"],r["modality"],r["split"]].append(r)
    for (rep,train,test,split),data in sorted(macro.items()):
        assert len(set(Counter(r["quantity"] for r in data).values()))==1
        meta=dict(quantity="ALL",representation=rep,train_modality=train,eval_modality=test,split=split,template="all")
        a,b=metric_stats(sorted(data,key=lambda r:r["pair_id"]),meta)
        for x in a:
            x["mae"]=None
        summaries.extend(a); contrasts.extend(b)
    return summaries,contrasts,stability


def view_comparisons(predictions):
    grouped=defaultdict(dict)
    for r in predictions:
        if r["representation"] in ("mean0","last24") and r["split"] in ("dev","transfer"):
            grouped[r["split"],r["quantity"],r["pair_id"]][r["train_modality"],r["modality"],r["representation"]]=r
    output=[]
    comparisons={
        "matched_direct_vs_matched_derived":(("direct","direct","last24"),("derived","derived","last24")),
        "derived_last24_vs_mean0":(("derived","derived","last24"),("derived","derived","mean0")),
        "direct_last24_vs_mean0":(("direct","direct","last24"),("direct","direct","mean0")),
        "direct_to_derived_vs_matched_derived":(("direct","derived","last24"),("derived","derived","last24")),
        "derived_to_direct_vs_matched_direct":(("derived","direct","last24"),("direct","direct","last24")),
    }
    for split in sorted({k[0] for k in grouped}):
        quantities=sorted({k[1] for k in grouped if k[0]==split})
        for q in (*quantities,"ALL"):
            groups=[item for (sp,qty,_),item in sorted(grouped.items()) if sp==split and(q=="ALL" or qty==q)]
            for name,(left,right) in comparisons.items():
                a=[g[left] for g in groups]; b=[g[right] for g in groups]
                assert all(x["value"]==y["value"] and x["pair_id"]==y["pair_id"] for x,y in zip(a,b,strict=True))
                draws=bootstrap_indices(a,q=="ALL")
                delta=(value_matrix(a,"true")-value_matrix(b,"true"))*[1,-1,-1]
                lo,hi=np.quantile(delta[draws].mean(axis=1),[.025,.975],axis=0)
                for i,metric in enumerate(("hit","mae","normalized_mae")):
                    if metric=="mae" and q=="ALL":
                        continue
                    output.append(dict(split=split,quantity=q,comparison=name,metric=metric,n=len(a),
                                       left_advantage=float(delta[:,i].mean()),ci_low=float(lo[i]),ci_high=float(hi[i])))
    return output


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--labels",type=Path,default=BASE/"data/all_labels.jsonl")
    parser.add_argument("--features",type=Path,default=BASE/"online/features.pt")
    parser.add_argument("--labels-sha256",required=True)
    parser.add_argument("--features-sha256",required=True)
    parser.add_argument("--protocol-sha256",required=True)
    args=parser.parse_args()
    protocol=ROOT/"configs/system_one_value_probe_20261203.json"
    assert sha(args.labels)==args.labels_sha256 and sha(args.features)==args.features_sha256 and sha(protocol)==args.protocol_sha256
    torch.set_num_threads(2)
    with threadpool_limits(limits=2):
        labels=rows(args.labels)
        feature_bank=torch.load(args.features,map_location="cpu",weights_only=True)
        assignments,fits,weights,pred=run(labels,feature_bank)
        summary,paired,stability=summarize(pred)
        views=view_comparisons(pred)
    fitdir=BASE/"fit"; fitdir.mkdir(parents=True,exist_ok=True)
    out=BASE/"analysis"; out.mkdir(exist_ok=True)
    stream=io.BytesIO()
    np.savez_compressed(stream,**weights)
    contents={fitdir/"models.jsonl":b"".join(map(json_bytes,fits)),fitdir/"weights.npz":stream.getvalue(),
              fitdir/"training_label_assignments.jsonl":b"".join(map(json_bytes,assignments)),
              out/"predictions.jsonl":b"".join(map(json_bytes,pred)),out/"metrics.csv":csv_bytes(summary),
              out/"paired.csv":csv_bytes(paired),out/"stability.csv":csv_bytes(stability),out/"view_contrasts.csv":csv_bytes(views)}
    for path,blob in contents.items():
        frozen(path,blob)
    manifest=dict(inputs=dict(labels=sha(args.labels),features=sha(args.features),protocol=sha(protocol)),
                  scorer=sha(Path(__file__)),representations=REPS,labels=LABELS,lambdas=LAMBDAS,
                  fold_tie_tolerance=1e-12,displayed_value_tie="lower support on exact equality",
                  fit_groups=len(fits),linear_probes=len(fits)*len(LABELS),unique_stems=len(labels),
                  scored_stem_modality_rep_rows=len(pred),bootstrap_draws=BOOT,bootstrap_seed=BOOT_SEED,
                  uncertainty="Paired instances sampled within held-out templates; templates fixed. Macro also stratifies quantity, balances by equal support. Excludes train and one-off source anchors from macro.",
                  files={str(p.relative_to(BASE).as_posix()):sha(p) for p in contents})
    frozen(out/"verification.json",json_bytes(manifest))
    print(json.dumps({k:manifest[k] for k in ("unique_stems","fit_groups","linear_probes","scored_stem_modality_rep_rows")}))


if __name__=="__main__":
    main()
