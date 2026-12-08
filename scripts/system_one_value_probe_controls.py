"""Fixed-grid categorical sensitivity check and a one-visible-number shortcut baseline."""
from collections import defaultdict
from fractions import Fraction
import json
import re

import numpy as np

from system_one_fact_following_freeze import digest, lines, serialize, write
from system_one_fact_following_score import csv_bytes
from system_one_value_probe_freeze import OUT, DATA

NUMBER = re.compile(r"(?<![\w.])-?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?(?:/\d+)?")
LAMBDAS=(1.,.1,.01,.001)


def centered_kernel(train, test):
    train_mean=train.mean(axis=0)
    x=train-train_mean
    return x@x.T/x.shape[1], (test-train_mean)@x.T/x.shape[1]


def categorical(train, y, test, strength, support):
    gram,cross=centered_kernel(train,test)
    onehot=(y[:,None]==support).astype(float)
    intercept=onehot.mean(axis=0)
    weights=np.linalg.solve(gram+strength*np.eye(len(gram)),onehot-intercept)
    return support[(cross@weights+intercept).argmax(axis=1)]


def present_number(stem):
    return [float(Fraction(t.replace(",",""))) for t in NUMBER.findall(stem)]


def operand_values(nums,index):
    return np.array([seq[index] if -len(seq)<=index<len(seq) else np.nan for seq in nums])


def affine(train,y,test):
    # Missing number positions carry the train mean and cannot encode a new value.
    fill=np.nanmean(train) if np.isfinite(train).any() else 0.
    train=np.nan_to_num(train,nan=fill)
    test=np.nan_to_num(test,nan=fill)
    x=train-train.mean()
    slope=float(x@(y-y.mean())/(x@x)) if x@x>1e-12 else 0.
    return y.mean()+slope*(test-train.mean())


def main():
    import torch
    import os
    os.environ.setdefault("OPENBLAS_NUM_THREADS","1")
    from threadpoolctl import threadpool_limits
    with threadpool_limits(limits=2):
        evaluate(torch)


def evaluate(torch):
    inputs=DATA/"strict"
    features=OUT/"online_strict/features.pt"
    vec=torch.load(features,map_location="cpu",weights_only=True)
    records=lines(inputs/"all_labels.jsonl")
    public={r["opaque_id"]:r["evidence"] for r in lines(inputs/"all_public.jsonl")}
    sets=defaultdict(list)
    for r in records:
        sets[r["quantity"],r["modality"]].append(r)
    output=[]
    for (quantity,modality),group in sets.items():
        y=np.array([r["value"] for r in group])
        x=np.stack([vec[r["opaque_id"]]["last24"].float().numpy() for r in group]).astype(np.float64)
        x/=np.maximum(np.sqrt(np.mean(x*x,axis=1,keepdims=True)),1e-12)
        nums=[present_number(public[r["opaque_id"]]) for r in group]
        train=np.array([r["split"]=="train" for r in group])
        templates=np.array([r["template_id"] for r in group])
        sup=np.unique(y[train]); assert len(sup)==6
        folds=[(train & (templates!=t),train & (templates==t)) for t in sorted(set(templates[train]))]
        cv={}
        for lam in LAMBDAS:
            errors=[np.mean(categorical(x[i],y[i],x[j],lam,sup)!=y[j]) for i,j in folds]
            cv[lam]=np.mean(errors)
        best=min(LAMBDAS,key=cv.get)
        cls=categorical(x[train],y[train],x,best,sup)
        max_words=max(1,max(len(nums[j]) for j in np.flatnonzero(train)))
        indices=(*range(max_words),*range(-1,-max_words-1,-1))
        positions={i:operand_values(nums,i) for i in indices}
        def validation(index):
            values=positions[index]
            return np.mean([np.abs(affine(values[i],y[i],values[j])-y[j]).mean() for i,j in folds])
        slot=min(indices,key=validation)
        operand=affine(positions[slot][train],y[train],positions[slot])
        decoded=sup[np.abs(operand[:,None]-sup).argmin(axis=1)]
        for n,row in enumerate(group):
            if row["split"]=="train":
                continue
            output.append(dict(opaque_id=row["opaque_id"],pair_id=row["pair_id"],split=row["split"],
                 quantity=quantity,modality=modality,template_id=row["template_id"],truth=float(y[n]),
                 class_prediction=float(cls[n]),class_correct=bool(cls[n]==y[n]),class_lambda=best,
                 operand_prediction=float(operand[n]),operand_nearest=float(decoded[n]),operand_correct=bool(decoded[n]==y[n]),
                 operand_error=float(abs(operand[n]-y[n])),operand_index=slot,
                 numeric_surface=[float(w) for w in nums[n]],target_literal_in_stem=bool(y[n] in nums[n])))
    groups=defaultdict(list)
    for row in output:
        groups[row["split"],row["modality"],row["quantity"]].append(row)
    summary=[]
    for (split,m,q),rs in sorted(groups.items()):
        summary.append(dict(split=split,modality=m,quantity=q,n=len(rs),
                           classifier_exact=np.mean([r["class_correct"] for r in rs]),
                           operand_exact=np.mean([r["operand_correct"] for r in rs]),
                           operand_mae=np.mean([r["operand_error"] for r in rs]),
                           target_literal_rate=np.mean([r["target_literal_in_stem"] for r in rs])))
    dest=OUT/"controls"
    write(dest/"predictions.jsonl",serialize(output))
    write(dest/"summary.csv", csv_bytes(summary))
    meta=dict(phase="Secondary sensitivity; no model or threshold chosen on development.",
              classification="Known six values, linear one-vs-all categorical ridge with training-template CV minimum error; no ordinal constraint.",
              operand="Affine predictor of target from one numeric literal (index from left or right selected only by training-template CV MAE); no arithmetic composition.",
              features_sha256=digest(features), predictions_sha256=digest(dest/"predictions.jsonl"),source_sha256=digest(inputs/"all_labels.jsonl"))
    write(dest/"verification.json", json.dumps(meta,indent=2).encode())
    print(len(output),"held-out rows audited")


if __name__=="__main__":
    main()
