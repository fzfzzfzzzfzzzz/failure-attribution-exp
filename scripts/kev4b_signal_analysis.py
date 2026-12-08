"""Frozen two-stage risk and challenger selection from native KEV's blind probe responses."""
import argparse
import csv
import hashlib
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, logsumexp, softmax
from scipy.stats import rankdata

import choice_response_analysis as common


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "results/choice_response_20261201"
DEST = ROOT / "results/kev4b_signal_20261201"
METHODS = ("raw", "B", "F", "M", "D", "equal_F", "equal_mean")
L2 = .1
SEED = "choice-pair-source-fivefold-v1"
RISK = {
    "B": ["top2_gap", "entropy"],
    "F": ["full_A_loses", "full_A_margin_sd"],
    "sub": ["present_A_loses", "parent_A_wins_then_loses", "challenger_share_of_losses"],
}
RANK = {
    "B": ["gap_to_A", "original_rank"],
    "F": ["full_beats_A", "full_challenger_probability"],
    "sub": ["present_beats_A","parent_A_ahead_then_pass","A_absent_wins","submenu_challenger_probability"],
}


def fraction(a, b):
    return a / b if b else math.nan


def tiesafe_top(ids, logits):
    return min(range(len(ids)), key=lambda i:(-logits[i],ids[i]))


def rank_all(ids, logits):
    return sorted(range(len(ids)), key=lambda i:(-logits[i],ids[i]))


def probe_logits(probe):
    order, logits = probe["order"], np.asarray(probe["logits"],float)
    if len(order) != logits.size or len(set(order))!=len(order) or not np.isfinite(logits).all():
        raise ValueError("invalid probe identities or logits")
    return dict(zip(order,logits))


def feature_names(method):
    groups = ["B"] if method=="B" else (["B","F","sub"] if method in ("M","D") else ["B","F"])
    return ([k for g in groups for k in RISK[g]], [k for g in groups for k in RANK[g]])


def summarize_permutation(zs, A, rest):
    challenger = softmax(zs[:,rest],axis=1)
    margins = zs[:,A] - zs[:,rest].max(axis=1)
    return ({"full_A_margin_sd":np.std(margins)},
            {"full_beats_A":np.mean(zs[:,rest]>zs[:,[A]],axis=0),
             "full_challenger_probability":challenger.mean(axis=0)})


def features(record):
    ids = record["pool"]
    full = record["full"]
    deleted = record["deleted"]
    n = len(ids)
    if len(set(ids))!=n or n<2 or ids != full[0]["order"]:
        raise ValueError("invalid complete original menu")
    # Use only original, reverse and balanced permutations for F/M/D.
    # The extra complete menus are reserved for the equal-query order controls.
    nf = record["base_full"]
    if len(full) < nf + len(deleted):
        raise ValueError("equal-query order control missing")
    perm = [probe_logits(m) for m in full[:nf+len(deleted)]]
    if any(set(z)!=set(ids) for z in perm):
        raise ValueError("invalid permutation")
    zs = np.array([[z[c] for c in ids] for z in perm])
    original = zs[0]
    ranking = rank_all(ids, original)
    A = ranking[0]
    aid = ids[A]
    rest = [i for i in range(n) if i!=A]
    ch = [ids[i] for i in rest]
    p = softmax(original)
    risco = {"top2_gap": original[A]-original[ranking[1]], "entropy": -float(p @ np.log(np.maximum(p,1.e-300)))}
    ranks = {"gap_to_A": original[rest]-original[A], "original_rank":np.array([ranking.index(i)+1 for i in rest])}
    blocks = {"B":(risco,ranks)}
    for name, num in (("F",nf),("equal_F",len(perm))):
        q,c = summarize_permutation(zs[:num],A,rest)
        q["full_A_loses"] = np.mean([tiesafe_top(ids,z)!=A for z in zs[:num]])
        blocks[name] = (risco|q,ranks|c)
    audit = {}
    for mode in ("M","D"):
        q,c = blocks["F"]
        lose, present, lost_from_parent, parent_kept = 0,0,0,0
        challengers = Counter()
        cand = defaultdict(Counter)
        for d in deleted:
            index = d["parent"]
            if not 0<=index<nf:
                raise ValueError("unmatched subset")
            parent = perm[index]
            order = d["order"]
            if [k for k in parent if k in order]!=order or not 2<=len(order)<len(ids):
                raise ValueError("invalid subset/order")
            target = {k:parent[k] for k in order} if mode=="M" else probe_logits(d)
            win = min(order,key=lambda i:(-target[i],i))
            parent_top = min(ids,key=lambda i:(-parent[i],i))
            rivals = [k for k in order if k!=aid]
            shares = softmax([target[k] for k in rivals])
            if aid in target:
                present += 1
                lose += int(win!=aid)
                if win!=aid:
                    challengers[win]+=1
                if parent_top==aid:
                    parent_kept+=1
                    lost_from_parent+=int(win!=aid)
            for k,prob in zip(rivals,shares):
                v = cand[k]
                v["seen"]+=1
                v["support"]+=prob
                if aid in target:
                    v["together"]+=1
                    v["beats"]+=int(target[k]>target[aid])
                    if parent[aid]>parent[k]:
                        v["parent_ahead"]+=1
                        v["crosses"]+=int(target[k]>target[aid])
                else:
                    v["alone"]+=1
                    v["wins"]+=int(win==k)
        qr={"present_A_loses":fraction(lose,present),
            "parent_A_wins_then_loses":fraction(lost_from_parent,parent_kept),
            "challenger_share_of_losses":fraction(max(challengers.values(),default=0),lose)}
        extra = {name:np.array([fraction(cand[k][a],cand[k][b]) for k in ch])
                 for name,a,b in (("present_beats_A","beats","together"),
                                ("parent_A_ahead_then_pass","crosses","parent_ahead"),
                                ("A_absent_wins","wins","alone"),
                                ("submenu_challenger_probability","support","seen"))}
        blocks[mode] = (q|qr,c|extra)
        audit[mode] = dict(lost=lose, present=present, parent_wins=parent_kept, lost_from_parent=lost_from_parent,
                           challenger_wins=dict(challengers),challenger_opportunities=dict(cand))
    return dict(dataset=record["dataset"],qid=record["qid"],group=record["group"],ids=ids,A=A,rest=rest,
                raw=p,equal_mean=softmax(zs,axis=1).mean(axis=0),blocks=blocks,audit=audit,
                costs={"raw":1,"B":1,"F":nf,"M":nf,"D":nf+len(deleted),"equal_F":len(perm),"equal_mean":len(perm)})


def matrices(q, method):
    qr, cr = q["blocks"][method]
    rn,cn = feature_names(method)
    return np.array([qr[k] for k in rn]),np.column_stack([cr[k] for k in cn])


def normalize(x, cfg):
    missing = ~np.isfinite(x)
    center,scale = np.array(cfg["center"]),np.array(cfg["scale"])
    return np.column_stack(((np.where(missing,center,x)-center)/scale,missing.astype(float)))


def scaler(x,weight):
    valid = np.isfinite(x)
    den = np.maximum(np.sum(weight[:,None]*valid,axis=0),1.e-10)
    mean = np.nansum(weight[:,None]*x,axis=0)/den
    sd = np.sqrt(np.nansum(weight[:,None]*(x-mean)**2,axis=0)/den)
    return {"center":mean.tolist(),"scale":np.where(sd>1.e-8,sd,1.).tolist()}


def optimize(objective, initial):
    opt = minimize(objective,initial,jac=True,method="L-BFGS-B",options={"maxiter":400,"ftol":1.e-11})
    if not opt.success:
        raise ValueError(opt.message)
    return opt.x.tolist()


def fit(rows, labels, method):
    items = [matrices(q,method) for q in rows]
    gold = [labels[q["dataset"],q["qid"]] for q in rows]
    is_wrong = np.array([q["ids"][q["A"]] != y for q,y in zip(rows,gold)],dtype=float)
    risk = np.array([x for x,_ in items])
    risk_cfg = scaler(risk,np.ones(len(rows)))
    X=normalize(risk,risk_cfg)
    # A weak symmetric prior on the intercept keeps probabilities finite if a fold
    # has only one class. Other coefficients use the same L2 penalty in every arm.
    def risk_loss(w):
        z = X @ w[:-1] + w[-1]
        diff = expit(z)-is_wrong
        loss = np.mean(np.logaddexp(0,z)-is_wrong*z) + L2/2*(w[:-1]@w[:-1]) + .0005*w[-1]**2
        return loss,np.r_[X.T@diff/len(rows)+L2*w[:-1],np.mean(diff)+.001*w[-1]]
    risk_cfg["coef"]=optimize(risk_loss,np.zeros(X.shape[1]+1))
    miss = [(q,mat,y) for q,(_,mat),y,wrong in zip(rows,items,gold,is_wrong) if wrong]
    if not miss:
        return dict(risk=risk_cfg,rank=None,n=len(rows),original_errors=0)
    denoms = np.array([len(mat) for _,mat,_ in miss])
    unscaled = np.vstack([mat for _,mat,_ in miss])
    rank_cfg = scaler(unscaled,np.repeat(1/denoms,denoms))
    Z=normalize(unscaled,rank_cfg)
    starts=np.r_[0,np.cumsum(denoms)[:-1]]
    target=starts+np.array([q["rest"].index(q["ids"].index(y)) for q,_,y in miss])
    def rank_loss(w):
        z=Z@w
        hi=np.maximum.reduceat(z,starts)
        ez=np.exp(z-np.repeat(hi,denoms))
        sums=np.add.reduceat(ez,starts)
        delta=ez/np.repeat(sums,denoms)
        delta[target]-=1
        return np.mean(hi+np.log(sums)-z[target])+L2/2*(w@w), Z.T@delta/len(miss)+L2*w
    rank_cfg["coef"]=optimize(rank_loss,np.zeros(Z.shape[1]))
    return dict(risk=risk_cfg,rank=rank_cfg,n=len(rows),original_errors=len(miss))


def predict(q, method, frozen):
    if method in ("raw","equal_mean"):
        p=q[method].copy()
        mass=p[q["rest"]].sum()
        risk=float(mass)
        cp=p[q["rest"]]/max(1.e-300,mass)
    else:
        r,c=matrices(q,method)
        pars=frozen[method]
        w=np.array(pars["risk"]["coef"])
        risk=float(expit((normalize(r[None,:],pars["risk"])@w[:-1]).item()+w[-1]))
        cp = (softmax(normalize(c,pars["rank"])@pars["rank"]["coef"]) if pars["rank"] is not None
              else q["raw"][q["rest"]]/q["raw"][q["rest"]].sum())
        p=np.zeros(len(q["ids"]))
        p[q["A"]]=1-risk
        p[q["rest"]]=risk*cp
    return {"method":method,"risk":risk,"challenger_p":cp.tolist(),"p":p.tolist(),
            "prediction":q["ids"][tiesafe_top(q["ids"],p)],"queries":q["costs"][method]}


def read_features(path):
    seen=set()
    for r in common.lines(path):
        if r.get("model","native")!="native" or r.get("condition","full")!="full":
            continue
        key=(r["dataset"],r["qid"])
        if key in seen:
            raise ValueError("duplicate complete blind pool")
        seen.add(key)
        yield features(r)


def gold_table(path):
    labels={}
    for r in common.lines(path):
        y=r["gold"]
        if isinstance(y,list):
            if len(y)!=1:
                raise ValueError("unique gold needed for conditional challenger models")
            y=y[0]
        k=r["dataset"],r["qid"]
        if k in labels and labels[k]!=y:
            raise ValueError("inconsistent gold")
        labels[k]=y
    return labels


def export(q,models,fold):
    return dict(dataset=q["dataset"],qid=q["qid"],group=q["group"],fold=fold,pool=q["ids"],
                A=q["ids"][q["A"]],challengers=[q["ids"][i] for i in q["rest"]],audit=q["audit"],
                results={m:predict(q,m,models) for m in METHODS})


def auc(scores, y):
    positive=sum(y)
    n=len(y)
    if not positive or positive==n:
        return None
    return (sum(rankdata(scores)[np.asarray(y,bool)])-positive*(positive+1)/2)/(positive*(n-positive))


def evaluate(preds,labels,out):
    out.mkdir(parents=True,exist_ok=True)
    groups=defaultdict(list)
    for r in preds:
        groups[r["dataset"]].append(r)
    metrics,bins,contrasts=[],[],[]
    for ds,rows in groups.items():
        ys=[labels[ds,r["qid"]] for r in rows]
        wrong=np.array([r["A"]!=y for r,y in zip(rows,ys)],dtype=bool)
        if not all(y in r["pool"] for r,y in zip(rows,ys)):
            raise ValueError("gold absent")
        by_m={}
        for m in METHODS:
            values=[r["results"][m] for r in rows]
            risk=np.array([v["risk"] for v in values])
            rnll=-np.log(np.clip(np.where(wrong,risk,1-risk),1.e-300,1.))
            full_nll=np.array([-np.log(max(1.e-300,v["p"][r["pool"].index(y)])) for r,y,v in zip(rows,ys,values)])
            cnll=np.full(len(rows),np.nan)
            ch_correct=[]
            for i,(r,y,v) in enumerate(zip(rows,ys,values)):
                if wrong[i]:
                    cp=v["challenger_p"]
                    cnll[i]=-np.log(max(1.e-300,cp[r["challengers"].index(y)]))
                    ch_correct.append(r["challengers"][tiesafe_top(r["challengers"],cp)]==y)
            if not np.allclose((rnll+np.nan_to_num(cnll)),full_nll,atol=1.e-10):
                raise ValueError("risk and conditional selection loss fail to decompose")
            tr=common.transition([(r["qid"],r["group"],r["A"],v["prediction"],{y}) for r,y,v in zip(rows,ys,values)])
            metrics.append(dict(dataset=ds,method=m,**tr,original_errors=int(wrong.sum()),
                                risk_nll=rnll.mean(),risk_auc=auc(risk,wrong),
                                conditional_challenger_nll=np.mean(cnll[wrong]) if wrong.any() else None,
                                conditional_challenger_accuracy=np.mean(ch_correct) if ch_correct else None,
                                full_nll=full_nll.mean(),mean_queries=np.mean([v["queries"] for v in values])))
            by_m[m]=(rnll,cnll,full_nll)
        # Matched, clustered pointwise-loss differences; folds share training
        # observations in development, so OOF intervals are descriptive.
        keys=sorted({r["group"] for r in rows}); group_index=np.array([keys.index(r["group"]) for r in rows])
        draw=np.random.default_rng(20261201).integers(len(keys),size=(2000,len(keys)))
        for ref in ("raw","B","F","M","equal_F","equal_mean"):
            for j,name in enumerate(("risk_nll","conditional_challenger_nll","full_nll")):
                diff=by_m["D"][j]-by_m[ref][j]
                ok=np.isfinite(diff)
                sums=np.bincount(group_index[ok],weights=diff[ok],minlength=len(keys))
                count=np.bincount(group_index[ok],minlength=len(keys))
                den=count[draw].sum(axis=1); good=den>0
                bs=sums[draw].sum(axis=1)[good]/den[good]
                contrasts.append(dict(dataset=ds,reference=ref,method="D",metric=name,n=int(ok.sum()),
                                      delta=np.mean(diff[ok]) if ok.any() else None,
                                      ci_lo=np.quantile(bs,.025) if len(bs) else None,ci_hi=np.quantile(bs,.975) if len(bs) else None))
        for mode in ("M","D"):
            buckets=defaultdict(list)
            for i,r in enumerate(rows):
                a=r["audit"][mode]
                ratio=fraction(a["lost"],a["present"])
                level="unobserved" if not np.isfinite(ratio) else ("zero" if ratio==0 else ("(0,0.5]" if ratio<=.5 else "(0.5,1]"))
                buckets[level].append(i)
            for level,indices in buckets.items():
                bins.append(dict(dataset=ds,mode=mode,bin=level,n=len(indices),original_errors=int(wrong[indices].sum()),
                                 error_rate=wrong[indices].mean(),losses=sum(rows[i]["audit"][mode]["lost"] for i in indices),
                                 A_present=sum(rows[i]["audit"][mode]["present"] for i in indices)))
    for name,data in (("metrics",metrics),("risk_bins",bins),("paired_losses",contrasts)):
        common.table(out/(name+".csv"),data)


def develop(args):
    out=args.out
    out.mkdir(parents=True,exist_ok=True)
    labels=gold_table(args.labels)
    grouped=defaultdict(list)
    for q in read_features(args.responses):
        grouped[q["dataset"]].append(q)
    models={}
    preds=[]
    for ds,rows in grouped.items():
        groups=sorted({r["group"] for r in rows},key=lambda x:hashlib.sha256((SEED+"|"+x).encode()).digest())
        folds={k:i%5 for i,k in enumerate(groups)}
        for fold in range(5):
            train=[q for q in rows if folds[q["group"]]!=fold]
            frozen={m:fit(train,labels,m) for m in METHODS if m not in ("raw","equal_mean")}
            preds.extend(export(q,frozen,fold) for q in rows if folds[q["group"]]==fold)
        models[ds]={m:fit(rows,labels,m) for m in METHODS if m not in ("raw","equal_mean")}
    freeze=dict(schema=1,source_sha256=common.digest(__file__),responses_sha256=common.digest(args.responses),
                labels_sha256=common.digest(args.labels),methods=METHODS,primary="D",regularization=L2,
                original_groups={k:sorted({q["group"] for q in rs}) for k,rs in grouped.items()},
                original_qids={k:sorted({q["qid"] for q in rs}) for k,rs in grouped.items()},
                risk_features=RISK,challenger_features=RANK,fold_seed=SEED,models=models,
                fit="task-specific, conditional challenger trained on original errors only, grouped five-fold OOF; final fit uses all development groups",
                decision="P(A)=1-r, P(i)=r*p(i | error); maximum with lexicographic stable identity tiebreak")
    common.write_json(out/"frozen.json",freeze)
    with (out/"oof_predictions.jsonl").open("w",encoding="utf8") as f:
        for row in preds:
            common.write_line(f,row)
    evaluate(preds,labels,out/"oof")
    print("Frozen",out/"frozen.json",common.digest(out/"frozen.json"),"development questions",len(preds))


def apply(args):
    frozen=json.loads(args.frozen.read_text(encoding="utf-8-sig"))
    if frozen["source_sha256"]!=common.digest(__file__):
        raise ValueError("implementation differs from freeze")
    args.out.parent.mkdir(exist_ok=True,parents=True)
    predictions=[]
    for q in read_features(args.responses):
        ds=q["dataset"]
        if q["group"] in frozen["original_groups"][ds] or q["qid"] in frozen["original_qids"][ds]:
            raise ValueError("confirmation overlaps development")
        predictions.append(export(q,frozen["models"][ds],None))
    if not predictions:
        raise ValueError("no native complete pools")
    with args.out.open("w",encoding="utf8") as f:
        for r in predictions:
            common.write_line(f,r)
    print("Saved",len(predictions),"blind predictions",common.digest(args.out))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    cmd=p.add_subparsers(dest="action",required=True)
    d=cmd.add_parser("develop"); d.add_argument("--responses",type=Path,default=SOURCE/"responses.jsonl")
    d.add_argument("--labels",type=Path,default=SOURCE/"labels.jsonl");d.add_argument("--out",type=Path,default=DEST)
    a=cmd.add_parser("predict");a.add_argument("--frozen",type=Path,required=True)
    a.add_argument("--responses",type=Path,required=True);a.add_argument("--out",type=Path,required=True)
    e=cmd.add_parser("evaluate");e.add_argument("--predictions",type=Path,required=True)
    e.add_argument("--labels",type=Path,required=True);e.add_argument("--out",type=Path,required=True)
    args=p.parse_args()
    if args.action=="develop":
        develop(args)
    elif args.action=="predict":
        apply(args)
    else:
        evaluate(common.lines(args.predictions),gold_table(args.labels),args.out)
