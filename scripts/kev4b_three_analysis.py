"""Old-only fitting, blind predictions and paired evaluation of three native KEV menu assays."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp, softmax
from scipy.stats import rankdata

from choice_response_analysis import digest, winner
from kev4b_signal_challenge import json_bytes, keys_for, save_table
from kev4b_signal_design import DATASETS, OLD, OUT as PREVIOUS, dump, frozen, read, rowkey


OUT = OLD.parent / "kev4b_three_20261201"
L2 = .1
SEED = 20261201
BASE = ["original_log_B_A", "original_log_other_A"]
MOVE = ["four_full_mean_B_A", "mean_tail_vs_head_B_A", "AB_order_gap_at_tail"]
DELETE = ["min_paired_tail_deletion_B_A_gain"]
PARENTS = ["bystander_parent_mean_B_A", "bystander_parent_A_win_fraction",
           "bystander_parent_B_win_fraction"]
SWAP = ["bystander_A_B_winner_switch_fraction", "bystander_A_other_winner_switch_fraction",
        "bystander_mean_abs_B_A_gain"]
RELABEL = ["relabel_changed_fraction", "relabel_switched_B_fraction", "relabel_modal_key_fraction"]
FEATURES = {"base":BASE, "move":BASE+MOVE, "deletion":BASE+MOVE+DELETE,
            "bystander_parents":BASE+PARENTS, "bystander":BASE+PARENTS+SWAP,
            "labels":BASE+RELABEL, "joint":BASE+MOVE+DELETE+PARENTS+SWAP+RELABEL}
ARMS = ("deletion","bystander","labels","joint")
MODELS = (*FEATURES, "original", "label_mean", *("perm_"+arm for arm in ARMS))
CONTRASTS = [
    ("base","deletion"), ("move","deletion"), ("base","bystander"),
    ("bystander_parents","bystander"), ("base","labels"), ("base","joint"),
    *((ref,arm) for arm in ARMS for ref in ("original","perm_"+arm)),
    ("original","label_mean"), ("perm_labels","label_mean"), ("label_mean","labels")]


def key_and_logits(view, pool):
    order=view["order"]
    z=np.asarray(view["logits"],dtype=float)
    if (not set(order)<=set(pool) or len(set(order))!=len(order) or len(view["display"])!=len(order)
            or len(set(view["display"]))!=len(order) or len(z)!=len(order) or not np.isfinite(z).all()):
        raise ValueError("Invalid scored menu")
    return dict(zip(order,z)), winner(z,order)


def raw_p(view,pool):
    m,_=key_and_logits(view,pool)
    if set(m)!=set(pool):
        raise ValueError("Complete distribution required")
    return softmax([m[i] for i in pool])


def representation(r):
    pool=r["pool"]
    a,b,j,c,d=[r[k] for k in ("a","b","j","c","d")]
    original=r["original"]
    v1,v2,v3=r["deletion"],r["bystander"],r["labels"]
    permutations=r["permutations"]
    ranks=sorted(zip(original["order"],original["logits"]),key=lambda x:(-x[1],x[0]))
    if (len(pool)!=5 or set((a,b,j,c,d))!=set(pool) or (a,b)!=(ranks[0][0],ranks[1][0])
            or original["order"]!=pool or original["display"]!=pool or len(v3)!=5):
        raise ValueError("Original pool or default answer role mismatch")
    del_orders=((j,a,b,c,d),(a,b,c,d,j),(a,b,c,d),(j,b,a,c,d),(b,a,c,d,j),(b,a,c,d))
    by_orders=((a,b,c,d,j),(a,b,d,c,j),(b,a,c,d,j),(b,a,d,c,j))
    for views,expected in ((v1,del_orders),(v2,by_orders)):
        if [tuple(v["order"]) for v in views]!=list(expected) or any(v["display"]!=v["order"] for v in views):
            raise ValueError("Physical intervention or key mapping mismatch")
    for i,v in enumerate(v3):
        if v["order"]!=pool or v["display"]!=pool[i:]+pool[:i]:
            raise ValueError("Expected cyclic relabeling at fixed semantic positions")
    if any(set(v["order"])!=set(pool) or v["display"]!=v["order"] for v in permutations):
        raise ValueError("Permutation control contains a deletion or relabel")
    if permutations[0]["order"]!=pool or len({tuple(v["order"]) for v in permutations})!=len(permutations):
        raise ValueError("Permutation control start or uniqueness mismatch")
    def sig(v):
        return tuple(v["order"]), tuple(v["display"])
    for arm,vs in zip(ARMS,(v1,v2,v3,v1+v2+v3)):
        if r["budgets"][arm]!=len(set(map(sig,[original]+vs))) or not 1<=r["budgets"][arm]<=len(permutations):
            raise ValueError("Unequal query budget")
    cached={}
    for v in [original]+v1+v2+v3+permutations:
        if cached.setdefault(sig(v),v["logits"])!=v["logits"]:
            raise ValueError("Identical scored menus disagree")
    def scores(views):
        parsed=[key_and_logits(v,pool) for v in views]
        return np.array([m[b]-m[a] for m,_ in parsed]),[w for _,w in parsed]
    delta,w1=scores(v1)
    move=delta[[1,4]]-delta[[0,3]]
    tail=delta[[2,5]]-delta[[1,4]]
    s,w2=scores(v2)
    by_delta=s[[1,3]]-s[[0,2]]
    changes=[{w2[i],w2[i+1]} for i in (0,2)]
    parent=[w2[0],w2[2]]
    s3,w3=scores(v3)
    keywins=[v["display"][pool.index(w)] for v,w in zip(v3,w3)]
    p=raw_p(original,pool)
    relabel_z=np.array([v["logits"] for v in v3])
    relabel_scores=np.max(np.abs(relabel_z-relabel_z[0]),axis=1)
    relabel_probs=np.max(np.abs(softmax(relabel_z,axis=1)-p),axis=1)
    am,bm=pool.index(a),pool.index(b)
    others=[i for i,v in enumerate(pool) if v not in (a,b)]
    x=dict(zip(BASE,[np.log(p[bm]/p[am]), np.log(p[others].sum()/p[am])]))
    x.update(zip(MOVE,[delta[[0,1,3,4]].mean(), move.mean(), abs(delta[1]-delta[4])]))
    x[DELETE[0]]=min(tail)
    x.update(zip(PARENTS,[s[[0,2]].mean(),parent.count(a)/2,parent.count(b)/2]))
    x.update(zip(SWAP,[sum(v=={a,b} for v in changes)/2,
                       sum(a in v and len(v)==2 and b not in v for v in changes)/2,np.abs(by_delta).mean()]))
    x.update(zip(RELABEL,[sum(w!=a for w in w3[1:])/4,w3[1:].count(b)/4,max(Counter(keywins).values())/5]))
    if not np.isfinite(list(x.values())).all():
        raise ValueError("Nonfinite features")
    non_a={w for w in w2 if w!=a}
    by_category=("all_A" if not non_a else "B_only" if non_a=={b} else "one_other_only" if len(non_a)==1
                 else "multiple")
    any_switch=any(len(u)==2 for u in changes)
    perm_p=[raw_p(v,pool) for v in permutations]
    direct={"original":p,"label_mean":np.mean([raw_p(v,pool) for v in v3],axis=0)}
    direct.update({"perm_"+arm:np.mean(perm_p[:r["budgets"][arm]],axis=0) for arm in ARMS})
    return dict(**{k:r[k] for k in ("dataset","qid","group","split","pool","a","b","j","budgets")},
                features=x,direct=direct,
                diagnostic=dict(deletion=dict(head_to_tail_move=move.tolist(),tail_delete=tail.tolist(),
                              B_A_margins=delta.tolist(),winners=w1,consistent_gain=bool(min(tail)>0)),
                    bystander=dict(B_A_margins=s.tolist(),changes=by_delta.tolist(),winners=w2,
                              any_paired_switch=any_switch,paired_AB_switch=any(v=={a,b} for v in changes),
                              paired_A_other_switch=any(a in v and len(v)==2 and b not in v for v in changes),
                              challenger_category=by_category),
                    labels=dict(B_A_margins=s3.tolist(),winners=w3,printed_winners=keywins,
                              max_abs_logit_change_by_shift=relabel_scores.tolist(),
                              max_abs_probability_change_by_shift=relabel_probs.tolist(),
                              semantic_flip=any(w!=a for w in w3),single_printed_key=len(set(keywins))==1)))


def design_matrix(rows,method):
    return np.array([[r["features"][k] for k in FEATURES[method]] for r in rows])


def fit_model(rows,method,keys):
    raw=design_matrix(rows,method)
    mu,sd=raw.mean(axis=0),raw.std(axis=0)
    sd[sd<1e-8]=1.
    x=np.column_stack([np.ones(len(rows)),(raw-mu)/sd])
    y=np.array([0 if keys[rowkey(r)]==r["a"] else 1 if keys[rowkey(r)]==r["b"] else 2 for r in rows])
    target=np.eye(3)[y]
    def objective(pars):
        w=pars.reshape(-1,3)
        z=x@w
        penalty=np.full(w.shape,L2)
        penalty[0]=1e-6
        nll=(logsumexp(z,axis=1)-z[np.arange(len(rows)),y]).mean()
        grad=x.T@(softmax(z,axis=1)-target)/len(rows)
        return nll+(penalty*w*w).sum()/2,(grad+penalty*w).ravel()
    opt=minimize(objective,np.zeros(x.shape[1]*3),jac=True,method="L-BFGS-B",options={"maxiter":500,"ftol":1e-13})
    if not opt.success:
        raise RuntimeError(opt.message)
    return dict(mu=mu.tolist(),sd=sd.tolist(),w=opt.x.reshape(-1,3).tolist(),n=len(rows),
                target_counts=np.bincount(y,minlength=3).tolist())


def predict_row(r,models):
    n=len(r["pool"])
    a,b=[r["pool"].index(r[k]) for k in ("a","b")]
    rest=[i for i in range(n) if i not in (a,b)]
    probs=r["direct"].copy()
    share=probs["original"][rest]/probs["original"][rest].sum()
    for name,cfg in models.items():
        z=(design_matrix([r],name)[0]-cfg["mu"])/cfg["sd"]
        role=softmax(np.r_[1,z]@np.array(cfg["w"]))
        p=np.empty(n)
        p[a],p[b],p[rest]=role[0],role[1],share*role[2]
        probs[name]=p
    if any(not np.isclose(p.sum(),1) or not (p>0).all() for p in probs.values()):
        raise ValueError("Invalid probabilities")
    return dict(**{k:v for k,v in r.items() if k!="direct"},probabilities={k:p.tolist() for k,p in probs.items()},
                prediction={k:winner(p,r["pool"]) for k,p in probs.items()})


def verify_cohort(rows,old):
    if len({r["group"] for r in rows})!=len(rows) or len({rowkey(r) for r in rows})!=len(rows):
        raise ValueError("Repeated source group")
    if old:
        if Counter(r["dataset"] for r in rows)!={ds:116 for ds in DATASETS}:
            raise ValueError("Unexpected development coverage")
    elif Counter((r["dataset"],r["split"]) for r in rows)!={(ds,s):n for ds in DATASETS for s,n in (("confirm",64),("reserve",32))}:
        raise ValueError("Unexpected assessment coverage")


def fit(directory):
    file=directory/"old_bundles.jsonl"
    rows=list(map(representation,read(file)))
    verify_cohort(rows,True)
    keys=keys_for(OLD/"labels.jsonl")
    if {rowkey(r) for r in rows}!=set(keys):
        raise ValueError("Development keys differ")
    models={ds:{m:fit_model([r for r in rows if r["dataset"]==ds],m,keys) for m in FEATURES} for ds in sorted(DATASETS)}
    frozen(directory/"three_frozen.json",json_bytes(dict(version=1,source_sha256=digest(Path(__file__)),models=models,
        features=FEATURES,old_bundles_sha256=digest(file),labels_sha256=digest(OLD/"labels.jsonl"),
        training_groups=sorted(r["group"] for r in rows),contrasts=CONTRASTS,
        scale="development population mean/sd",regularization=L2,roles=["A","B","other"],
        tail="original conditional probabilities among remaining three",bootstrap="10000; source-level paired within dataset and panel")))


def predict(directory):
    model=directory/"three_frozen.json"
    cfg=json.loads(model.read_text(encoding="utf8"))
    if cfg["source_sha256"]!=digest(Path(__file__)):
        raise ValueError("Readout changed since fitting")
    file=directory/"new_bundles.jsonl"
    rows=list(map(representation,read(file)))
    verify_cohort(rows,False)
    old=set(cfg["training_groups"]) | {r["group"] for r in read(PREVIOUS/"inputs.jsonl")}
    if old & {r["group"] for r in rows}:
        raise ValueError("A prior source appears in the assessment")
    predictions=[predict_row(r,cfg["models"][r["dataset"]]) for r in rows]
    dest=directory/"three_blind.jsonl"
    frozen(dest,dump(predictions))
    frozen(directory/"three_blind_manifest.json",json_bytes(dict(predictions_sha256=digest(dest),model_sha256=digest(model),
        bundles_sha256=digest(file),n=len(rows),source_sha256=digest(Path(__file__)))))


def auc(scores,y):
    n=int(y.sum())
    return ((rankdata(scores)[y].sum()-n*(n+1)/2)/(n*(len(y)-n))) if 0<n<len(y) else None


def get_losses(qs,ys,m):
    preds=np.array([q["probabilities"][m] for q in qs])
    gold=np.array([r["pool"].index(y) for r,y in zip(qs,ys)])
    a,b=[np.array([r["pool"].index(r[k]) for r in qs]) for k in ("a","b")]
    idx=np.arange(len(qs))
    pa,pb=preds[idx,a],preds[idx,b]
    ya,yb=gold==a,gold==b
    eps=1e-15
    def nll(p):
        return -np.log(np.clip(p,eps,1.))
    pcond=pb/np.maximum(1-pa,eps)
    return dict(acc=np.array([r["prediction"][m]==y for r,y in zip(qs,ys)],float),choice_nll=nll(preds[idx,gold]),
                role_nll=nll(np.where(ya,pa,np.where(yb,pb,1-pa-pb))),
                risk_nll=nll(np.where(ya,pa,1-pa)),B_nll=nll(np.where(yb,pb,1-pb)),
                conditional_B_nll=np.where(ya,np.nan,nll(np.where(yb,pcond,1-pcond)))),dict(
                risk_auc=auc(1-pa,~ya),B_auc=auc(pb,yb),mean_pA=pa.mean(),mean_pB=pb.mean())


def sample_draws(qs):
    rng=np.random.default_rng(SEED)
    cells=defaultdict(list)
    for i,r in enumerate(qs):
        cells[r["dataset"],r["split"]].append(i)
    return np.hstack([rng.choice(cell,size=(10000,len(cell))) for key,cell in sorted(cells.items())])


def mean_and_ci(values,draws):
    mask=np.isfinite(values)
    if not mask.any():
        return None,None,None
    den=mask[draws].sum(axis=1)
    partial=np.nan_to_num(values)[draws].sum(axis=1)
    ci=np.quantile(partial[den>0]/den[den>0],[.025,.975])
    return (float(np.nanmean(values)),float(ci[0]),float(ci[1]))


def signals_report(rows,keys,ds,split):
    meta=[]
    flags=defaultdict(list)
    for q in rows:
        info=q["diagnostic"]
        de,by,la=info["deletion"],info["bystander"],info["labels"]
        for f,v in (("tail_delete_consistent_B_A_gain",de["consistent_gain"]),
                    ("bystander_paired_top1_change",by["any_paired_switch"]),
                    ("bystander_A_B_paired_switch",by["paired_AB_switch"]),
                    ("bystander_A_other_paired_switch",by["paired_A_other_switch"]),
                    ("bystander_nonA_winners",by["challenger_category"]),("relabel_semantic_flip",la["semantic_flip"]),
                    ("relabel_single_printed_winner",la["single_printed_key"])):
            flags[f,str(v)].append(q)
    for (feature,value),qs in sorted(flags.items()):
        cnt=Counter("A" if keys[rowkey(r)]==r["a"] else "B" if keys[rowkey(r)]==r["b"] else "other" for r in qs)
        n=len(qs)
        meta.append(dict(dataset=ds,split=split,feature=feature,value=value,n=n,A=cnt["A"],B=cnt["B"],other=cnt["other"],
                         B_rate=cnt["B"]/n,original_error_rate=1-cnt["A"]/n,
                         B_given_A_wrong=cnt["B"]/(n-cnt["A"]) if n!=cnt["A"] else None))
    # All counts below use identical, original 5-way gold labels. Each question
    # has exactly two matched deletion contrasts, two bystander contrasts and four nonidentity relabels.
    edges=[]
    def edge(name,opportunities,events,flags,**extra):
        edges.append(dict(dataset=ds,split=split,event=name,questions=len(rows),
                          opportunities=opportunities,events=events,questions_triggered=flags,**extra))
    for name,inds,diffs in (("head_to_tail",((0,1),(3,4)),"head_to_tail_move"),
                            ("tail_deleted",((1,2),(4,5)),"tail_delete"),
                            ("head_deleted",((0,2),(3,5)),None),
                            ("bystanders_swapped",((0,1),(2,3)),"changes")):
        matches=defaultdict(Counter)
        continuous=[]
        for q in rows:
            info=q["diagnostic"]["bystander" if name=="bystanders_swapped" else "deletion"]
            src=info["winners"]
            seen=Counter()
            for ix,(left,right) in enumerate(inds):
                change=(info[diffs][ix] if diffs else info["B_A_margins"][right]-info["B_A_margins"][left])
                continuous.append(change)
                for typ,eligible,flag in (("top1_change",True,src[left]!=src[right]),
                        ("A_to_B",src[left]==q["a"],src[right]==q["b"]),
                        ("A_to_other",src[left]==q["a"],src[right] not in (q["a"],q["b"])),
                        ("B_passes_A",info["B_A_margins"][left]<=0,info["B_A_margins"][right]>0)):
                    if eligible:
                        matches[typ]["n"]+=1
                        matches[typ]["events"]+=flag
                        seen[typ]+=flag
            for typ,hit in seen.items():
                matches[typ]["qs"]+=hit>0
        for typ,v in matches.items():
            edge(name+"_"+typ,v["n"],v["events"],v["qs"])
        values=np.asarray(continuous)
        edge(name+"_B_A_logit_change",len(values),int((values>0).sum()),None,mean_delta=values.mean(),
             mean_abs_delta=np.abs(values).mean(),median_delta=np.median(values),max_abs_delta=np.max(np.abs(values)))
    lcount=Counter()
    perkey=defaultdict(Counter)
    max_abs=0.
    for q in rows:
        la=q["diagnostic"]["labels"]
        max_abs=max(max_abs,max(abs(v-la["B_A_margins"][0]) for v in la["B_A_margins"][1:]))
        for i,(semantic,display) in enumerate(zip(la["winners"],la["printed_winners"])):
            perkey[display]["win"]+=1
            perkey[display]["nonid"]+=i>0
            if i:
                lcount["flips"]+=semantic!=q["a"]
                lcount["toB"]+=semantic==q["b"]
                lcount["toOther"]+=semantic not in (q["a"],q["b"])
    flags=sum(r["diagnostic"]["labels"]["semantic_flip"] for r in rows)
    edge("nonidentity_relabel_content_changes",4*len(rows),lcount["flips"],flags,max_abs_B_A_change=max_abs)
    key_diffs=[v for r in rows for v in r["diagnostic"]["labels"]["max_abs_logit_change_by_shift"][1:]]
    prob_diffs=[v for r in rows for v in r["diagnostic"]["labels"]["max_abs_probability_change_by_shift"][1:]]
    edge("nonidentity_relabel_any_semantic_logit_change",4*len(rows),sum(v>0 for v in key_diffs),
         sum(max(r["diagnostic"]["labels"]["max_abs_logit_change_by_shift"])>0 for r in rows),
         max_abs_semantic_logit_change=max(key_diffs),max_abs_probability_change=max(prob_diffs))
    edge("nonidentity_relabel_A_to_B",4*len(rows),lcount["toB"],None)
    edge("nonidentity_relabel_A_to_other",4*len(rows),lcount["toOther"],None)
    for key in rows[0]["pool"]:
        edge("displayed_winner_"+key,5*len(rows),perkey[key]["win"],None,nonidentity_count=perkey[key]["nonid"])
    return meta,edges


def evaluate(directory):
    manifest=json.loads((directory/"three_blind_manifest.json").read_text(encoding="utf8"))
    file=directory/"three_blind.jsonl"
    if (manifest["predictions_sha256"]!=digest(file) or manifest["model_sha256"]!=digest(directory/"three_frozen.json")
            or manifest["bundles_sha256"]!=digest(directory/"new_bundles.jsonl") or manifest["source_sha256"]!=digest(Path(__file__))):
        raise ValueError("Blind freeze has changed")
    rows=read(file)
    verify_cohort(rows,False)
    keys=keys_for(directory/"labels.jsonl")
    if set(keys)!={rowkey(r) for r in rows}:
        raise ValueError("Blind assessment identities and keys differ")
    methods,paired,signals,edges=[],[],[],[]
    for ds in [*sorted(DATASETS),"both"]:
        for split in ("confirm","reserve","all"):
            qs=[r for r in rows if (ds=="both" or r["dataset"]==ds) and (split=="all" or r["split"]==split)]
            ys=[keys[rowkey(r)] for r in qs]
            s,e=signals_report(qs,keys,ds,split)
            signals.extend(s)
            edges.extend(e)
            draws=sample_draws(qs)
            cols={}
            original=np.array([r["a"]==y for r,y in zip(qs,ys)])
            for m in MODELS:
                losses,extra=get_losses(qs,ys,m)
                cols[m]=losses
                acc=losses["acc"].astype(bool)
                methods.append(dict(dataset=ds,split=split,method=m,n=len(qs),correct=acc.sum(),original_correct=original.sum(),
                        rescue=np.sum(~original&acc),harm=np.sum(original&~acc),**extra,
                        **{k:float(np.nanmean(v)) if np.isfinite(v).any() else None for k,v in losses.items()}))
            for ref,m in CONTRASTS:
                ra,ma=cols[ref]["acc"].astype(bool),cols[m]["acc"].astype(bool)
                entry=dict(dataset=ds,split=split,reference=ref,method=m,n=len(qs),
                           ref_correct=ra.sum(),correct=ma.sum(),rescue=np.sum(~ra&ma),harm=np.sum(ra&~ma))
                for k in cols[m]:
                    delta=cols[m][k]-cols[ref][k]
                    est,lo,hi=mean_and_ci(delta,draws)
                    entry[k+"_delta"]=est
                    entry[k+"_lo"]=lo
                    entry[k+"_hi"]=hi
                paired.append(entry)
    for file,data in (("three_metrics.csv",methods),("three_paired.csv",paired),
                      ("three_signals.csv",signals),("three_effects.csv",edges)):
        save_table(directory/file,data)
    frozen(directory/"three_evaluation.json",json_bytes(dict(blind_sha256=manifest["predictions_sha256"],
           labels_sha256=digest(directory/"labels.jsonl"),rows=len(rows),
           result_sha256={f:digest(directory/f) for f in ("three_metrics.csv","three_paired.csv","three_signals.csv","three_effects.csv")})))


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("action",choices=("fit","predict","evaluate"))
    ap.add_argument("--out",type=Path,default=OUT)
    args=ap.parse_args()
    {"fit":fit,"predict":predict,"evaluate":evaluate}[args.action](args.out)
    print(args.action,"complete",args.out)
