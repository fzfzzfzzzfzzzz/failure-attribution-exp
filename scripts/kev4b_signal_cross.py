"""Matched original/reverse single omissions: fit on old tasks and test blind hypotheses."""
import argparse
from collections import Counter
import hashlib
import json

import numpy as np
from scipy.special import expit, logsumexp, softmax
from scipy.stats import binomtest, fisher_exact

from kev4b_signal_analysis import auc, gold_table, optimize
from kev4b_signal_design import OLD, OUT, dump, frozen, load_scores, main_plan, read, rowkey, rows_for


DIR = OUT / "crossed"
METHODS = ("one", "two", "mask", "real", "full12")
L2 = .1


def score_order(ids, z):
    return min(range(len(ids)), key=lambda i: (-z[i], ids[i]))


def features(r, cache):
    ids = [c["id"] for c in r["candidates"]]
    plan = main_plan(ids)
    def aligned(order):
        m = cache[tuple(order)]
        z = dict(zip(m["order"], m["logits"], strict=True))
        return np.array([z.get(c, -np.inf) for c in ids])
    full = np.array([aligned(o) for o in plan["full"][:12]])
    a = score_order(ids, full[0])
    rivals = np.array([min((j for j in range(5) if j != i), key=lambda j: (-full[0,j], ids[j])) for i in range(5)])
    ix = np.arange(5)
    def margins(z):
        # Each surviving candidate versus the best OTHER surviving identity.
        return np.array([v - np.max(np.delete(z,i)) for i,v in enumerate(z)])
    def full_features(z):
        m = np.array([margins(v) for v in z])
        p = softmax(z, axis=1)
        winners = [score_order(ids,v) for v in z]
        return ([np.mean(m[:,a]), np.std(m[:,a]), np.mean(np.array(winners) != a)],
                np.column_stack((m.mean(axis=0), p.mean(axis=0), np.mean(z > z[:,rivals],axis=0))))
    p = softmax(full[0])
    rank = sorted(ix,key=lambda i:(-full[0,i],ids[i]))
    raw = ([full[0,a]-full[0,rank[1]], -float(p@np.log(p))],
           np.column_stack((full[0]-full[0].max(), [rank.index(i) for i in ix])))
    def extend(base, extra):
        return (base[0] + extra[0], np.column_stack((base[1], extra[1])))
    blocks = {"one":raw, "two":extend(raw,full_features(full[:2])), "full12":extend(raw,full_features(full))}
    marks = {}
    for method in ("mask", "real"):
        doubled, avg, worst, pair_wins, pair_margin = [], [], [], [], []
        for i in range(5):
            both_lost, both_margins, passes, gaps = [], [], [], []
            for j in ix:
                if j == i:
                    continue
                zpair = []
                for h in (0,1):
                    if method == "mask":
                        z = full[h].copy()
                        z[j] = -np.inf
                    else:
                        z = aligned([c for c in plan["full"][h] if c != ids[j]])
                    zpair.append(z)
                cm = [margins(z)[i] for z in zpair]
                both_lost.append(all(score_order(ids,z) != i for z in zpair))
                both_margins.append(cm)
                if j != rivals[i]:
                    gap = [z[i]-z[rivals[i]] for z in zpair]
                    passes.append(min(gap)>0)
                    gaps.append(min(gap))
            doubled.append(float(np.mean(both_lost)))
            avg.append(float(np.mean(both_margins)))
            worst.append(float(np.mean(np.max(both_margins,axis=1))))
            pair_wins.append(float(np.mean(passes)))
            pair_margin.append(float(np.mean(gaps)))
        marks[method] = round(4*doubled[a])
        blocks[method] = extend(blocks["two"],([doubled[a], avg[a], worst[a]],
                                np.column_stack((doubled, avg, worst, pair_wins, pair_margin))))
    assert marks["mask"] == 0
    return dict(dataset=r["dataset"],qid=r["qid"],group=r["group"],split=r["split"],ids=ids,a=a,
                repeated=marks["real"],blocks=blocks,perm_mean=softmax(full,axis=1).mean(axis=0))


def questions(part):
    rows = rows_for(part)
    cache = load_scores(part,rows)
    return [features(r,cache[rowkey(r)]) for r in rows]


def fit(qs, labels, method):
    y = np.array([q["ids"].index(labels[rowkey(q)]) for q in qs])
    error = y != [q["a"] for q in qs]
    risk = np.array([q["blocks"][method][0] for q in qs])
    scores = np.array([q["blocks"][method][1] for q in qs])
    def standard(x, axis):
        mu, sd = x.mean(axis=axis), x.std(axis=axis)
        sd = np.where(sd>1e-8,sd,1.)
        return (x-mu)/sd, [mu.tolist(),sd.tolist()]
    x, rx = standard(risk,0)
    z, rz = standard(scores,(0,1))
    n = len(qs)
    def binary(w):
        u = x@w[:-1]+w[-1]
        d = expit(u)-error
        return (np.mean(np.logaddexp(0,u)-error*u) + L2/2*(w[:-1]@w[:-1]) + .0005*w[-1]**2,
                np.r_[x.T@d/n + L2*w[:-1], d.mean()+.001*w[-1]])
    def rank(w):
        u = z@w
        d = softmax(u,axis=1)
        d[np.arange(n),y] -= 1
        return (np.mean(logsumexp(u,axis=1)-u[np.arange(n),y]) + L2/2*(w@w),
                np.einsum("nc,ncf->f",d,z)/n + L2*w)
    return dict(risk_scale=rx,risk=optimize(binary,np.zeros(x.shape[-1]+1)),
                choice_scale=rz,choice=optimize(rank,np.zeros(z.shape[-1])))


def fitted(q, method, m):
    x,z = q["blocks"][method]
    mu,sd = m["risk_scale"]
    w = np.asarray(m["risk"])
    risk = expit(((np.asarray(x)-mu)/sd)@w[:-1]+w[-1])
    mu,sd = m["choice_scale"]
    p = softmax(((z-mu)/sd)@np.asarray(m["choice"]))
    return dict(risk=float(risk),p=p.tolist(),answer=q["ids"][score_order(q["ids"],p)])


def interval(d):
    d = np.array(d,float)
    rng = np.random.default_rng(20261201)
    draws = rng.integers(len(d),size=(10000,len(d)))
    return [round(float(v),6) for v in (d.mean(),*np.quantile(d[draws].mean(axis=1),[.025,.975]))]


def summarize(rows, labels):
    def flag(y):
        subset = [r for r in rows if (r["repeated"]>0)==y]
        return [sum(r["A"]!=labels[rowkey(r)] for r in subset),len(subset)]
    high,low = flag(True),flag(False)
    groups = dict(repeated=high,stable=low)
    groups["original_gap_strata"]={}
    for band in ("low","high"):
        part=[r for r in rows if r["gap_band"]==band]
        groups["original_gap_strata"][band]={
            k:[sum(r["A"]!=labels[rowkey(r)] for r in part if (r["repeated"]>0)==val),
               sum((r["repeated"]>0)==val for r in part)]
            for k,val in (("repeated",True),("stable",False))}
    if high[1] and low[1]:
        table=[[high[0],high[1]-high[0]],[low[0],low[1]-low[0]]]
        groups["fisher_two_sided"] = float(fisher_exact(table).pvalue)
        ph,pl=high[0]/high[1],low[0]/low[1]
        h=binomtest(*high).proportion_ci(.95,method="wilson")
        l=binomtest(*low).proportion_ci(.95,method="wilson")
        groups["error_rate_difference"]=[ph-pl, ph-pl-np.hypot(ph-h.low,l.high-pl),
                                        ph-pl+np.hypot(h.high-ph,pl-l.low)]
    err=np.array([r["A"]!=labels[rowkey(r)] for r in rows])
    per = {}
    by = {}
    for name in (*METHODS,"raw","mean12"):
        ok = np.array([r[name]["answer"]==labels[rowkey(r)] for r in rows])
        p = np.array([r[name]["p"][r["ids"].index(labels[rowkey(r)])] for r in rows])
        risk = np.clip([r[name]["risk"] for r in rows],1e-12,1-1e-12)
        nll=-np.log(np.where(err,risk,1-risk))
        choice_nll=-np.log(np.clip(p,1e-12,1.))
        by[name]=dict(correct=int(ok.sum()),rescued=int((err&ok).sum()),harmed=int((~err&~ok).sum()),
                      risk_auc=auc(risk,err),risk_nll=nll.mean(),choice_nll=choice_nll.mean())
        per[name] = (ok.astype(int),nll,choice_nll)
    comp = {}
    for ref in ("one","two","mask","full12","raw","mean12"):
        a,b=per["real"],per[ref]
        d=a[0]-b[0]
        ds=np.count_nonzero(d)
        comp[ref]=dict(accuracy=interval(d), risk_nll=interval(a[1]-b[1]),choice_nll=interval(a[2]-b[2]),
                       exact_accuracy_p=binomtest(np.count_nonzero(d>0),ds,.5).pvalue if ds else 1.)
    return dict(n=len(rows),groups=groups,methods=by,real_minus_reference=comp)


def main(action):
    DIR.mkdir(exist_ok=True,parents=True)
    model=DIR/"frozen.json"
    preds=DIR/"blind.jsonl"
    if action=="fit":
        qs=questions("old")
        labels=gold_table(OLD/"labels.jsonl")
        models={}
        for ds in sorted({q["dataset"] for q in qs}):
            train=[q for q in qs if q["dataset"]==ds]
            models[ds]={m:fit(train,labels,m) for m in METHODS}
            models[ds]["original_gap_median"]=float(np.median([q["blocks"]["one"][0][0] for q in train]))
        frozen(model,dump([models]))
    elif action=="predict":
        models=read(model)[0]
        out=[]
        for q in questions("new"):
            ids,a = q["ids"],q["a"]
            z=q["blocks"]["one"][1][:,0]
            d={k:q[k] for k in ("dataset","qid","group","split","ids","repeated")}
            d["A"]=ids[a]
            d["gap_band"]="low" if q["blocks"]["one"][0][0]<=models[q["dataset"]]["original_gap_median"] else "high"
            for m in METHODS:
                d[m]=fitted(q,m,models[q["dataset"]][m])
            for m,p in (("raw",softmax(z)),("mean12",q["perm_mean"])):
                d[m]=dict(p=p.tolist(),risk=float(1-p[a]),answer=ids[score_order(ids,p)])
            out.append(d)
        assert Counter((r["dataset"],r["split"]) for r in out)=={(d,s):n for d in models for s,n in (("confirm",64),("reserve",32))}
        frozen(preds,dump(out))
        frozen(DIR/"blind.sha256",hashlib.sha256(preds.read_bytes()).hexdigest().encode())
    else:
        assert hashlib.sha256(preds.read_bytes()).hexdigest()==(DIR/"blind.sha256").read_text()
        rows=read(preds)
        labels=gold_table(OUT/"labels.jsonl")
        report={d:{s:summarize([r for r in rows if r["dataset"]==d and (s=="all" or r["split"]==s)],labels)
                   for s in ("all","confirm","reserve")} for d in sorted({r["dataset"] for r in rows})}
        frozen(DIR/"evaluation.json",(json.dumps(report,indent=2,allow_nan=False)+"\n").encode())
    print(action,DIR,flush=True)


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("action",choices=("fit","predict","evaluate"))
    main(ap.parse_args().action)
