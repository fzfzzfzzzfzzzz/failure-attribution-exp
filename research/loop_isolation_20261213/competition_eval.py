"""Matched-menu causal readout test. Group inference by traces, never by seed or pair."""
import io,csv,hashlib,json,zipfile
from collections import defaultdict
import torch
import numpy as np
from features import Bank,inputs,DATA,HERE,OUT,sha,dump,lines
from readout import Pointer,SEEDS
from route import IndependentPointer,recover,RD
from learned_eval import grouped_intervals

def write(name,rows):
    with (RD/name).open("w",encoding="utf-8",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

def pairs(before,after,order):
    idx=np.triu_indices(len(order),1)
    a=np.subtract.outer(before,before)[idx]
    b=np.subtract.outer(after,after)[idx]
    x=order[int(np.argmax(before))]
    y=order[int(np.argmax(after))]
    return dict(B=x,C=y,switch=int(x!=y),pairs=len(a),flips=int((a*b<0).sum()),
                large_flips=int(((a*b<0)&(np.minimum(abs(a),abs(b))>.001)).sum()),
                max_abs=float(np.max(abs(after-before))),max_gap=float(np.ptp(after-before)))

def load_queries():
    data={}
    for i in range(3):
        f=DATA/f"menu{i}.zip"
        a=json.loads(f.with_suffix(".json").read_bytes())
        assert a["index"]==i and sha(f)==a["sha256"] and a["menus"]==sha(DATA/"remove.jsonl")
        assert a["script"]==sha(HERE/"competition.py") and a["protocol"]==sha(DATA/"protocol.json")
        with zipfile.ZipFile(f) as archive:
            for x in a["rows"]:
                q=x["qid"]
                assert q not in data
                raw=archive.read(q+".npy")
                assert hashlib.sha256(raw).hexdigest()==x["sha256"]
                v=torch.from_numpy(np.load(io.BytesIO(raw),allow_pickle=False)).float()
                assert v.shape==(len(x["views"]),2560) and v.isfinite().all()
                data[q]=dict(zip(x["views"],v))
    assert len(data)==545
    return data

def summary(items):
    summ=[]
    for s in sorted(set(r["split"] for r in items)):
        for arm in ("drop_one","pooled","hybrid","masprism_top3","triage","dependency","reverse_drop_first"):
            for m in sorted(set(r["method"] for r in items)):
                rows=[r for r in items if r["split"]==s and r["method"]==m and
                      (arm==r["arm"] or (arm=="pooled" and r["arm"] not in ("drop_one","reverse_drop_first")))]
                if not rows: continue
                seeds=len(set(r["seed"] for r in rows))
                n=len(rows)//seeds
                keep=[r for r in rows if r["protected"]]
                tally={k:sum(int(r[k]) for r in rows)/seeds for k in (
                   "pairs","flips","large_flips","A_hit","B_hit","C_hit","switch","gain","loss","batch_switch")}
                summ.append(dict(split=s,arm=arm,method=m,n=n,seeds=seeds,protected=len(keep)/seeds,
                    protected_switch=sum(r["switch"] for r in keep)/seeds,**tally,
                    changed_gaps=sum(r["max_gap"]>.001 for r in rows)/seeds,
                    max_abs=max(r["max_abs"] for r in rows),max_gap=max(r["max_gap"] for r in rows)))
    return summ

@torch.no_grad()
def main():
    torch.set_num_threads(2)
    records=inputs()
    with (OUT/"eval/cases.csv").open(encoding="utf-8-sig") as f:
        ys={r["qid"]:r for r in csv.DictReader(f) if r["arm"]=="full"}
    decisions=load_queries()
    requests={r["qid"]:r["menus"] for r in lines(DATA/"remove.jsonl")}
    pred={r["qid"]:r for r in lines(RD/"predictions.jsonl")}
    single={}
    for i in range(3):
        path=DATA/f"single{i}.zip"
        assert sha(path)==json.loads(path.with_suffix(".json").read_bytes())["sha256"]
        with zipfile.ZipFile(path) as f:
            for key in f.namelist():
                single[key[:-4]]=torch.from_numpy(np.load(io.BytesIO(f.read(key)),allow_pickle=False)).float()
    models=[("tree",0,Pointer().eval())]
    for seed in SEEDS:
        net=IndependentPointer()
        pt=RD/"weights"/f"isolated_{seed}.pt"
        assert sha(pt)==json.loads((RD/"manifest.json").read_bytes())["models"][pt.stem]["sha256"]
        net.load_state_dict(torch.load(pt,weights_only=True,map_location="cpu"))
        models.extend([("pointer",seed,recover("pointer",seed,"cpu")),("isolated",seed,net.eval())])
    cases=[]
    gap=0.
    for s in ("ww","test","framework_holdout"):
        bank=Bank(records,s,"cpu")
        for i,r in enumerate(bank.rows):
            q,k=r["qid"],len(r["order"])
            order=r["order"]
            gold=set(ys[q]["gold"].split())
            ctx=bank.batch([i])[0]
            gap=max(gap,float((ctx[2][0]-decisions[q]["full"]).abs().max()))
            for m,seed,net in models:
                def scores(query,opts,context,slots):
                    a=net(None,opts[None],query[None],context[None],None,torch.as_tensor([slots]))[0].numpy()
                    assert np.isfinite(a).all()
                    return a
                full=scores(decisions[q]["full"],ctx[1][0],ctx[3][0],list(range(k)))
                ref=r["logits"]["tree"] if m=="tree" else pred[q]["scores"][m][SEEDS.index(seed)]
                assert max(abs(np.subtract(ref,full)))<1e-4 and np.argmax(ref)==np.argmax(full)
                def log(arm,keep,z,b,c,batch=False):
                    a=order[int(np.argmax(z))]
                    check=pairs(b,c,keep)
                    before=int(check["B"] in gold)
                    after=int(check["C"] in gold)
                    cases.append(dict(qid=q,group=ys[q]["group"],split=s,arm=arm,method=m,seed=seed,
                               A=a,protected=int(a in keep),A_hit=int(a in gold),B_hit=before,C_hit=after,
                               gain=int(after>before),loss=int(after<before),batch_switch=int(batch),**check))
                for arm,keep in requests[q].items():
                    slots=[order.index(v) for v in keep]
                    query=decisions[q][arm]
                    opts=ctx[1][0]
                    if m=="isolated":
                        query=torch.full_like(query,torch.nan)
                        masked=torch.full_like(opts,torch.nan)
                        masked[slots]=opts[slots]
                        opts=masked
                    out=scores(query,opts,ctx[3][0],slots)
                    log(arm,keep,full,full[slots],out)
                if s=="ww" and m=="isolated":
                    v=single[q]
                    q0=torch.full_like(v[0],torch.nan)
                    z=scores(q0,v[k:2*k],v[2*k],list(range(k)))
                    out=scores(q0,v[2*k+1:-1],v[-1],list(range(k-1)))
                    log("reverse_drop_first",order[1:][::-1],z,z[1:][::-1],out,np.argmax(z)!=np.argmax(full))
    assert gap==0,gap
    write("competition.csv",cases)
    tab=summary(cases)
    write("competition_summary.csv",tab)
    contrasts=[]
    for split,arm in [("ww","pooled"),("ww","drop_one"),("test","drop_one"),("framework_holdout","drop_one")]:
        groups=defaultdict(dict)
        for r in cases:
            if r["split"]!=split or r["arm"]=="reverse_drop_first": continue
            if (arm=="pooled")==(r["arm"]=="drop_one"): continue
            groups[r["qid"],r["arm"],r["group"]][r["method"],r["seed"]]=r
        ids=[x[-1] for x in groups]
        for metric in ("C_hit","switch","gap_change"):
            def value(r):
                return int(r["max_gap"]>.001) if metric=="gap_change" else r[metric]
            v=np.array([[[value(z[m,k]) for k in SEEDS] for m in ("isolated","pointer")] for z in groups.values()])
            _,ci=grouped_intervals(ids,v,[0],[1])
            contrasts.append(dict(split=split,arm=arm,metric=metric,n=len(ids),groups=len(set(ids)),
                                 isolated=v[:,0].mean(),pointer=v[:,1].mean(),
                                 delta_pp=100*(v[:,0]-v[:,1]).mean(),low_pp=ci[0,0,-1],high_pp=ci[1,0,-1]))
    write("competition_contrasts.csv",contrasts)
    dump(RD/"competition_audit.json",dict(n_queries=len(decisions),full_replay_max=gap,
            script=sha(HERE/"competition_eval.py"),inputs=sha(DATA/"remove.jsonl"),
            files={f.name:sha(f) for f in RD.glob("competition*.csv")},
            units="counts averaged by seed; protected conditions on the original winner remaining eligible"))
    for r in tab:
        if r["arm"] in ("pooled","drop_one","reverse_drop_first"): print(r,flush=True)
if __name__=="__main__": main()
