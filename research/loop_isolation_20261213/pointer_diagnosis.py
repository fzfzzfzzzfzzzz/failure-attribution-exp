"""Paired audit of archived heads on identical WW feature tensors. No fitting or tuning."""
import os
for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[key]="1"
import csv,json,math
import numpy as np
import torch
from features import HERE,DATA,inputs,Bank,sha,lines
from learned_eval import grouped_intervals,SEEDS
from route import IndependentPointer,RD
from train import predict

OUT=HERE/"pointer_diagnosis"
ARMS=("hybrid","masprism_top3","triage","dependency")
def write(name,rows):
    with (OUT/name).open("w",encoding="utf-8-sig",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

def main():
    torch.set_num_threads(2)
    OUT.mkdir(exist_ok=True)
    labels=DATA/"eval/ww/cases.csv"
    assert sha(labels)==json.loads((labels.parent/"audit.json").read_bytes())["cases_sha256"]
    with labels.open(encoding="utf-8-sig") as f: panels=list(csv.DictReader(f))
    meta=json.loads((RD/"manifest.json").read_bytes())
    assert sha(RD/"predictions.jsonl")==meta["predictions_sha256"]
    archive={r["qid"]:r for r in lines(RD/"predictions.jsonl") if r["split"]=="ww"}
    assert sha(RD/"competition.csv")==json.loads((RD/"competition_audit.json").read_bytes())["files"]["competition.csv"]
    with (RD/"competition.csv").open(encoding="utf-8-sig") as f:
        shared={(r["qid"],r["arm"],int(r["seed"])):r for r in csv.DictReader(f)
                if r["split"]=="ww" and r["method"]=="pointer" and r["arm"] in ARMS}
    bank=Bank(inputs(),"ww","cpu")
    idx={r["qid"]:i for i,r in enumerate(bank.rows)}
    assert len(panels)==670 and len(idx)==134 and set(idx)==set(archive)
    orig=predict(IndependentPointer(),bank)
    trained=[]
    for seed in SEEDS:
        key=f"isolated_{seed}"
        path=RD/"weights"/(key+".pt")
        assert sha(path)==meta["models"][key]["sha256"]
        m=IndependentPointer()
        m.load_state_dict(torch.load(path,map_location="cpu",weights_only=True))
        trained.append(predict(m,bank))
    result=[]
    stress=[]
    bypos=[]
    for x in panels:
        q=x["qid"]
        i=idx[q]
        keys=bank.rows[i]["order"]
        assert keys==archive[q]["order"]
        keep=x["order"].split()
        jj=[keys.index(k) for k in keep]
        g=x["gold"]
        def win(z,slots):
            return keys[max(slots,key=lambda j:z[j])]
        base=win(orig[i],jj)
        base0=win(orig[i],range(len(keys)))
        for seed,z,old in zip(SEEDS,trained,archive[q]["scores"]["isolated"],strict=True):
            p=win(z[i],jj)
            p0=win(z[i],range(len(keys)))
            assert p==win(old,jj) and p0==win(old,range(len(keys)))
            y=dict(qid=q,group=x["group"],arm=x["arm"],seed=seed,retained=int(g in keep),
                 orig=int(base==g),tuned=int(p==g),orig_full=int(base0==g),tuned_full=int(p0==g),
                 orig_lost=int(base0==g and g not in keep),tuned_lost=int(p0==g and g not in keep),
                 orig_recovered=int(base0!=g and base==g),tuned_recovered=int(p0!=g and p==g),
                 gain=int(p==g and base!=g),loss=int(p!=g and base==g),
                 wrong_earlier=int(g in keep and p<g),wrong_later=int(g in keep and p>g),
                 loss_earlier=int(base==g and p<g),loss_later=int(base==g and p>g),
                 orig_vs_batched=int(base!=x["context"]),tuned_vs_archive=int(p!=win(old,jj)))
            for k in ("orig","tuned"):
                assert y[k]==y[k+"_full"]-y[k+"_lost"]+y[k+"_recovered"]
            result.append(y)
            if x["arm"] in ARMS and len(keep)>1 and g in keep:
                c=shared[q,x["arm"],seed]
                bypos.append(dict(qid=q,group=x["group"],seed=seed,arm=x["arm"],size=len(keep),
                        rank=keep.index(g)+1,position=("early" if g==keep[0] else "late" if g==keep[-1] else "middle"),
                        orig=int(base==g),tuned=int(p==g),shared=int(c["C_hit"]),D_tree=int(x["D_tree_C"]==g),
                        D_native=int(x["D_native_C"]==g)))
            if x["arm"]=="masprism_top3" and g in keep:
                assert 2<=len(keep)<=3 and keys==sorted(keys) and keep==sorted(keep)
                size=len(keep)-1
                gi=keys.index(g)
                def random_hit(v):
                    # Exactly integrate over all equal-sized menus retaining the same gold.
                    # A tied distractor with a smaller ID wins the tie.
                    below=[t for t in range(len(keys)) if (v[t],-t)<(v[gi],-gi)]
                    a=sum(t<gi for t in below)
                    b=len(below)-a
                    left=keep.index(g)
                    right=size-left
                    return (math.comb(len(below),size)/math.comb(len(keys)-1,size),
                        math.comb(a,left)*math.comb(b,right)/(math.comb(gi,left)*math.comb(len(keys)-gi-1,right)))
                ro,mo=random_hit(orig[i])
                rt,mt=random_hit(z[i])
                stress.append(dict(qid=q,group=x["group"],seed=seed,k=len(keep),rank=keep.index(g)+1,
                        orig=int(base==g),tuned=int(p==g),random_orig=ro,random_tuned=rt,
                        matched_orig=mo,matched_tuned=mt,both_wrong=int(p0!=g and base0!=g),
                        neither_kept=int(p0 not in keep and base0 not in keep),
                        orig_choice=keep.index(base)+1,tuned_choice=keep.index(p)+1))
    summary=[]
    for arm in ("full",*ARMS,"pooled","without_masprism"):
        arms={"pooled":ARMS,"without_masprism":set(ARMS)-{"masprism_top3"}}.get(arm,(arm,))
        z=[r for r in result if r["arm"] in arms]
        for retained in (False,True):
            if retained and arm=="full": continue
            rr=[r for r in z if r["retained"] or not retained]
            sub=rr[::len(SEEDS)]
            assert all([(r["qid"],r["arm"]) for r in rr[j::3]]==[(r["qid"],r["arm"]) for r in sub] for j in range(3))
            hit=np.array([[r["tuned"],r["orig"]] for r in rr],float).reshape(-1,3,2).transpose(0,2,1)
            _,ci=grouped_intervals([r["group"] for r in sub],hit,[0],[1])
            fields={k:sum(r[k] for r in rr)/3 for k in list(rr[0])[4:]}
            summary.append(dict(arm=arm,scope="retained" if retained else "all",n=len(sub),groups=len(set(r["group"] for r in sub)),
                   **fields,delta_pp=100*(fields["tuned"]-fields["orig"])/len(sub),
                   lo=ci[0,0,-1],hi=ci[1,0,-1]))
    write("paired.csv",summary)
    write("transitions.csv",result)
    write("matched_cases.csv",stress)
    assert len(stress)==81*3
    comparisons=[]
    for label,rs in [("retained",stress)]+[(f"gold_at_{k}",[r for r in stress if r["rank"]==k]) for k in range(1,4)]:
        keys=("orig","tuned","random_orig","random_tuned","matched_orig","matched_tuned")
        x=np.array([[r[k] for k in keys] for r in rs]).reshape(-1,3,len(keys)).transpose(0,2,1)
        values=np.stack((x[:,1]-x[:,0],x[:,3]-x[:,2],x[:,5]-x[:,4],np.zeros_like(x[:,0])),axis=1)
        ids=[r["group"] for r in rs[::3]]
        _,ci=grouped_intervals(ids,values,[0,1,2,0,0],[3,3,3,1,2])
        for j,(name,u,v) in enumerate([("actual",0,3),("random",1,3),("time_matched",2,3),
                                     ("actual_minus_random",0,1),("actual_minus_time_matched",0,2)]):
            row=dict(scope=label,comparison=name,n=len(ids),groups=len(set(ids)),
                     orig=x[:,2*j].mean() if j<3 else "",tuned=x[:,2*j+1].mean() if j<3 else "",
                     delta_pp=100*(values[:,u]-values[:,v]).mean(),lo=ci[0,j,-1],hi=ci[1,j,-1])
            comparisons.append(row)
            if label=="retained" or j==0:
                print(label,name,len(ids),*[round(float(row[k]),4) if row[k]!="" else "" for k in ("orig","tuned","delta_pp","lo","hi")])
    for subset in ("both_wrong","neither_kept"):
        rs=[r for r in stress if r[subset]]
        print(subset,len(rs)/3,sum(r["orig"] for r in rs)/3,sum(r["tuned"] for r in rs)/3)
    write("matched.csv",comparisons)
    positions=[]
    for arm in (*ARMS,"pooled","masprism_exact3"):
        for pos in ("early","middle","late"):
            rs=[r for r in bypos if r["position"]==pos and (arm=="pooled" or arm==r["arm"] or
                (arm=="masprism_exact3" and r["arm"]=="masprism_top3" and r["size"]==3))]
            if not rs: continue
            ids=[r["group"] for r in rs[::3]]
            methods=("tuned","orig","shared","D_tree","D_native")
            scores=np.asarray([[r[k] for k in methods] for r in rs]).reshape(-1,3,5).transpose(0,2,1)
            _,ci=grouped_intervals(ids,scores,[0],[1])
            positions.append(dict(arm=arm,position=pos,n=len(ids),groups=len(set(ids)),
                         **{k:scores[:,i].sum()/3 for i,k in enumerate(methods)},
                         delta_pp=100*(scores[:,0]-scores[:,1]).mean(),lo=ci[0,0,-1],hi=ci[1,0,-1]))
    write("by_position.csv",positions)
    support=[]
    for split in ("train","dev"):
        root=HERE/"pro"/split
        expected=json.loads((root.parent/"manifest.json").read_bytes())["partitions"][split]
        for kind in ("inputs","labels"):
            assert sha(root/(kind+".jsonl"))==expected[kind+"_sha256"]
        xs={r["qid"]:list(r["menu"]) for r in lines(root/"inputs.jsonl")}
        ys=lines(root/"labels.jsonl")
        for y in ys:
            g=set(y["gold"])
            neg=set(xs[y["qid"]])-g
            assert neg
            support.append(dict(split=split,multi=int(len(g)>1),
                     two_earlier=int(any(sum(j<i for j in neg)>=2 for i in g)),
                     two_later=int(any(sum(j>i for j in neg)>=2 for i in g)),
                     one_each=int(any(min(neg)<i<max(neg) for i in g))))
    write("support.csv",[dict(split=s,n=sum(r["split"]==s for r in support),
                    **{k:sum(r[k] for r in support if r["split"]==s) for k in ("multi","two_earlier","two_later","one_each")})
                    for s in ("train","dev")])
    print("Verified",len(result),"decisions")
    for r in summary:
        if r["scope"]=="all" or r["arm"]=="masprism_top3":
            print(r["arm"],r["scope"],{k:round(v,2) for k,v in r.items() if k not in ("arm","scope")})
if __name__=="__main__": main()
