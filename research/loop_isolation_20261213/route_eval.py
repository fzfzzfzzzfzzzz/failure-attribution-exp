"""Score sealed I and all fixed G/H heads on extra. Training is never imported."""
import os
for key in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS"): os.environ[key]="1"
from collections import defaultdict
import csv,json
from pathlib import Path
import numpy as np
from learned_eval import HERE,LEARNED,SPLITS,sha,records,grouped_intervals
from timeline_eval import read_csv
from frozen_eval import fit_position

DIR=HERE/"routing"
EX=HERE/"extra"
def write(name,rows):
    with (DIR/name).open("w",encoding="utf-8",newline="") as out:
        w=csv.DictWriter(out,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

def panels():
    info=json.loads((DIR/"manifest.json").read_bytes())
    idx={r["qid"]:r for r in records(DIR/"predictions.jsonl",info["predictions_sha256"])}
    assert len(idx)==info["rows"]==697
    native={r["qid"]:r for r in records(HERE/"native_pro.jsonl",json.loads((HERE/"native_pro_audit.json").read_bytes())["predictions_sha256"])}
    assert sha(LEARNED/"manifest.json")==info["sha256"]["learned/manifest.json"]
    meta=json.loads((HERE/"pro/manifest.json").read_bytes())
    pos=fit_position(meta)
    cases=read_csv(LEARNED/"eval/cases.csv")
    ey,en=[{r["qid"]:r for r in records(EX/"local"/(key+".jsonl"),
       json.loads((EX/"local"/(key+"_audit.json")).read_bytes())[key+"_sha256"])} for key in ("labels","native")]
    assert len(en)==len(ey)==18
    for j in range(3):
        path=EX/f"part{j:02}.jsonl"
        for x in records(path,json.loads(path.with_suffix(".json").read_bytes())["sha256"]):
            q=x["qid"]
            label=ey[q]
            order=x["order"]
            assert en[q]["order"]==order==idx[q]["order"] and en[q]["input_ids_sha256"]==x["hash"]
            pr,_=pos(label["framework"],order)
            g=" ".join(label["gold"])
            cases.append(dict(qid=q,arm="full",split="extra",group=label["group"],gold=g,strict_gold=g,
                framework=label["framework"],truncated="1",order=" ".join(order),position=pr,
                **{m:order[int(np.argmax(scores))] for m,scores in x["logits"].items()}))
    for y in cases:
        q=y["qid"]
        r=idx[q]
        split=y["split"]
        assert r["split"]==split and r["use_pointer"]==(r["distance"]>info["threshold"])
        order=y["order"].split()
        assert set(y["gold"].split())<=set(r["order"])
        ix=[r["order"].index(k) for k in order]
        z={m:np.asarray(order)[np.argmax(np.asarray(v)[:,ix],axis=1)].tolist() for m,v in r["scores"].items()}
        if split=="ww": origin=y["D_native_C"]
        elif split=="extra": origin=en[q]["choice"]
        else: origin=native[q]["choice"]
        z.update(native=[origin]*3,tree=[y["tree"]]*3,position=[y["position"]]*3,
                first=[order[0]]*3,last=[order[-1]]*3,anchor=[y["anchor"]]*3)
        if split=="ww": z["D_tree_C"]=[y["D_tree_C"]]*3
        if split=="extra":
            for m in ("raw2","loop2","loop4","context","singleton"): z[m]=[y[m]]*3
        yield y,z,r["use_pointer"],r["distance"]

def evaluate(s,arm,scope,rows,target):
    n=len(rows)
    methods=list(rows[0][1])
    groups=[y["group"] for y,_,_,_ in rows]
    hits=np.array([[[int(v in y[target].split()) for v in p[m]] for m in methods] for y,p,_,_ in rows])
    pairs=[(a,b) for a in ("gate3","gate1","isolated","context_swap","ind1","ind3","pointer")
           for b in ("tree","native","pointer","isolated","ind3","gate1","gate_shared","D_tree_C")
           if a!=b and b in methods]
    ii,jj=[np.asarray([methods.index(k) for k in col]) for col in zip(*pairs)]
    ci,diff=grouped_intervals(groups,hits,ii,jj)
    counts=hits.sum(axis=0)
    mean=counts.mean(axis=-1)
    info=dict(split=s,arm=arm,scope=scope,target=target,n=n,groups=len(set(groups)),to_pointer=sum(int(r[2]) for r in rows))
    sums=[dict(**info,method=m,seed41=counts[i,0],seed42=counts[i,1],seed43=counts[i,2],correct=mean[i],
               accuracy=mean[i]/n,low=ci[0,i,-1],high=ci[1,i,-1]) for i,m in enumerate(methods)]
    diffs=[dict(**info,method=a,baseline=b,delta_pp=100*(mean[ii[j]]-mean[jj[j]])/n,
                low_pp=diff[0,j,-1],high_pp=diff[1,j,-1]) for j,(a,b) in enumerate(pairs)]
    return sums,diffs

def main():
    data=list(panels())
    summ,diff,selected=[],[],[]
    for y,p,route,d in data:
        selected.append(dict(qid=y["qid"],split=y["split"],arm=y["arm"],use_pointer=int(route),distance=d,
                **{m:" ".join(p[m]) for m in ("gate3","gate1","gate_shared","isolated","context_swap")}))
    for s in (*SPLITS,"extra"):
        full=[r for r in data if r[0]["split"]==s and r[0]["arm"]=="full"]
        views=[("full","all",full)]
        if s=="ww":
            views.extend((arm,"all",[r for r in data if r[0]["split"]==s and
                    (r[0]["arm"]==arm or (arm=="pooled" and r[0]["arm"]!="full"))])
                    for arm in ("pooled","hybrid","triage","masprism_top3","dependency"))
        elif s!="extra":
            views.append(("full","uncompressed",[r for r in full if r[0]["truncated"]=="0"]))
        if s=="framework_holdout":
            views.append(("full","macnet",[r for r in full if r[0]["framework"]=="macnet"]))
        for arm,scope,rows in views:
            for t in (("gold",) if s in ("ww","extra") else ("gold","strict_gold")):
                a,b=evaluate(s,arm,scope,rows,t)
                summ.extend(a)
                diff.extend(b)
                if scope=="all" and t=="gold" and arm in ("full","pooled"):
                    print(s,arm,{r["method"]:round(float(r["correct"]),2) for r in a})
    write("summary.csv",summ)
    write("contrasts.csv",diff)
    write("selected.csv",selected)
    audit={str(f.relative_to(HERE)):sha(f) for f in (Path(__file__),DIR/"predictions.jsonl",
         DIR/"summary.csv",DIR/"contrasts.csv",DIR/"selected.csv",LEARNED/"eval/cases.csv")}
    (DIR/"audit.json").write_bytes((json.dumps(audit,indent=2)+"\n").encode())
if __name__=="__main__": main()
