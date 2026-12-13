"""Report H, historical native controls and same-format cross-task score transfer."""
import os
for key in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS"): os.environ[key]="1"
import csv,json
from collections import defaultdict
from pathlib import Path
import numpy as np
from learned_eval import LEARNED,HERE,SPLITS,SEEDS,HEADS,grouped_intervals,sha,records
DIR=HERE/"timeline"
VARIANTS=("forward","reverse","direct_joint","forward_joint")
BASES=("tree","position","first","last","native")
METHODS=VARIANTS+HEADS+BASES
PAIRS=[("forward",m) for m in METHODS if m!="forward"]
PAIRS.extend((m,b) for m in ("ind3","trace3","pointer","plain_ind","shared3","forward_joint","direct_joint")
             for b in ("tree","native","position","pointer") if b!=m)
PAIRS.extend([("forward_joint","direct_joint"),("direct_joint","trace3"),("trace3","ind3"),
              ("trace3","plain_ind"),("plain_ind","shared3"),("ind3","shared1")])

def write(name,rows):
    with (DIR/name).open("w",encoding="utf-8",newline="") as out:
        writer=csv.DictWriter(out,fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

def read_csv(path):
    with path.open(encoding="utf-8-sig") as f: return list(csv.DictReader(f))

def inputs():
    g=json.loads((LEARNED/"manifest.json").read_bytes())
    h=json.loads((DIR/"manifest.json").read_bytes())
    assert g["parts"]==h["parts"] and g["seeds"]==h["seeds"]==list(SEEDS)
    assert g["epochs"]==h["epochs"]==10 and g["batch"]==h["batch"]
    assert set(h["heads"])==set(VARIANTS)
    assert all(h["scripts"][k]==g["scripts"][k] for k in ("features.py","readout.py","train.py"))
    rows=records(DIR/"predictions.jsonl",h["predictions_sha256"])
    base=records(LEARNED/"predictions.jsonl",g["predictions_sha256"])
    cases=read_csv(LEARNED/"eval/cases.csv")
    archive=HERE/"native_pro.jsonl"
    assert sha(archive)==json.loads((HERE/"native_pro_audit.json").read_bytes())["predictions_sha256"]
    native={r["qid"]:r for r in map(json.loads,archive.read_bytes().splitlines())}
    assert len(native)==545
    lookup={}
    for r,a in zip(rows,base,strict=True):
        q=r["qid"]
        assert q==a["qid"] and r["order"]==a["order"] and r["split"]==a["split"]
        assert q not in lookup and set(r["scores"])==set(VARIANTS)
        if r["split"]!="ww":
            assert native[q]["order"]==r["order"] and native[q]["split"]==r["split"]
        scores=np.array([{**r["scores"],**a["scores"]}[m] for m in VARIANTS+HEADS])
        assert scores.shape==(len(VARIANTS)+len(HEADS),len(SEEDS),len(r["order"])) and np.isfinite(scores).all()
        lookup[q]=(r["order"],scores)
    assert len(lookup)==679
    out=[]
    for y in cases:
        q=y["qid"]
        order,arr=lookup[q]
        keep=y["order"].split()
        ids=[order.index(k) for k in keep]
        assert ids==sorted(ids) and len(ids)>0
        choices=np.asarray(keep)[arr[:,:,ids].argmax(-1)]
        methods={m:list(z) for m,z in zip(VARIANTS+HEADS,choices)}
        for m in HEADS:
            assert methods[m]==[y[f"{m}_{s}"] for s in SEEDS]
        for m in BASES:
            if m=="native":
                v=y["D_native_C"] if y["split"]=="ww" else native[q]["choice"]
            else: v=y[m]
            assert v in keep
            methods[m]=[v]*len(SEEDS)
        out.append((y,methods))
    return out

def paired(s,arm,scope,rows,target):
    n=len(rows)
    groups=[y["group"] for y,_ in rows]
    z=np.array([[[int(v in y[target].split()) for v in pred[m]] for m in METHODS] for y,pred in rows])
    ii,jj=[np.asarray([METHODS.index(k) for k in col]) for col in zip(*PAIRS)]
    ci,diff=grouped_intervals(groups,z,ii,jj)
    info=dict(split=s,arm=arm,scope=scope,target=target,n=n,groups=len(set(groups)))
    total=z.sum(axis=0)
    avg=total.mean(axis=-1)
    summary=[dict(**info,method=m,seed41=total[i,0],seed42=total[i,1],seed43=total[i,2],
                 correct=avg[i],accuracy=avg[i]/n,low=ci[0,i,-1],high=ci[1,i,-1]) for i,m in enumerate(METHODS)]
    contrasts=[dict(**info,method=m,baseline=b,delta_pp=100*(avg[ii[k]]-avg[jj[k]])/n,
                    low_pp=diff[0,k,-1],high_pp=diff[1,k,-1]) for k,(m,b) in enumerate(PAIRS)]
    return summary,contrasts

def donor_test(s,rows,target):
    # Average over all donors with the same framework and trace length and another group.
    methods=("tree","pointer","ind3","forward","trace3","native","position")
    groups=defaultdict(list)
    for y,p in rows:
        menu=y["order"].split()
        preds=np.asarray([[menu.index(v) for v in p[m]] for m in methods])
        gold=np.array([v in y[target].split() for v in menu],float)
        groups[y["framework"],len(menu)].append((y["group"],preds,gold))
    parts=[]
    for cell in groups.values():
        signatures=np.array([t[0] for t in cell])
        ix=np.array([t[1] for t in cell])
        for group,p,gold in cell:
            eligible=signatures!=group
            if not eligible.any(): continue
            own=gold[p].mean(-1)
            donor=gold[ix[eligible]].mean((0,2))
            parts.append((group,own,donor))
    g,own,donor=zip(*parts)
    result=[]
    for m,a,b in zip(methods,np.mean(own,axis=0),np.mean(donor,axis=0)):
        result.append(dict(split=s,target=target,n=len(g),groups=len(set(g)),method=m,
                           matched=a,other_task=b,delta_pp=100*(a-b)))
    return result

def main():
    allrows=inputs()
    sums,diffs,transfer=[],[],[]
    for s in SPLITS:
        rows=[r for r in allrows if r[0]["split"]==s and r[0]["arm"]=="full"]
        panels=[("full","all",rows)]
        if s=="ww":
            panels.append(("pooled","all",[r for r in allrows if r[0]["arm"]!="full"]))
        else:
            panels.append(("full","truncated=0",[r for r in rows if r[0]["truncated"]=="0"]))
        if s=="framework_holdout":
            panels.append(("full","macnet",[r for r in rows if r[0]["framework"]=="macnet"]))
        for target in (("gold",) if s=="ww" else ("gold","strict_gold")):
            transfer+=donor_test(s,rows,target)
            for arm,scope,panel in panels:
                x,y=paired(s,arm,scope,panel,target)
                sums+=x
                diffs+=y
                if scope=="all": print(s,arm,target,{r["method"]:round(r["correct"],2) for r in x})
    write("summary.csv",sums)
    write("contrasts.csv",diffs)
    write("cross_task.csv",transfer)
    files=[Path(__file__),DIR/"predictions.jsonl",LEARNED/"predictions.jsonl",LEARNED/"eval/cases.csv",
           HERE/"native_pro.jsonl",DIR/"summary.csv",DIR/"contrasts.csv",DIR/"cross_task.csv"]
    audit=dict(sha256={str(p.relative_to(HERE)):sha(p) for p in files},
            cross_task="Within framework x original K, own accuracy minus expected accuracy using all "
                       "different-group donors' ordinal predictions. Descriptive only, excludes no-donor rows.",
            native="WW D actual native, other panels matched historical native. See native_pro_audit.json.",
            estimation="Per-trace mean over seeds. 10000 paired task-group draws for contrasts, no multiplicity correction.")
    (DIR/"audit.json").write_bytes((json.dumps(audit,indent=2)+"\n").encode())
if __name__=="__main__": main()
