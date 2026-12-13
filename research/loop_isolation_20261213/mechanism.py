"""Controlled inference from locked weights, seed 41. Never trains a model."""
import csv,json
from collections import defaultdict
from pathlib import Path
from itertools import combinations
import torch
import numpy as np
from features import Bank,inputs,OUT,SPLITS,lines,sha,dump
from readout import create
from train import predict
from learned_eval import D,ARMS,grouped_intervals

def weights(method):
    meta=json.loads((OUT/"manifest.json").read_bytes())
    key=method+"_41"
    f=OUT/"weights"/(key+".pt")
    assert sha(f)==meta["models"][key]["sha256"]
    model=create(method)
    model.load_state_dict(torch.load(f,weights_only=True,map_location="cpu"))
    return model.eval()

def save(name,rows):
    with (OUT/name).open("w",encoding="utf-8",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

@torch.no_grad()
def menu_checks(model,bank,pred):
    """Actually rebuild candidate tensors, replacing unseen branches and the shared query by NaN."""
    xs={x["qid"]:x["short"] for x in lines(D/"inputs.jsonl")}
    per=[]
    for i,row in enumerate(bank.rows):
        q,order=row["qid"],row["order"]
        args,_=bank.batch([i])
        steps,opts,shared,context,valid,full=args
        z=model(*args)[0].numpy()
        saved=pred[q]["scores"]["ind3"][0]
        assert np.max(np.abs(z-saved))<1e-4
        menus={"reverse":order[::-1], **{a:xs[q][a] for a in ARMS}}
        for j in range(len(order)):
            menus["delete_"+order[j]]=order[:j]+order[j+1:]
        for arm,keep in menus.items():
            ids=[order.index(t) for t in keep]
            edited=torch.full_like(opts,torch.nan)
            edited[:,ids]=opts[:,ids]
            reread=model(steps,edited,torch.full_like(shared,torch.nan),context,valid,full[:,ids])[0].numpy()
            assert np.isfinite(reread).all()
            old=z[ids]
            diff=reread-old
            flips=int(np.sum(np.triu((old[:,None]-old)*(reread[:,None]-reread)<0,k=1)))
            def winner(a):
                return min(keep[j] for j in np.flatnonzero(a==a.max()))
            per.append(dict(qid=q,arm=arm,kind=("delete_one" if arm.startswith("delete_") else arm),
                    k=len(keep),protected=int(order[int(z.argmax())] in keep),
                    old=winner(old),new=winner(reread),switch=int(winner(old)!=winner(reread)),
                    pairs=len(keep)*(len(keep)-1)//2,flips=flips,
                    max_abs=float(abs(diff).max()),max_gap=float(np.ptp(diff))))
    save("recompute.csv",per)
    report=[]
    for arm in ("reverse","delete_one",*ARMS,"pooled_shortlists"):
        panel=[r for r in per if r["kind"]==arm or (arm=="pooled_shortlists" and r["kind"] in ARMS)]
        report.append(dict(arm=arm,n=len(panel),
             **{k:sum(r[k] for r in panel) for k in ("protected","switch","pairs","flips")},
             **{k:max(r[k] for r in panel) for k in ("max_abs","max_gap")}))
    save("recompute_summary.csv",report)
    print(report,flush=True)

def ablate(model,banks,pred):
    variants={"default":{},"wrong_time":{"swap":True},"no_updates":{"rounds":0},"one_pass":{"rounds":1}}
    out=[]
    for s,b in banks.items():
        scores={k:predict(model,b,**kw) for k,kw in variants.items()}
        for i,r in enumerate(b.rows):
            q=r["qid"]
            z=scores["default"][i]
            assert max(abs(np.subtract(z,pred[q]["scores"]["ind3"][0])))<1e-4
            out.append(dict(qid=q,split=s,**{k:r["order"][int(np.argmax(v[i]))] for k,v in scores.items()}))
    save("ablate_cases.csv",out)
    with (OUT/"eval/cases.csv").open(encoding="utf-8-sig") as f:
        ys={r["qid"]:r for r in csv.DictReader(f) if r["arm"]=="full"}
    report=[]
    for s in SPLITS:
        panel=[r for r in out if r["split"]==s]
        groups=[ys[r["qid"]]["group"] for r in panel]
        for target in (["gold"] if s=="ww" else ["gold","strict_gold"]):
            hits=np.array([[int(r[m] in ys[r["qid"]][target].split()) for m in variants] for r in panel])
            _,pci=grouped_intervals(groups,hits[:,:,None],[0]*len(variants),np.arange(len(variants)))
            for j,m in enumerate(variants):
                report.append(dict(split=s,target=target,method=m,n=len(panel),
                          hits=int(hits[:,j].sum()),switch=sum(r[m]!=r["default"] for r in panel),
                          default_minus_variant_pp=100*(hits[:,0]-hits[:,j]).mean(),
                          low_pp=pci[0,j,0],high_pp=pci[1,j,0]))
    save("ablate_summary.csv",report)

def main():
    torch.set_num_threads(2)
    records=inputs()
    banks={s:Bank(records,s,"cpu") for s in SPLITS}
    model=weights("ind3")
    meta=json.loads((OUT/"manifest.json").read_bytes())
    assert sha(OUT/"predictions.jsonl")==meta["predictions_sha256"]
    pred={r["qid"]:r for r in lines(OUT/"predictions.jsonl")}
    menu_checks(model,banks["ww"],pred)
    ablate(model,banks,pred)
    dump(OUT/"mechanism.json",{"seed":41,"implementation":sha(Path(__file__)),
        "predictions_sha256":meta["predictions_sha256"],"weight":meta["models"]["ind3_41"]["sha256"],
        "files":{p.name:sha(p) for p in OUT.glob("*.csv")}})
if __name__=="__main__":
    main()
