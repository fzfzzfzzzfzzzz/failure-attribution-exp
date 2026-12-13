"""Post-run, descriptive margin diagnostics. No tuning or alternative weight search."""
import csv
import json
from collections import Counter
from statistics import mean
from evaluate import HERE, ARMS, load_archive, load_residuals


RUN=HERE/"run"


def main():
    labels,views,_=load_archive()
    res,_=load_residuals(RUN/"residuals.jsonl",views,json.loads((RUN/"protocol.json").read_bytes())["ww"])
    evidence={x["id"]:x for x in map(json.loads,(RUN/"index.jsonl").read_bytes().splitlines())}
    audit=[]
    for item in labels:
        q=item["qid"]
        g=item["gold"]
        f=views[q]["full"]
        z=dict(zip(f["order"],f["tree"]["logits"],strict=True))
        def correction(k,which="r"):
            return res.get(q,{}).get(k,{}).get(which,0.)
        def source(k):
            row=res.get(q,{}).get(k)
            return evidence[row["id"]]["source_id"] if row else ""
        for a in ARMS:
            keep=views[q][a]["order"]
            ours={s:z[s]+correction(s) for s in keep}
            new=max(keep,key=ours.get)
            b=max(keep,key=z.get)
            if g not in keep or len(keep)==1:
                continue
            best_wrong=max((k for k in keep if k!=g),key=z.get)
            actual_diff=correction(g)-correction(best_wrong)
            mismatch_diff=correction(g,"control")-correction(best_wrong,"control")
            active=res.get(q,{})
            recoverable=all(z[g]+int(g in active) >= z[k]-int(k in active) for k in keep if k!=g)
            margin=z[g]-z[best_wrong]
            audit.append(dict(arm=a,qid=q,gold=g,b=b,ours=new,rival=best_wrong,
                gold_checked=int(g in active),rival_checked=int(best_wrong in active),
                gold_source=source(g),rival_source=source(best_wrong),
                b_margin=margin, r_gold=correction(g),r_rival=correction(best_wrong),
                same_pair_margin_delta=actual_diff,control_delta=mismatch_diff,
                margin_new=ours[g]-max(v for k,v in ours.items() if k!=g),
                correctable_bound=int(recoverable)))
    with (RUN/"margins.csv").open("w",encoding="utf-8-sig",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=list(audit[0]))
        writer.writeheader()
        writer.writerows(audit)
    for a in ARMS:
        wrong=[x for x in audit if x["arm"]==a and x["b"]!=x["gold"]]
        active=[x for x in wrong if x["gold_checked"] or x["rival_checked"]]
        print(a,dict(eligible_wrong=len(wrong),both_checked=sum(x["gold_checked"] and x["rival_checked"] for x in wrong),
            either_checked=len(active),gold_checked=sum(x["gold_checked"] for x in wrong),
            possible=sum(x["correctable_bound"] for x in wrong),
            improved=sum(x["same_pair_margin_delta"]>0 for x in active),
            worsened=sum(x["same_pair_margin_delta"]<0 for x in active),
            fixed=sum(x["gold"]==x["ours"] for x in wrong),
            mean_delta=round(mean(x["same_pair_margin_delta"] for x in active),4)))
    print(next(x for x in audit if x["qid"].endswith("generated-0048") and x["arm"]=="hybrid"))


if __name__=="__main__":
    main()
