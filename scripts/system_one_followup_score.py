"""Reproduce generation-budget, final confirmation, and actual singleton routing results."""
from collections import defaultdict
import argparse
import hashlib
import json
import statistics
from pathlib import Path

from kev_menu_paired_prepare import read_rows, freeze_rows
from system_one_recovery_score import RUN, key, rank, stat_ci, summary, write_csv


def paired_set(queries, labels, raw, dest):
    ids=set(queries)
    byarm=defaultdict(dict)
    for r in raw:
        k=key(r)
        assert k in ids and k not in byarm[r["method"]]
        assert r["prediction"] is None or r["prediction"] in {c["id"] for c in queries[k]["candidates"]}
        byarm[r["method"]][k]=r
    assert all(set(rows)==ids for rows in byarm.values())
    baseline=byarm["E0"]
    records,metrics=[],[]
    for name,items in sorted(byarm.items()):
        subs=defaultdict(list)
        for k,r in items.items():
            q,g=queries[k],labels[k]
            row=dict(dataset=k[0],qid=k[1],method=name,split=q["split"],gold=sorted(g),
                order=[c["id"] for c in q["candidates"]],prediction=r["prediction"],
                native_id=baseline[k]["prediction"],native_correct=baseline[k]["prediction"] in g,
                base_correct=byarm["E2"][k]["prediction"] in g,base_long_correct=byarm["E2-long"][k]["prediction"] in g,
                correct=r["prediction"] in g,routed=None,seconds=r.get("seconds"),requests=1,
                serial_steps=r.get("serial_steps",r["forwards"]),input_tokens=r["input_tokens"],output_tokens=r["output_tokens"])
            records.append(row)
            for d in (k[0],"ALL"):
                subs[q["split"],d].append(row)
        for (split,ds),rows in sorted(subs.items()):
            met=summary(rows,name,ds,split)
            met.update(rr_long=sum(not r["native_correct"] and r["base_long_correct"] and r["correct"] for r in rows),
                       rr_long_n=sum(not r["native_correct"] and r["base_long_correct"] for r in rows))
            metrics.append(met)
    freeze_rows(dest/"scored.jsonl",records)
    write_csv(dest/"metrics.csv",metrics)
    pairs=[]
    for split in sorted({q["split"] for q in queries.values()}):
        for ds in sorted({"ALL"}|{q["dataset"] for q in queries.values()}):
            keys=[k for k,q in queries.items() if q["split"]==split and ds in (k[0],"ALL")]
            for l,r in [("E0","E2"),("E0","E2-long"),("E2","E2-long"),("E1","E2-long"),("E2-long","E6"),("E0","E6")]:
                if l not in byarm or r not in byarm:
                    continue
                delta=[int(byarm[r][k]["prediction"] in labels[k])-int(byarm[l][k]["prediction"] in labels[k]) for k in keys]
                lo,hi=stat_ci(delta,[k[0] for k in keys])
                pairs.append(dict(split=split,dataset=ds,left=l,right=r,n=len(keys),fixed=delta.count(1),harmed=delta.count(-1),
                                   net=sum(delta)/len(delta),ci025=lo,ci975=hi))
    write_csv(dest/"pairs.csv",pairs)


def singleton():
    folder=RUN/"live_route"
    audit=json.loads((folder/"complete.json").read_bytes())
    for f,h in audit["hashes"].items():
        assert hashlib.sha256((folder/f).read_bytes()).hexdigest()==h
    data={key(r):r for r in read_rows(folder/"online.jsonl")}
    shadow={key(r):r["e2"] for r in read_rows(folder/"shadow.jsonl")}
    labels={key(r):r["gold"] for r in read_rows(RUN/"panel_labels.jsonl")}
    evalkeys={key(r) for r in read_rows(RUN/"panel.jsonl") if r["split"]=="evaluation"}
    assert set(data)==evalkeys and {k for k,r in data.items() if not r["routed"]}==set(shadow)
    routes={key(r):r for r in read_rows(RUN/"analysis/routing_decisions.jsonl") if r["method"]=="C_margin_50" and r["split"]=="evaluation"}
    rows=[]
    for k,r in data.items():
        assert r["routed"]==routes[k]["routed"] and abs(routes[k]["margin"]-r["margin"])<1e-6
        keep=r["e0"]["prediction"]
        gen=r["e2"] or shadow[k]
        assert r["prediction"]==((gen["prediction"] or keep) if r["routed"] else keep)
        rows.append(dict(dataset=k[0],qid=k[1],gold=labels[k],routed=r["routed"],native=keep,
            generated=gen["prediction"],always_fallback=gen["prediction"] or keep,online=r["prediction"],
            offline_policy=routes[k]["prediction"],native_seconds=r["e0"]["seconds"],
            generated_seconds=gen["seconds"],online_seconds=r["seconds"],generated_tokens=gen["output_tokens"],
            online_tokens=r["output_tokens"],peak_mib=r["peak_allocated_mib"]))
    freeze_rows(folder/"scored.jsonl",rows)
    policies=[]
    for ds in sorted({r["dataset"] for r in rows}|{"ALL"}):
        subset=[r for r in rows if ds in (r["dataset"],"ALL")]
        for method in ("native","generated","always_fallback","online"):
            if method=="always_fallback":
                sec=[r["native_seconds"]+r["generated_seconds"] for r in subset]
            else:
                sec=[r[method+"_seconds"] for r in subset]
            tokens=[0 if method=="native" else r["online_tokens" if method=="online" else "generated_tokens"] for r in subset]
            policies.append(dict(dataset=ds,method=method,correct=sum(r[method] in r["gold"] for r in subset),n=len(subset),
                 generated_items=sum(r["routed"] for r in subset) if method=="online" else 0 if method=="native" else len(subset),
                 invalid=sum(r[method] is None for r in subset),tokens=sum(tokens),mean_seconds=statistics.mean(sec),
                 median_seconds=statistics.median(sec), throughput_per_second=len(subset)/sum(sec)))
    write_csv(folder/"policy_metrics.csv",policies)
    matched=[]
    for ds in sorted({r["dataset"] for r in rows}):
        group=[r for r in rows if r["dataset"]==ds]
        count=sum(r["routed"] for r in group)
        selected={r["qid"] for r in sorted(group,key=lambda r:rank(ds,r["qid"],"evaluation","0.5"))[:count]}
        gain=sum(int(r["always_fallback"] in r["gold"])-int(r["native"] in r["gold"]) for r in group)
        matched.append(dict(dataset=ds,n=len(group),routed=count,
            live_correct=sum(r["online"] in r["gold"] for r in group),
            random_correct=sum((r["always_fallback"] if r["qid"] in selected else r["native"]) in r["gold"] for r in group),
            expected_random_correct=sum(r["native"] in r["gold"] for r in group)+count*gain/len(group),
            random_tokens=sum(r["generated_tokens"] for r in group if r["qid"] in selected),
            measured_online_seconds=sum(r["online_seconds"] for r in group),
            random_replay_seconds=sum(r["native_seconds"]+(r["generated_seconds"] if r["qid"] in selected else 0) for r in group),
            unrestricted_oracle_correct=sum(r["native"] in r["gold"] or r["generated"] in r["gold"] for r in group)))
    write_csv(folder/"matched_random.csv",matched)


def main():
    p=argparse.ArgumentParser()
    p.add_argument("stage",choices=["pilot","confirmation","singleton"])
    p.add_argument("--lm",nargs="*",type=Path,help="confirmation-only E1/E2/E2-long streams")
    args=p.parse_args()
    if args.stage=="singleton":
        singleton()
        return
    panel="confirmation" if args.stage=="confirmation" else "panel"
    q={key(r):r for r in read_rows(RUN/f"{panel}.jsonl")}
    labels={key(r):set(r["gold"]) for r in read_rows(RUN/f"{panel}_labels.jsonl")}
    if panel=="confirmation":
        raw=read_rows(RUN/"confirmation_native/predictions.jsonl")
        assert args.lm
        for f in args.lm:
            raw.extend(read_rows(f))
    else:
        raw=[r for r in read_rows(RUN/"native/predictions.jsonl") if r["method"] in ("E0","E6")]
        raw+=read_rows(RUN/"lm/base.jsonl")+read_rows(RUN/"lm/adapted.jsonl")+read_rows(RUN/"lm/long.jsonl")
    dest=RUN/(panel+"_budget_scores")
    dest.mkdir(exist_ok=True)
    paired_set(q,labels,raw,dest)


if __name__=="__main__":
    main()
