"""Warm serial latency and accuracy on identical native questions on the same device."""
import csv
import json
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
import numpy as np

from system_one_math_leaderboard import write_csv
from system_one_math_overview import DATA, ROOT, label


def main():
    target={r["item_id"] for r in map(json.loads,(DATA/"generation.jsonl").read_bytes().splitlines())}
    measurements=defaultdict(dict)
    for f in sorted((ROOT/"new").glob("*/predictions.jsonl")):
        if not (f.parent/"complete.json").exists():
            continue
        cfg=json.loads(f.with_name("config.json").read_bytes())
        if (cfg.get("cap") or 0)>1024:
            continue
        for r in map(json.loads,f.read_bytes().splitlines()):
            if r["variant"]!="original" or r["item_id"] not in target or r.get("latency_ms") is None:
                continue
            if "explor" in f.parent.name or f.parent.name.endswith(("e7","menus","native_options")):continue
            key=(r["protocol"],r["model"],r["mode"],r.get("loop"))
            measurements[key].setdefault(r["item_id"],r)
    groups=defaultdict(list)
    for (protocol,model,mode,loop),rs in measurements.items():
        if set(rs)!=target:
            continue
        lat=[r["latency_ms"] for r in rs.values()]
        groups[protocol].append(dict(protocol=protocol,model=model,mode=mode,loop=loop,n=len(rs),
             correct=sum(r["pred"]==r["gold"] for r in rs.values()),mean_ms=np.mean(lat),
             p50_ms=np.median(lat),p95_ms=np.quantile(lat,.95),serial_qps=1000/np.mean(lat),
             output_tokens=np.mean([r.get("output_tokens") or 0 for r in rs.values()])))
    valid={protocol:rows for protocol,rows in groups.items() if len(rows)>=2}
    if not valid:return
    for rows in valid.values():
        for r in rows:
            r["frontier"]=not any(o["mean_ms"]<=r["mean_ms"] and o["correct"]>=r["correct"] and
                                  (o["mean_ms"]<r["mean_ms"] or o["correct"]>r["correct"]) for o in rows)
    write_csv(ROOT/"analysis/pareto_native40.csv",[r for rs in valid.values() for r in rs])
    # Put the protocol with most distinct modes in the print figure. The CSV includes every device group.
    protocol,rows=max(valid.items(),key=lambda v:(len(set(r["mode"] for r in v[1])),len(v[1])))
    fig,ax=plt.subplots(figsize=(9,4.2),layout="constrained")
    edge=sorted((r["mean_ms"],100*r["correct"]/r["n"]) for r in rows if r["frontier"])
    if edge:ax.plot(*zip(*edge),color=".6",lw=1,zorder=1)
    for r in rows:
        ax.scatter(r["mean_ms"],100*r["correct"]/r["n"],label=f"{label(r['model'])} / {r['mode']}",
                   s=60,marker="o" if r["frontier"] else "x")
    ax.set(xscale="log",xlabel="Warm mean latency (ms, log scale)",ylabel="Accuracy (%)",
           title="Accuracy and latency on the same 40 questions")
    ax.grid(axis="x",alpha=.18)
    ax.legend(bbox_to_anchor=(1.01,1),loc="upper left",frameon=False,fontsize=8)
    fig.savefig(ROOT/"analysis/pareto_native40.png",dpi=170)
    plt.close(fig)
    (ROOT/"analysis/pareto_plot_protocol.txt").write_text(protocol+"\n",encoding="utf-8")


if __name__=="__main__":
    main()
