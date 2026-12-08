"""Summarize batch wall time without treating a batch as independent item timings."""
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT=Path("results/system_one_math_20261203")


def dump_rows(path,items):
    if not items:
        return
    with path.open("w",encoding="utf-8-sig",newline="") as file:
        writer=csv.DictWriter(file,fieldnames=list(items[0]))
        writer.writeheader()
        writer.writerows(items)


def summarize():
    output=ROOT/"analysis"
    output.mkdir(parents=True,exist_ok=True)
    totals=[]
    loading=[]
    for base in [ROOT/"new",ROOT/"large_control"]:
        for file in sorted(base.glob("*/predictions.jsonl")):
            if not file.with_name("complete.json").is_file():
                continue
            rel=file.parent.relative_to(ROOT).as_posix()
            rows=[json.loads(line) for line in file.read_bytes().splitlines() if line.strip()]
            smoke=file.with_name("smoke.json")
            if smoke.is_file():
                audit=json.loads(smoke.read_bytes())
                stages=audit.get("runs") or {"":audit}
                for stage,info in stages.items():
                    if info.get("load_seconds") is not None:
                        path=(file.parent/stage/"smoke.json") if stage else smoke
                        loading.append(dict(run=f"{rel}/{stage}" if stage else rel,model=rows[0]["model"],mode=rows[0]["mode"],
                            load_seconds=info["load_seconds"],smoke_inputs=len(info.get("results",[])),smoke_file=path.as_posix()))
            groups=defaultdict(list)
            for r in rows:
                if r.get("batch_wall_ms") is not None:
                    groups[r["protocol"]].append(r)
            for proto,rs in groups.items():
                if max(r["batch_size"] for r in rs)<=1:
                    continue
                batch_ids=defaultdict(list)
                for r in rs:
                    batch_ids[r["batch_id"]].append(r)
                times=[]
                for members in batch_ids.values():
                    vals={r["batch_wall_ms"] for r in members}
                    if len(vals)!=1 or len(members)!=members[0]["batch_size"]:
                        raise ValueError(f"Partial or inconsistent batch in {rel}: {members[0]['batch_id']}")
                    times.append(vals.pop())
                gpu_peaks=[r["peak_memory_mib"] for r in rs if r.get("peak_memory_mib") is not None]
                per_gpu=[peaks for r in rs if (peaks:=r.get("peak_mib_by_gpu") or r.get("peak_memory_by_logical_device_mib"))]
                device_peaks=[round(x,1) for x in np.max(per_gpu,axis=0)] if per_gpu else []
                totals.append(dict(run=rel,model=rs[0]["model"],mode=rs[0]["mode"],protocol=proto,
                    n=len(rs),batches=len(times),max_batch=max(map(len,batch_ids.values())),mean_batch_ms=np.mean(times),
                    p50_batch_ms=np.median(times),p95_batch_ms=np.percentile(times,95),service_qps=len(rs)*1000/sum(times),
                    total_output_tokens=sum(r.get("output_tokens",0) or 0 for r in rs),
                    recorded_peak_mib=max(gpu_peaks) if gpu_peaks else None,individual_gpu_peaks_mib=json.dumps(device_peaks)))
    dump_rows(output/"batch_efficiency.csv",totals)
    dump_rows(output/"load_and_smoke.csv",loading)


if __name__=="__main__":
    summarize()
