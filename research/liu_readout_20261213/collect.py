"""Check request/output identity and compute local corrections before opening any task labels."""
from collections import defaultdict, Counter
import hashlib
import json
import math
from pathlib import Path
from statistics import mean, median

HERE = Path(__file__).resolve().parent
RUN = HERE/"run"


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def read(p, h):
    assert sha(p)==h, p
    return [json.loads(x) for x in p.read_bytes().splitlines()]


def write(p, data):
    p.write_bytes(("".join(json.dumps(v,allow_nan=False,ensure_ascii=False)+"\n" for v in data)).encode())


def odds(z):
    a,b,c=z
    assert all(math.isfinite(x) for x in z)
    return a-max(b,c)-math.log1p(math.exp(-abs(b-c)))


def main():
    proto=json.loads((RUN/"protocol.json").read_bytes())
    for name,h in proto["preparation"].items():
        assert sha(HERE/name)==h, name
    assert sha(HERE/"infer.py")==proto["runner_sha256"]
    req=read(RUN/"requests.jsonl",proto["requests_sha256"])
    index=read(RUN/"index.jsonl",proto["index_sha256"])
    assert len(req)==len(index)==proto["n"]
    parts=sorted(RUN.glob("part??.json"))
    assert parts
    modelout={}
    timings=[]
    ordered=sorted(req,key=lambda x:-x["state_tokens"])
    for i,p in enumerate(parts):
        meta=json.loads(p.read_bytes())
        ident=meta["identity"]
        assert ident["shards"]==len(parts) and ident["index"]==i
        assert ident["protocol"]==sha(RUN/"protocol.json") and ident["runner"]==proto["runner_sha256"]
        assert all(ident["model"][k]==v for k,v in proto["checkpoint"].items())
        scored=read(p.with_suffix(".jsonl"),meta["sha256"])
        assert len(scored)==ident["n"]==meta["n"]
        for row,r in zip(scored,ordered[i::len(parts)],strict=True):
            assert row["id"]==r["id"] and row["id"] not in modelout
            assert row["state_tokens"]==r["state_tokens"] and len(row["logits"])==len(r["states"])
            assert row["tokens"]>row["state_tokens"] and row["seconds"]>0
            modelout[row["id"]]=row
        timings.append({k:meta[k] for k in ("n","wall_seconds","peak_mib","parity","sha256")})
    field=defaultdict(dict)
    residuals=[]
    for r,x in zip(req,index,strict=True):
        assert r["id"]==x["id"]
        o=modelout[r["id"]]
        m=list(map(odds,o["logits"]))
        delta=math.tanh((m[0]-m[1])/2)
        if x["kind"]=="field":
            assert len(m)==2
            field[x["group_key"]][x["relation"]]=dict(task=x["task_key"],id=x["id"],m=m[0],foil=m[1],r=delta)
        else:
            assert len(m)==4 and x["kind"]=="ww" and x["donor"][0]!=x["qid"]
            residuals.append(dict(id=x["id"],qid=x["qid"],step=x["step"],r=delta,
                    control=math.tanh((m[2]-m[3])/2),visible_only=math.tanh(m[0]/2),
                    m=m,tokens_per_view=o["tokens"],seconds_batch4=o["seconds"]))
    assert len(residuals)==proto["ww"] and len(field)*2==proto["field"]
    pairs=[]
    grouped=defaultdict(list)
    for group,f in field.items():
        support,conflict=f["support"],f["conflict"]
        assert support["task"]==conflict["task"]
        pair=dict(group=group,support=support,conflict=conflict,task=support["task"],
                  odds_diff=conflict["m"]-support["m"],correction_diff=conflict["r"]-support["r"],
                  identical_foil_abs_diff=abs(conflict["foil"]-support["foil"]))
        pairs.append(pair)
        grouped[support["task"]].append(pair)
    task_means={task:{k:mean(x[k] for x in rows) for k in ("odds_diff","correction_diff")}
                for task,rows in grouped.items()}
    assert len(task_means)==9
    write(RUN/"field_results.jsonl",pairs)
    write(RUN/"residuals.jsonl",residuals)
    absolute=[abs(r["r"]) for r in residuals]
    counts=Counter(r["qid"] for r in residuals)
    assert len(counts)==proto["trajectories"]
    receipt=dict(n=len(modelout),timings=timings,checked=len(residuals),checked_traces=len(counts),
        forward_rows=sum(len(r["logits"]) for r in modelout.values()),
        ww_tokens_main=2*sum(r["tokens_per_view"] for r in residuals),
        ww_batch4_gpu_seconds=sum(r["seconds_batch4"] for r in residuals),
        ww_batch4_median_seconds=median(r["seconds_batch4"] for r in residuals),
        r_median=median(r["r"] for r in residuals),r_mean=mean(r["r"] for r in residuals),
        median_abs_r=median(absolute),control_median_abs=median(abs(r["control"]) for r in residuals),
        large_abs_r=sum(v>=0.5 for v in absolute),field_pairs=len(pairs),
        fields={k:dict(positive_pairs=sum(x[k]>0 for x in pairs),positive_tasks=sum(x[k]>0 for x in task_means.values()),
                        task_weighted_mean=mean(x[k] for x in task_means.values())) for k in ("odds_diff","correction_diff")},
        foil_max_delta=max(x["identical_foil_abs_diff"] for x in pairs),
        task_means=task_means, residuals_sha256=sha(RUN/"residuals.jsonl"),
        script_sha256=sha(Path(__file__)))
    (RUN/"collection.json").write_bytes((json.dumps(receipt,indent=2)+"\n").encode())
    print(json.dumps(receipt,indent=2))


if __name__=="__main__":
    main()
