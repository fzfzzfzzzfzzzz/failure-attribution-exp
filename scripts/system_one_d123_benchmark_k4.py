"""Measure K=4 extension with the same fresh-input timing protocol as the K=1/2 matrix."""
from argparse import ArgumentParser
from contextlib import ExitStack
import random
import statistics
import time
from pathlib import Path

from system_one_d123_benchmark import online,percentile,sample
from system_one_d123_features import Extractor,RUN,immutable_json,jsonline,load,sha


def main(gpu,repeats):
    with ExitStack() as stack:
        tok,model,identity=load(gpu,stack)
        import torch
        from system_one_d123_model import load_deployment
        base=Path("/data/fangc/outputs/system_one_d123_20261202")
        paths={m:base/"train_k4/checkpoints"/f"synth_{m}_s101.pt" for m in ("M3k4","M4k4")}
        paths["M1"]=base/"train/checkpoints/synth_M1_s101.pt"
        heads={m:load_deployment(p,"cuda") for m,p in paths.items()}
        order=["M0",*heads]
        groups=sample()
        out=RUN/"deployment_k4"
        out.mkdir(parents=True,exist_ok=True)
        immutable_json(out/"setup.json",dict(gpu=identity,checkpoints={m:sha(p) for m,p in paths.items()},
            methods=order,seed=369,reps=repeats,subset=[[q["qid"] for q in group] for group in groups],
            benchmark_source=sha(Path(__file__).with_name("system_one_d123_benchmark.py")),
            source_sha256=sha(Path(__file__)),specs={m:vars(v.model.spec) for m,v in heads.items()}))
        extractor=Extractor(model)
        rng=random.Random(369)
        rows=[]
        for b in (1,4):
            sets=[[q] for group in groups for q in group] if b==1 else groups
            for m in order:
                for qs in (sets[0],sets[-1]):
                    online(qs,m,tok,model,extractor,heads)
            torch.cuda.synchronize()
            for repeat in range(repeats):
                pairs=[(qs,m) for qs in sets for m in order]
                rng.shuffle(pairs)
                for qs,m in pairs:
                    torch.cuda.synchronize()
                    torch.cuda.reset_peak_memory_stats()
                    start=time.perf_counter()
                    pred,lengths,_=online(qs,m,tok,model,extractor,heads)
                    torch.cuda.synchronize()
                    seconds=time.perf_counter()-start
                    rows.append(dict(method=m,batch=b,repeat=repeat,dataset=qs[0]["dataset"],qids=[q["qid"] for q in qs],
                                pred_ids=pred,tokens=lengths,padded_tokens=b*max(lengths),seconds=seconds,
                                peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20))
                print(b,repeat+1,flush=True)
        with (out/"timings.jsonl").open("x",encoding="utf8") as f:
            for r in rows:f.write(jsonline(r)+"\n")
        stats=[]
        for b in (1,4):
            for ds in ("ALL",*sorted({r["dataset"] for r in rows})):
                for m in order:
                    part=[r for r in rows if r["batch"]==b and r["method"]==m and (ds=="ALL" or r["dataset"]==ds)]
                    xs=[r["seconds"] for r in part]
                    stats.append(dict(batch=b,subset=ds,method=m,n=len(xs),avg_s=statistics.mean(xs),
                         p50_s=statistics.median(xs),p95_s=percentile(xs,.95),
                         throughput_qps=b*len(xs)/sum(xs),peak_mib=max(r["peak_allocated_mib"] for r in part)))
        native={(r["batch"],r["subset"]):r for r in stats if r["method"]=="M0"}
        for r in stats:
            for k in ("avg_s","p50_s","p95_s","throughput_qps"):
                r[k+"_ratio_to_M0"]=r[k]/native[r["batch"],r["subset"]][k]
        immutable_json(out/"summary.json",dict(stats=stats,rows=len(rows),timings_sha256=sha(out/"timings.jsonl")))


if __name__=="__main__":
    cli=ArgumentParser(description=__doc__); cli.add_argument("--gpu",type=int,required=True)
    cli.add_argument("--reps",type=int,default=3)
    a=cli.parse_args();main(a.gpu,a.reps)
