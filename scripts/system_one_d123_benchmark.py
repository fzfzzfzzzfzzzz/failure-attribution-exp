"""Measure warm online KEV and trained incremental heads including fresh tokenization and backbone."""
import argparse
from collections import defaultdict
from contextlib import ExitStack
import json
import math
from pathlib import Path
import random
import statistics
import subprocess
import time

from system_one_d123_features import CACHE,RUN,Extractor,immutable_json,jsonline,load,prepare,read,sha
from system_one_recovery_native import native_question,serialize


def padded(features):
    import torch
    from torch.nn.utils.rnn import pad_sequence
    # Inputs are on the same device and on the final backbone layer only.
    ds=torch.stack([f["decision"][-1] for f in features])
    cs=pad_sequence([f["candidates"][-1] for f in features],batch_first=True)
    ms=pad_sequence([f["memory"][-1] for f in features],batch_first=True)
    lens=[len(f["candidates"][-1]) for f in features]
    spans=[len(f["memory"][-1]) for f in features]
    cp=torch.arange(cs.shape[1],device=ds.device)[None,:]<torch.tensor(lens,device=ds.device)[:,None]
    mp=torch.arange(ms.shape[1],device=ds.device)[None,:]<torch.tensor(spans,device=ds.device)[:,None]
    z=pad_sequence([f["native_logits"] for f in features],batch_first=True,padding_value=float("-inf"))
    return ds,cs,ms,cp,mp,z


def percentile(xs,p):
    s=sorted(xs)
    a=(len(s)-1)*p
    j=math.floor(a)
    return s[j]*(1-a+j)+s[math.ceil(a)]*(a-j)


def sample():
    inputs=[]
    for split in ("dev","real_train","who_regression"):
        cache=CACHE/split
        index={(q["dataset"],q["qid"]):q for i in range(2) for q in read(cache/f"rows_{i}.jsonl")}
        groups=defaultdict(list)
        for q in read(RUN/(split+".jsonl")):
            groups[q["dataset"]].append(q)
        for ds,qs in sorted(groups.items()):
            # Four label-blind length quantiles. This deliberately includes longer Who traces.
            sort=sorted(qs,key=lambda q:(index[q["dataset"],q["qid"]]["tokens"],q["qid"]))
            subset=[sort[round((len(sort)-1)*i)] for i in (.125,.375,.625,.875)]
            assert len({q["qid"] for q in subset})==4
            inputs.append(subset)
    return inputs


def online(qs,which,tok,model,extractor,heads,profile=False):
    import torch
    times={}
    def event():
        e=torch.cuda.Event(enable_timing=True)
        e.record()
        return e
    t=time.perf_counter()
    menus=[{c["id"]:c["text"] for c in q["candidates"]} for q in qs]
    if which in ("M0","E0_serve"):
        encs=[serialize(tok,model,q,native_question(q,menu)) for q,menu in zip(qs,menus,strict=True)]
    else:
        items=[prepare(q,tok,model) for q in qs]
        encs=[it.enc for it in items]
    tokenize=time.perf_counter()-t
    if profile: times["start"]=event()
    if which=="M0":
        z=[v[0] for v in model.forward_batch(encs)]
    elif which=="E0_serve":
        # Measure a single batched serving interface invocation (no request prefix cache).
        p,_=model.probs_batch(encs,[None]*len(encs),[False]*len(encs))
        z=[v[0] for v in p]
    else:
        _,features,_=extractor.run(items,"last")
        if profile: times["backbone_and_endpoint_selection"]=event()
        args=padded(features)
        if profile: times["packed"]=event()
        batch_z=heads[which](*args)
        z=[batch_z[i,:len(menu)] for i,menu in enumerate(menus)]
    if profile: times["model_done"]=event()
    choices=[list(menu)[s.argmax().item()] for menu,s in zip(menus,z,strict=True)]
    if profile:
        torch.cuda.synchronize()
        begin=times["start"]
        if "packed" in times:
            tm=times["backbone_and_endpoint_selection"]
            qp=times["packed"]
            components=dict(backbone_plus_final_endpoint_selection_ms=begin.elapsed_time(tm),
                            batch_assembly_ms=tm.elapsed_time(qp),added_head_gpu_ms=qp.elapsed_time(times["model_done"]))
        else:
            components=dict(stock_gpu_ms=begin.elapsed_time(times["model_done"]))
        components["tokenize_prepare_ms"]=1000*tokenize
    else:
        components={}
    return choices,[len(e["ids"]) for e in encs],components


def main(args):
    with ExitStack() as stack:
        tok,model,identity=load(args.gpu,stack)
        import torch
        from system_one_d123_model import load_deployment
        import system_one_d123_model
        extractor=Extractor(model)
        cfg=args.weights
        paths={m:cfg/f"synth_{m}_s101.pt" for m in ("M1","M2","M3","M4","M5")}
        heads={m:load_deployment(path,"cuda") for m,path in paths.items()}
        methods=["M0","E0_serve",*heads]
        sets=sample()
        dest=RUN/"deployment_benchmark"
        dest.mkdir(exist_ok=True)
        froz=dict(dataset_ids=[[dict(dataset=q["dataset"],qid=q["qid"]) for q in row] for row in sets],
                  checkpoints={m:sha(path) for m,path in paths.items()},
                  params={m:dict(trainable_all=sum(x.numel() for x in head.parameters()),
                                 inference_active=sum(x.numel() for n,x in head.named_parameters()
                                                     if ".aux_head." not in n and ".s_norm." not in n),
                                 spec=vars(head.model.spec)) for m,head in heads.items()},
                  dtype="BF16 backbone, unmerged BF16+FP32 adapter, FP32 pointer and added heads; no autocast",
                  identity=identity,code_sha256=sha(Path(__file__)),head_code=sha(Path(system_one_d123_model.__file__)),
                  reps=args.reps,methods=methods,backbone_calls="M0 and M1-5 one full pass per batch; E0_serve uses 2 serial calls per question (native implementation batches requests internally as singleton rows).",
                  cost_scope="Resident model batch request starts before fresh KEV serialization and tokenization, ends after CPU predictions and CUDA synchronization. Excludes model load and file I/O.",
                  order="Seeded shuffled arms each trial, singleton and physical batch-four; 2 warmup requests/arm/shape before measurements. Isolated process on designated GPU.",
                  clocks=subprocess.check_output(["nvidia-smi","-i",str(args.gpu),"--query-gpu=name,uuid,pstate,power.limit,clocks.sm","--format=csv,noheader"],text=True).strip())
        immutable_json(dest/"setup.json",froz)
        rng=random.Random(369)
        rows=[]
        baseline_alloc=torch.cuda.memory_allocated()
        for b in (1,4):
            groups=[[q] for group in sets for q in group] if b==1 else sets
            # Prime all arms/sequence lengths using two representative short/long groups.
            for which in methods:
                for row in (groups[0],groups[-1]):
                    online(row,which,tok,model,extractor,heads)
            torch.cuda.synchronize()
            for rep in range(args.reps):
                pairs=[(qs,method) for qs in groups for method in methods]
                rng.shuffle(pairs)
                for qs,which in pairs:
                    torch.cuda.synchronize()
                    torch.cuda.reset_peak_memory_stats()
                    t=time.perf_counter()
                    answers,lens,_=online(qs,which,tok,model,extractor,heads)
                    torch.cuda.synchronize()
                    elapsed=time.perf_counter()-t
                    rows.append(dict(repeat=rep,method=which,batch=b,dataset=qs[0]["dataset"],qids=[q["qid"] for q in qs],
                                     pred_ids=answers,tokens=lens,padded_tokens=b*max(lens),seconds=elapsed,
                                     resident_baseline_mib=baseline_alloc/2**20,peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20))
                print("timing",b,rep+1,len(groups),flush=True)
        with (dest/"timings.jsonl").open("x",encoding="utf8") as f:
            for r in rows:f.write(jsonline(r)+"\n")
        # Non-hot-path profiling with CUDA events, including each shared state update separately.
        profiles=[]
        for qs in ([sets[0][0]],sets[0],[sets[-1][-1]],sets[-1]):
            for method in methods:
                intervals=defaultdict(list)
                active={}
                def hooks(layer,tag):
                    def pre(mod,inputs):
                        e=torch.cuda.Event(enable_timing=True);e.record();active[tag]=e
                    def post(mod,inputs,output):
                        e=torch.cuda.Event(enable_timing=True);e.record();intervals[tag].append((active.pop(tag),e))
                    return [layer.register_forward_pre_hook(pre),layer.register_forward_hook(post)]
                with ExitStack() as hooks_ctx:
                    if method in heads:
                        h=heads[method].model
                        for tag,layer in [("projection",h.project),("memory_kv",h.mem_kv),
                             *[(f"state_block_{i}",mod) for i,mod in enumerate(h.updates)],
                             ("read_query",h.read_query),("read_candidate",h.read_candidate),("option_bias",h.option_bias)]:
                            for handle in hooks(layer,tag):hooks_ctx.callback(handle.remove)
                    answers,lens,profile=online(qs,method,tok,model,extractor,heads,profile=True)
                parts={tag:[b.elapsed_time(e) for b,e in events] for tag,events in intervals.items()}
                if method in heads:
                    assert sum(len(v) for k,v in parts.items() if k.startswith("state_block"))==heads[method].model.spec.iterations
                profiles.append(dict(method=method,batch=len(qs),dataset=qs[0]["dataset"],tokens=lens,
                                     stages_ms=profile,kernel_intervals_ms=parts,pred_ids=answers))
        immutable_json(dest/"profiles.json",profiles)
        stats=[]
        for bs in (1,4):
            for field in ("ALL",*sorted(set(row["dataset"] for row in rows)),"short","medium","long"):
                for method in methods:
                    def include(q):
                        if field=="ALL" or q["dataset"]==field:return True
                        length=max(q["tokens"])
                        return field==("short" if length<=128 else "medium" if length<=512 else "long")
                    group=[r for r in rows if r["method"]==method and r["batch"]==bs and include(r)]
                    if not group:continue
                    xs=[q["seconds"] for q in group]
                    stats.append(dict(method=method,subset=field,batch=bs,n_batches=len(xs),questions=len(xs)*bs,
                                      avg_s=statistics.mean(xs),p50_s=statistics.median(xs),p95_s=percentile(xs,.95),
                                      throughput_qps=len(xs)*bs/sum(xs),peak_mib=max(q["peak_allocated_mib"] for q in group)))
        base={(r["subset"],r["batch"]):r for r in stats if r["method"]=="M0"}
        for r in stats:
            native=base[r["subset"],r["batch"]]
            for field in ("avg_s","p50_s","p95_s","throughput_qps"):
                r[field+"_ratio_to_M0"]=r[field]/native[field]
        immutable_json(dest/"summary.json",dict(stats=stats,reps=args.reps,timings_sha256=sha(dest/"timings.jsonl"),
                        profiles_sha256=sha(dest/"profiles.json"),total_trials=len(rows)))
        print("BENCHMARK DONE",len(rows),flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--gpu",type=int,required=True)
    cli.add_argument("--reps",type=int,default=3)
    cli.add_argument("--weights",type=Path,default=Path("/data/fangc/outputs/system_one_d123_20261202/train/checkpoints"))
    main(cli.parse_args())
