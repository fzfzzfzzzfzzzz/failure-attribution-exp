"""Blind live KEV scoring and interleaved end-to-end benchmarking for matched candidate readers."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from contextlib import ExitStack
import hashlib
import itertools
import json
import os
from pathlib import Path
import random
import statistics
import time

from system_one_d123_features import CACHE, immutable_json, jsonline, load, prepare, read, sha
from system_one_d123_benchmark import percentile
from system_one_recovery_native import native_question, serialize

RUN=Path("results/system_one_candidate_reader_20261203")
OUT=RUN/"online"
SEEDS=(101,211,307)
BRANCHES=("shared","candidate")
PATHS=("native",*BRANCHES)


def key(q):
    return q["dataset"],q["qid"]


def output(path, rows):
    text="".join(jsonline(r)+"\n" for r in rows)
    temp=path.with_suffix(".partial")
    with temp.open("x",encoding="utf8") as f:
        f.write(text)
    if path.exists():
        raise FileExistsError(path)
    temp.rename(path)


def select_rows(hidden,positions):
    import torch
    b=torch.tensor([i for i,ps in enumerate(positions) for _ in ps],device=hidden.device)
    t=torch.tensor(list(itertools.chain.from_iterable(positions)),device=hidden.device)
    return hidden[b,t].to(torch.bfloat16).split([len(x) for x in positions])


def pack(rows):
    import torch
    from torch.nn.utils.rnn import pad_sequence
    def masks(xs):
        return torch.arange(max(len(x) for x in xs),device="cuda")[None,:] < torch.tensor([len(x) for x in xs],device="cuda")[:,None]
    d,c,m,z=zip(*rows,strict=True)
    return (torch.stack(d),pad_sequence(c,batch_first=True),pad_sequence(m,batch_first=True),
            masks(c),masks(m),pad_sequence(z,batch_first=True,padding_value=-torch.inf))


class Online:
    def __init__(self, tok, model):
        self.tok,self.model=tok,model
        self.trunk=model.lm.get_base_model()
        self.calls=[]

    def tap(self, items):
        import torch
        mem=[[j for _,j in i.spans] for i in items]
        final=[[i.enc["decide_idx"][0],*i.enc["opt_idx"][0]] for i in items]
        buf={}
        def tap_layer(n):
            def capture(mod, args, out):
                h=out[0] if isinstance(out,tuple) else out
                buf[n]=select_rows(h,mem)
            return capture
        def tap_final(mod,args,out):
            buf[32]=select_rows(out.last_hidden_state,final)
        with ExitStack() as stack:
            for n in (16,24):
                stack.callback(self.trunk.layers[n-1].register_forward_hook(tap_layer(n)).remove)
            stack.callback(self.model.lm.register_forward_hook(tap_final).remove)
            logits=self.model.forward_batch([i.enc for i in items])
        rows=[(v[0],v[1:],torch.cat((m1,m2)),zs[0]) for v,m1,m2,zs in zip(buf[32],buf[16],buf[24],logits,strict=True)]
        return rows

    def execute(self, questions, model_head, trace=False):
        import torch
        events=[torch.cuda.Event(enable_timing=True) for _ in range(3)] if trace else []
        self.calls.clear()
        torch.cuda.reset_peak_memory_stats()
        begin=time.perf_counter()
        if model_head is None:
            encs=[]
            for q in questions:
                menu={c["id"]:c["text"] for c in q["candidates"]}
                encs.append(serialize(self.tok,self.model,q,native_question(q,menu)))
        else:
            items=[prepare(q,self.tok,self.model) for q in questions]
            encs=[it.enc for it in items]
        prep=time.perf_counter()
        if trace:events[0].record()
        if model_head is None:
            z=[rs[0] for rs in self.model.forward_batch(encs)]
            if trace:events[1].record()
        else:
            rows=self.tap(items)
            if trace:events[1].record()
            args=pack(rows)
            zs=model_head(*args)
            z=[r[:len(q["candidates"])] for q,r in zip(questions,zs,strict=True)]
        if trace:events[2].record()
        scores=[r.tolist() for r in z]
        torch.cuda.synchronize()
        end=time.perf_counter()
        sz=[len(r["ids"]) for r in encs]
        assert self.calls==[[len(sz),max(sz)]]
        return dict(seconds=end-begin,prepare_seconds=prep-begin,logits=scores,tokens=sz,shape=self.calls[0],
                    resident_peak_mib=torch.cuda.max_memory_allocated()/2**20,
                    backbone_and_gather_gpu_ms=events[0].elapsed_time(events[1]) if trace else None,
                    pack_and_head_gpu_ms=events[1].elapsed_time(events[2]) if trace else None)


def saved_cache(allowed):
    import torch
    rows={}
    for split in ("real_train","who_regression"):
        part=CACHE/split
        meta={key(r):r for p in part.glob("rows_*.jsonl") for r in read(p)}
        for path in sorted(part.glob("w*_*.pt")):
            for r in torch.load(path,map_location="cpu",weights_only=True):
                k=key(r)
                if k in allowed:
                    assert r["layers"]==[0,8,16,24,32]
                    rows[k]=(r,meta[k]["batch_shape"])
    return rows


def stats(z,order):
    zs=z.tolist()
    return {"prediction":order[zs.index(max(zs))],"logits":dict(zip(order,zs,strict=True))}


def blind(reader,panels,heads):
    import torch
    allowed={key(q) for qs in panels.values() for q in qs}
    old=saved_cache(allowed)
    pred=[]; ablations=[]; parities=[]
    for panel,questions in panels.items():
        for q in questions:
            reader.calls.clear()
            torch.cuda.synchronize()
            start=time.perf_counter()
            it=prepare(q,reader.tok,reader.model)
            features,=reader.tap([it])
            args=pack([features])
            torch.cuda.synchronize()
            backbone_s=time.perf_counter()-start
            assert reader.calls==[[1,len(it.enc["ids"])]]
            d,c,m,cm,mm,z=args
            order=it.order
            base=dict(panel=panel,dataset=q["dataset"],qid=q["qid"],order=order,
                      tokens=len(it.enc["ids"]),candidate_positions=it.enc["opt_idx"][0],decision_position=it.enc["decide_idx"][0],
                      evidence_spans=it.spans,memory_positions=[b for a,b in it.spans]*2,
                      layers=[16,24],native_logits=stats(z[0],order)["logits"],backbone_shape=reader.calls[0],
                      shared_backbone_seconds=backbone_s,ids_sha256=hashlib.sha256(json.dumps(it.enc["ids"],separators=(",",":")).encode()).hexdigest())
            base_pred=stats(z[0],order)
            pred.append(dict(base,branch="native",seed=None,attention=None,attention_mean_heads=None,
                             fusion_residual=None,reader_seconds=None,**base_pred))
            views={"native":(z[0],None)}
            old_row=old.get(key(q))
            if old_row:
                r,shape=old_row
                assert r["order"]==order and r["memory_positions"]==base["memory_positions"][:len(it.spans)] and r["candidate_positions"]==base["candidate_positions"] and r["tokens"]==base["tokens"]
                prior=pack([(r["decision"][-1].cuda(),r["candidates"][-1].cuda(),torch.cat([r["memory"][2],r["memory"][3]]).cuda(),r["native_logits"].cuda())])
                views["native"]=(z[0],prior[-1][0])
            for (branch,seed),head in heads.items():
                start_head=time.perf_counter()
                ctx,attn=head.contexts(d,c,m,mm)
                actual=head.read(c,cm,z,ctx)
                torch.cuda.synchronize()
                reader_seconds=time.perf_counter()-start_head
                assert torch.equal(actual,head(*args)) and torch.equal(z,head(*args,enabled=False))
                residual=head.residual(c,cm,ctx)
                assert torch.equal(actual,z+residual) and torch.allclose(attn.sum(-1),torch.ones_like(attn.sum(-1)),atol=2e-6)
                pred.append(dict(base,branch=branch,seed=seed,attention=attn[0].tolist(),attention_mean_heads=attn[0].mean(0).tolist(),
                                 fusion_residual=stats(residual[0],order)["logits"],reader_seconds=reader_seconds,**stats(actual[0],order)))
                for name in ("identity","mean","cycle"):
                    mode="own" if name=="identity" else name
                    zm=head.read(c,cm,z,ctx,allocation=mode)
                    if name=="identity" or branch=="shared":
                        assert torch.equal(zm,actual)
                    else:
                        explicit=ctx.mean(1,keepdim=True) if name=="mean" else ctx.roll(1,dims=1)
                        torch.testing.assert_close(zm,head.read(c,cm,z,explicit),rtol=2e-6,atol=2e-6)
                    ablations.append(dict(panel=panel,dataset=q["dataset"],qid=q["qid"],order=order,candidate_positions=base["candidate_positions"],
                        branch=branch,seed=seed,allocation=name,native_logits=base["native_logits"],**stats(zm[0],order)))
                if old_row:
                    views[f"{branch}_s{seed}"]=(actual[0],head(*prior)[0])
            if old_row:
                errs={name:dict(max_abs=(cur-other).abs().max().item(),same_argmax=cur.argmax().item()==other.argmax().item())
                      for name,(cur,other) in views.items()}
                parities.append(dict(panel=panel,dataset=q["dataset"],qid=q["qid"],original_physical_batch_shape=shape,
                         live_shape=reader.calls[0],feature_max_abs={f:(a.float()-b.float()).abs().max().item() for f,a,b in
                                zip(("decision32","candidates32","memory16_24","native_logits"),(d,c,m,z),(prior[0],prior[1],prior[2],prior[-1]),strict=True)},scores=errs))
    assert len(pred)==476 and len(ablations)==1224
    output(OUT/"predictions.jsonl",pred)
    output(OUT/"interventions.jsonl",ablations)
    output(OUT/"cache_parity.jsonl",parities)
    immutable_json(OUT/"predictions_complete.json",dict(n_questions=len(allowed),rows=len(pred),backbone_forwards=len(allowed),
            interventions=len(ablations),cache_match=len(parities),predictions_sha256=sha(OUT/"predictions.jsonl"),
            interventions_sha256=sha(OUT/"interventions.jsonl"),cache_parity_sha256=sha(OUT/"cache_parity.jsonl")))
    print("PREDICTIONS",len(pred),"CACHE",len(parities),flush=True)


def timing_groups(panels):
    jobs=[]
    for panel,qs in panels.items():
        jobs.extend((panel,[q]) for q in qs)
    for ds in sorted({q["dataset"] for q in panels["primary"]}):
        fixed=sorted((q for q in panels["primary"] if q["dataset"]==ds),key=key)
        assert len(fixed)%4==0
        jobs.extend(("primary",fixed[i:i+4]) for i in range(0,len(fixed),4))
    return jobs


def bench(reader,panels,heads):
    import torch
    jobs=timing_groups(panels)
    rng=random.Random(20261203)
    orders=[rng.sample(PATHS,len(PATHS)) for _ in jobs]
    selected={p:(None if p=="native" else heads[p,101]) for p in PATHS}
    for _,qs in (jobs[0],jobs[-1]):
        for p in PATHS:
            reader.execute(qs,selected[p])
    raw=[]; ref={(r["panel"],r["dataset"],r["qid"],r["branch"]):r for r in read(OUT/"predictions.jsonl") if r["seed"] in (None,101)}
    for rep in range(3):
        ids=list(range(len(jobs)))
        rng.shuffle(ids)
        for i in ids:
            panel,qs=jobs[i]
            order=orders[i][rep:]+orders[i][:rep]
            for slot,method in enumerate(order):
                r=reader.execute(qs,selected[method],trace=True)
                errors=[]; agreements=[]
                for q,vec in zip(qs,r["logits"],strict=True):
                    b=ref[panel,*key(q),method]
                    errors.append(max(abs(a-b["logits"][k]) for a,k in zip(vec,b["order"],strict=True)))
                    agreements.append(b["order"][vec.index(max(vec))]==b["prediction"])
                raw.append(dict(panel=panel,rep=rep,job=i,slot=slot+1,path=method,batch=len(qs),dataset=qs[0]["dataset"],
                                items=[dict(dataset=q["dataset"],qid=q["qid"],candidates=len(q["candidates"])) for q in qs],
                                max_abs_to_singleton=errors,same_top1=agreements,**r))
        print("TIMING REP",rep+1,"REQUESTS",len(raw),flush=True)
    assert len(raw)==720 and all(max(r["max_abs_to_singleton"])==0 for r in raw if r["batch"]==1)
    return raw


def summarize(raw):
    rows=[]
    for panel,shape in (("primary",1),("archive",1),("primary",4)):
        data=[r for r in raw if r["panel"]==panel and r["batch"]==shape]
        for ds in ("ALL",*sorted({r["dataset"] for r in data})):
            subset=[r for r in data if ds=="ALL" or r["dataset"]==ds]
            base={(r["job"],r["rep"]):r["seconds"] for r in subset if r["path"]=="native"}
            for path in PATHS:
                trials=[r for r in subset if r["path"]==path]
                times=[r["seconds"]*1000 for r in trials]
                paired=[x-base[r["job"],r["rep"]]*1000 for x,r in zip(times,trials,strict=True)]
                keys=sorted({r["job"] for r in trials})
                unit={j:statistics.mean(t for t,r in zip(paired,trials,strict=True) if r["job"]==j) for j in keys}
                rng=random.Random(20261203)
                boot=sorted(statistics.mean(rng.choices(list(unit.values()),k=len(unit))) for _ in range(2000))
                rows.append(dict(panel=panel,dataset=ds,batch=shape,path=path,requests=len(trials),forwards=len(trials),
                  mean_ms=statistics.mean(times),p50_ms=statistics.median(times),p95_ms=percentile(times,.95),qps=1000*shape/ statistics.mean(times),
                  mean_ratio_to_native=statistics.mean(times)/(1000*statistics.mean(base.values())),
                  p50_ratio_to_native=statistics.median(times)/(1000*statistics.median(base.values())),
                  paired_delta_mean_ms=statistics.mean(paired),paired_delta_p50_ms=statistics.median(paired),paired_delta_p95_ms=percentile(paired,.95),
                  paired_mean_delta_ci95_ms=[percentile(boot,.025),percentile(boot,.975)],
                  pack_and_head_gpu_mean_ms=statistics.mean(r["pack_and_head_gpu_ms"] for r in trials),
                  prep_cpu_mean_ms=1000*statistics.mean(r["prepare_seconds"] for r in trials),
                  resident_peak_mib=max(r["resident_peak_mib"] for r in trials),top1_same=sum(sum(r["same_top1"]) for r in trials),
                  n_predictions=len(trials)*shape,max_logit_error_to_singleton=max(max(r["max_abs_to_singleton"]) for r in trials)))
    return rows


def main(gpu):
    OUT.mkdir(parents=True,exist_ok=True)
    panels={p:read(RUN/f"data/dev_{p}.jsonl") for p in ("primary","archive")}
    assert [len(panels[p]) for p in panels]==[48,20]
    for qs in panels.values():
        for q in qs:
            assert not set(q)&{"gold","gold_ids","labels","answer","teacher","target"}
    with ExitStack() as stack:
        tok,kev,ident=load(gpu,stack)
        from system_one_candidate_reader_model import load_deployment
        paths={(p,s):RUN/f"fit/checkpoints/{p}_s{s}.pt" for p in BRANCHES for s in SEEDS}
        heads={k:load_deployment(v,"cuda") for k,v in paths.items()}
        reader=Online(tok,kev)
        def observe(mod,args,kw):
            reader.calls.append(list(kw["input_ids"].shape))
        stack.callback(kev.lm.register_forward_pre_hook(observe,with_kwargs=True).remove)
        immutable_json(OUT/"settings.json",dict(identity=ident,protocol_sha256=sha(Path("configs/system_one_candidate_reader_20261203.json")),
                code_sha256={n:sha(Path("scripts")/n) for n in ("system_one_candidate_reader_online.py","system_one_candidate_reader_model.py","system_one_d123_features.py","system_one_recovery_native.py")},
                inputs={p:sha(RUN/f"data/dev_{p}.jsonl") for p in panels},checkpoints={f"{b}_s{s}":sha(v) for (b,s),v in paths.items()},
                params={b:sum(v.numel() for v in heads[b,101].parameters()) for b in BRANCHES},
                backbone_params=sum(v.numel() for v in kev.parameters()),trainable_live_params=sum(v.numel() for v in kev.parameters() if v.requires_grad),
                readout="BF16 block 16/24 public evidence endpoints; postnorm final decision and candidates; FP32 trained heads. One full joint encoding.",
                timing="All paths return CPU logits. Includes raw serialization and fresh tokenization through GPU synchronization. Excludes load, file I/O, diagnostics. Order balanced per request over three trials. Adds same light shape observer and CUDA stage events to each method. Process peak includes the two loaded seed101 heads for all timed paths.",
                bootstrap="Percentile 95% CI of paired mean wall-time delta resampling request groups after averaging the three repetitions. 2000 draws, seed 20261203. Batch4 resamples whole physical batches.",
                parity="Historical caches accessed only for matching real_train and who_regression rows, after each public item is identified. No cache is used on the timed paths."))
        if not (OUT/"predictions_complete.json").exists():
            blind(reader,panels,heads)
        for k in list(heads):
            if k[1]!=101:
                del heads[k]
        import torch
        torch.cuda.empty_cache()
        if not (OUT/"complete.json").exists():
            raw=bench(reader,panels,heads)
            output(OUT/"timings.jsonl",raw)
            immutable_json(OUT/"cost.json",summarize(raw))
            immutable_json(OUT/"complete.json",dict(requests=len(raw),benchmark_forwards=len(raw),benchmark_warmup_forwards=6,
                shapes=dict(Counter(str(r["batch"]) for r in raw)),predictions_sha256=sha(OUT/"predictions.jsonl"),
                timings_sha256=sha(OUT/"timings.jsonl"),cost_sha256=sha(OUT/"cost.json")))
            print("DONE",len(raw),flush=True)


if __name__=="__main__":
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("--gpu",type=int,default=1)
    main(parser.parse_args().gpu)
