"""Independent CPU adaptation, KEV-4B FP32 compares the two chronological subintervals directly."""
import argparse
import json
from importlib.metadata import version
import os
from pathlib import Path
import socket
import sys
import time

from abcd_a_selector import OUT,ROOT,SEED,encode,sha,digest,rows,halves,write,now
from abcd_a_panels import controls

DESCRIPTION="The earliest decisive error is in this group of steps: "
BASE_PROTOCOL="57d75ca05cac4df22686329d6d1c539a6278e981388223a10ad1823d1087706f"


def freeze(out):
    path=out/"kev_cpu"
    path.mkdir(exist_ok=True,parents=True)
    assert sha(out/"protocol.json")==BASE_PROTOCOL
    p=json.loads((out/"protocol.json").read_bytes())
    assert sha(out/"queries.jsonl")==p["kev"]["files"]["queries.jsonl"]
    reference=json.loads((ROOT/"results/kev_scale_stability_20261203/kev4/setup.json").read_bytes())
    ref=reference["shards"][0]["identity"]
    config=dict(frozen_utc=now(),parent_protocol=BASE_PROTOCOL,queries_sha256=sha(out/"queries.jsonl"),
        task="Independent alternative to the Qwen selector. CPU native KEV-4B, FP32 for selector, A, B and C. "
             "This does not pool GPU scores or use the Qwen selector.",
        binary="At each round re-read the complete unchanged task, public transcript and original attribution instruction "
               "with just two choices named upper half and lower half. Both texts append the original eligible IDs "
               "in the respective contiguous half. Split after ceil(n/2), earlier option first. "
               "Recurse to one item. The path never sees the single-step scores, control menus, gold or task answer.",
        selector_text=DESCRIPTION,choices=["upper half","lower half"],ties="earliest listed candidate",
        primary="Only first decision compared at A/B/C. Endpoint assessed independently of KEV reranking.",
        controls="Choose K highest full-menu FP32 logits or K smallest fixed SHA256 keys; restore chronological order.",
        random_seed=SEED,code={f:sha(Path(__file__).with_name(f)) for f in
            ("abcd_a_cpu.py","abcd_a_selector.py","abcd_a_panels.py","kev_scale_stability_run.py")},
        source_identity={k:ref[k] for k in ("base_revision","revision","release_files","native_sources","torch","transformers","peft")},
        cache="Shared full prompt up to the first option. Check exact token identity before reusing any D prefix. "
              "Every alternative is recomputed from that unmodified prefix. Verify first shortest full menu against "
              "an uncached complete forward. Same-trajectory, same-order scores may be reused within this run.")
    write(path/"protocol.json",config)
    print("Frozen",sha(path/"protocol.json"),flush=True)


def load(root,config):
    hf=root/".cache/huggingface"
    ncpu=len(os.sched_getaffinity(0))
    os.environ.update(CUDA_VISIBLE_DEVICES="",HF_HOME=str(hf),HF_HUB_CACHE=str(hf/"hub"),
                      HF_HUB_OFFLINE="1",TRANSFORMERS_OFFLINE="1",OMP_NUM_THREADS=str(ncpu),MKL_NUM_THREADS=str(ncpu),
                      TOKENIZERS_PARALLELISM="false",KEV_DATE_FACTS="0")
    sys.path.insert(0,str(root/"vendor/kev"))
    import torch
    from kev.checkpoint import Checkpoint,LoadOptions
    import kev.model,kev.checkpoint
    torch.set_num_threads(ncpu)
    torch.set_num_interop_threads(1)
    torch.manual_seed(42)
    info=config["source_identity"]
    for module in (kev.checkpoint,kev.model):
        assert sha(Path(module.__file__))==info["native_sources"][module.__name__]
    assert all(version(pkg)==info[pkg] for pkg in ["torch","peft","transformers"])
    ckdir=hf/"hub/models--jaredpalmer--kev-4b/snapshots"/info["revision"]
    assert all(sha(ckdir/name)==value for name,value in info["release_files"].items())
    ck=Checkpoint(str(ckdir))
    assert ck.meta.base_revision==info["base_revision"]
    cfg=LoadOptions(dtype=torch.float32,merge=False,attn="sdpa",temperature=1.,backend="torch",
                    cuda_graphs=False,fused=False)
    tok,model=ck.load("cpu",cfg)
    model.eval().requires_grad_(False)
    assert model.hybrid and not model.option_isolation and not model.training
    assert next(model.lm.parameters()).dtype==model.head.q.weight.dtype==torch.float32
    return tok,model


def compute(q,tok,model,out,validate):
    import torch
    from kev_scale_stability_run import encode as tokenize
    start=time.monotonic()
    i=q["qid"]
    full=[c["id"] for c in q["candidates"]]
    full_enc=tokenize(q,full,tok,model)
    P=full_enc["opt"].index(0)
    ids=full_enc["ids"][:P]
    source=out.parent/"D/shared"/(i+".pt")
    donor=source.is_file()
    if donor:
        assert source.stat().st_uid==os.getuid() and not source.is_symlink()
        record=torch.load(source,map_location="cpu",weights_only=False)
        assert record["ids"]==ids and record["qid"]==i
        prefix=record["cache"]
    else:
        prefix=model.lm(input_ids=torch.tensor([ids]),use_cache=True).past_key_values
        if not any(i.endswith("-"+number) for number in ("0038","0093","0012","0047","0073","0066")):
            shared=out/"shared"
            shared.mkdir(exist_ok=True)
            tmp=shared/(i+".tmp")
            torch.save(dict(qid=i,ids=ids,cache=prefix,seconds=time.monotonic()-start),tmp)
            tmp.replace(shared/(i+".pt"))
    assert prefix.get_seq_length()==P
    prefix_seconds=time.monotonic()-start
    def score(enc,order):
        assert enc["ids"][:P]==ids and enc["opt"].index(0)==P and enc["pos"][:P]==full_enc["pos"][:P]
        h,=model._rows_hidden([(enc["ids"][P:],enc["pos"][P:])], cache=prefix,prefix_len=P)
        z=model.head(h[enc["decide_idx"][0]-P],h[torch.tensor(enc["opt_idx"][0])-P]).float()
        assert z.isfinite().all() and z.numel()==len(order) and prefix.get_seq_length()==P
        return dict(order=order,logits=z.tolist(),choice=order[z.argmax().item()],tokens=len(enc["ids"]),
                    input_ids_sha256=digest(encode(enc["ids"])))
    span=full
    route=[]
    while len(span)>1:
        options=[{"id":name,"text":DESCRIPTION+", ".join(steps)}
                 for name,steps in zip(("upper half","lower half"),halves(span),strict=True)]
        order=[o["id"] for o in options]
        enc=tokenize(dict(q,candidates=options),order,tok,model)
        selected=score(enc,order)
        kept=halves(span)[int(selected["choice"]=="lower half")]
        route.append(dict(selected,span=span,keep=kept))
        span=kept
    views={"original":score(full_enc,full)}
    cache={tuple(full):views["original"]}
    first=route[0]["keep"]
    top,rand=controls(full,views["original"]["logits"],i,len(first))
    for name,order in (("binary",first),("topk",top),("random",rand)):
        k=tuple(order)
        if k not in cache:
            cache[k]=score(tokenize(q,order,tok,model),order)
        views[name]=cache[k]
    validation=None
    if validate:
        z=model.forward_batch([full_enc])[0][0].float()
        delta=(z-torch.tensor(views["original"]["logits"])).abs().max().item()
        assert delta<0.005 and full[z.argmax().item()]==views["original"]["choice"],delta
        validation=dict(uncached=z.tolist(),max_abs_error=delta)
    return dict(qid=i,group=q["group"],route=route,terminal=span[0],views=views,validation=validation,
                shared_from_D=donor,prefix_seconds=prefix_seconds,prefix_tokens=P,prefix_sha256=digest(encode(ids)),
                elapsed=time.monotonic()-start)


def run(out,root):
    import fcntl
    path=out/"kev_cpu"
    lock=(path/"run.lock").open("a")
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    config=json.loads((path/"protocol.json").read_bytes())
    assert sha(out/"protocol.json")==config["parent_protocol"]==BASE_PROTOCOL
    assert sha(out/"queries.jsonl")==config["queries_sha256"]
    assert all(sha(Path(__file__).with_name(f))==h for f,h in config["code"].items())
    inp=sorted(rows(out/"queries.jsonl"),key=lambda q:len(q["evidence"]))
    qs={q["qid"]:q for q in inp}
    assert len(inp)==len(qs)==134
    print("loading",len(qs),flush=True)
    tok,model=load(root,config)
    import torch
    dest=path/"predictions.jsonl"
    identity=dict(protocol=sha(path/"protocol.json"),host=socket.gethostname(),device="cpu",
                  dtype="fp32",pid=os.getpid(),affinity=sorted(os.sched_getaffinity(0)),start=now())
    with (path/"runs.jsonl").open("ab") as f:
        f.write(encode(identity)+b"\n")
    saved=rows(dest) if dest.exists() else []
    rest={i for i in qs}-{r["qid"] for r in saved}
    assert len(saved)+len(rest)==len(qs)
    with torch.inference_mode(),dest.open("ab") as stream:
        while rest:
            available=[i for i in qs if i in rest and (out.parent/"D/shared"/(i+".pt")).is_file()]
            first=[i for i in list(qs)[:6] if i in rest]
            i=first[0] if first else (available[0] if available else next(i for i in reversed(qs) if i in rest))
            r=compute(qs[i],tok,model,out,len(rest)==len(qs))
            stream.write(encode(r)+b"\n")
            stream.flush()
            rest.remove(i)
            print(now(),134-len(rest),i,"shared",r["shared_from_D"],"seconds",round(r["elapsed"],2),flush=True)
    write(path/"complete.json",dict(protocol=identity["protocol"],predictions=sha(dest),traces=len(qs)))


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action",choices=["freeze","run"])
    cli.add_argument("--out",type=Path,default=OUT)
    cli.add_argument("--root",type=Path)
    args=cli.parse_args()
    if args.action=="freeze":
        freeze(args.out)
    else:
        run(args.out.resolve(),args.root.resolve())
