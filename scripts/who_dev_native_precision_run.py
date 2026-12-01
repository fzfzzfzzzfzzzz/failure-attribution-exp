"""Replay the frozen native-Kev menus using the published FP32 checkpoint loader."""
import argparse
from contextlib import contextmanager
import fcntl
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import time

from who_dev_robustness_kev import BASE, ROOT, REVISION, WEIGHTS, digest, encoded, group_rows, read_jsonl, write_json


OUT = ROOT/"results/who_dev_native_precision"
DATA = OUT/"requests.jsonl"
PREV = ROOT/"results/who_dev_menu_robustness/kev_predictions.jsonl"
PREV_HASH = "7eb9191f6b9856e9c0255c1c0352059c252d7a083afb0365653f615e72c16f60"
SHARDS = OUT/"precision_shards"
DENSE_LIMIT = 3584


@contextmanager
def bounded_attention(limit=DENSE_LIMIT, block=0):
    import torch
    from torch.nn import functional as F
    from torch.nn.attention import SDPBackend, sdpa_kernel

    native = F.scaled_dot_product_attention

    def forward(q,k,v,*,attn_mask=None,dropout_p=0.,scale=None,is_causal=False,enable_gqa=False):
        options = dict(attn_mask=attn_mask,dropout_p=dropout_p,scale=scale,is_causal=is_causal,enable_gqa=enable_gqa)
        if q.size(-2)<=limit or not enable_gqa or not is_causal or q.size(-2)!=k.size(-2):
            return native(q,k,v,**options)
        assert attn_mask is None and dropout_p==0 and is_causal and k.size(-2)==q.size(-2)
        length=q.size(-2)
        out=torch.empty_like(q)
        with sdpa_kernel([SDPBackend.MATH]):
            # Attention heads are independent. Retain the original full-length
            # causal call and assign each query head its GQA key/value head.
            if block==0:
                repeat=q.size(-3)//k.size(-3)
                assert repeat*k.size(-3)==q.size(-3)
                for h in range(q.size(-3)):
                    j=h//repeat
                    out[:,h:h+1]=native(q[:,h:h+1],k[:,j:j+1],v[:,j:j+1],is_causal=True,scale=scale)
                return out
            pos=torch.arange(length,device=q.device)
            for start in range(0,length,block):
                end=min(start+block,length)
                # The native upper-left causal mask uses absolute row indices. Every
                # allowed key is still present, including tokens in previous blocks.
                mask=pos[start:end,None]>=pos[None,:end]
                out[...,start:end,:]=native(q[...,start:end,:],k[...,:end,:],v[...,:end,:],
                    attn_mask=mask,scale=scale,enable_gqa=True)
        return out

    try:
        F.scaled_dot_product_attention=forward
        yield
    finally:
        F.scaled_dot_product_attention=native


def score(model, query, meta, qid, prefix):
    import torch
    from kev.api import to_answers

    captured = []
    hook = model.head.register_forward_hook(lambda m,i,z: captured.append(z.detach().float().cpu()))
    try:
        p, _ = model.probs_batch([query], [prefix], [False])
    finally:
        hook.remove()
    z, = captured
    assert z.ndim == 1 and z.isfinite().all() and torch.allclose(z.softmax(-1), p[0][0])
    result = to_answers([p[0][0].tolist()], meta)[qid]
    return {k:result[k] for k in ("choice","probabilities")} | {"logits":dict(zip(meta[0]["keys"], z.tolist(),strict=True))}


def get_query(tok, model, row, old):
    from kev.model import admit

    key, record, meta = encoded(tok,row,row["menu"])
    query = admit(model,tok,record,truncate=False)
    assert not query["state_truncated"] and len(query["ids"]) == old["tokens"]
    assert row["sample_id"] == key and list(row["menu"]) == meta[0]["keys"] == old["labels"]
    assert query["state_tokens"] == old["state_tokens"]
    return query, meta


def run(args):
    cache = ROOT/".cache/huggingface"
    os.environ.update(CUDA_VISIBLE_DEVICES=str(args.gpu), HF_HOME=str(cache), HF_HUB_CACHE=str(cache/"hub"),
        HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", OMP_NUM_THREADS="2", KEV_BACKEND="torch", KEV_ATTN="sdpa",
        KEV_DTYPE="fp32", KEV_MERGE="0", KEV_FUSED="0", KEV_CUDA_GRAPHS="0", KEV_TEMPERATURE="1.0", KEV_MAX_BATCH="1",
        KEV_PREFIX_CACHE="0", KEV_DATE_FACTS="0", KEV_TRUNCATE_STATES="0")
    sys.path.insert(0,str(ROOT/"vendor/kev"))
    import torch
    from kev.checkpoint import Checkpoint, LoadOptions
    assert digest(PREV) == PREV_HASH
    previous = {r["sample_id"]:r for r in read_jsonl(PREV)}
    rows = read_jsonl(DATA)
    order = sorted((r["sample_id"] for r in rows), key=lambda k:(previous[k]["tokens"],k))
    largest_dense = next(k for k in reversed(order) if previous[k]["tokens"]<=DENSE_LIMIT)
    probes = {order[0],largest_dense,order[len(order)//2],order[-1]}
    groups = group_rows(rows,args.shards)[args.index]
    expected = {r["sample_id"] for g in groups for r in g}
    parts = SHARDS
    parts.mkdir(parents=True,exist_ok=True)
    file = parts/f"{args.index:02}.jsonl"
    header = file.with_suffix(".json")
    source_paths = [Path(__file__),ROOT/"scripts/who_dev_robustness_kev.py",
                    ROOT/"vendor/kev/kev/model.py",ROOT/"vendor/kev/kev/checkpoint.py",ROOT/"vendor/kev/kev/api.py"]
    identity = dict(requests_sha256=digest(DATA),previous_sha256=digest(PREV),source={p.name:digest(p) for p in source_paths},
                    checkpoint=REVISION,base=BASE,weights=WEIGHTS,shards=args.shards,index=args.index)
    if header.exists():
        assert json.loads(header.read_text())["identity"] == identity
    else:
        assert not file.exists()
        write_json(header,dict(identity=identity))
    seen = {r["sample_id"] for r in read_jsonl(file)} if file.exists() else set()
    assert seen <= expected
    probe_path = parts/f"{args.index:02}_checks.json"
    checks = json.loads(probe_path.read_text()) if probe_path.exists() else {}
    torch.set_num_threads(2)
    torch.manual_seed(42)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    ckdir = cache/"hub/models--jaredpalmer--kev-4b/snapshots"/REVISION
    assert all(digest(ckdir/k)==v for k,v in WEIGHTS.items())
    ck = Checkpoint(str(ckdir))
    assert ck.meta.base_revision == BASE
    start = time.monotonic()
    with (ROOT/f".cache/p2_gpu{args.gpu}.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        free,mode = subprocess.check_output(["nvidia-smi","-i",str(args.gpu),"--query-gpu=memory.free,compute_mode",
            "--format=csv,noheader,nounits"],text=True).strip().split(", ")
        assert int(free)>20500 and mode!="Prohibited"
        tok,model = ck.load("cuda",LoadOptions.from_env())
        assert {p.dtype for p in model.parameters()} == {torch.float32}
        assert model.dtype=="float32" and model.head.temperature==1 and not model.training
        with torch.inference_mode(),file.open("a",encoding="utf8",newline="\n") as stream:
            for g in groups:
                if all(r["sample_id"] in seen for r in g): continue
                first = g[0]
                first_query,_ = get_query(tok,model,first,previous[first["sample_id"]])
                with bounded_attention(): prefix = model.prefix(first_query)
                n_state = prefix[0]
                prefix_ids = first_query["ids"][:n_state]
                for r in g:
                    k = r["sample_id"]
                    if k in seen: continue
                    q,meta=get_query(tok,model,r,previous[k])
                    assert q["state_tokens"]==n_state and q["ids"][:n_state]==prefix_ids
                    with bounded_attention(): result = score(model,q,meta,r["question_id"],prefix)
                    if k in probes:
                        with bounded_attention(): fresh=score(model,q,meta,r["question_id"],None)
                        assert fresh==result
                        with bounded_attention(): uncached = model(q)[0].float().cpu()
                        with bounded_attention(limit=0,block=173):
                            alt=score(model,q,meta,r["question_id"],None)
                        alt_drift=max(abs(alt["logits"][x]-result["logits"][x]) for x in result["logits"])
                        names=list(r["menu"])
                        actual = torch.tensor(list(result["logits"].values()))
                        drift=(actual-uncached).abs().max().item()
                        assert torch.isfinite(uncached).all()
                        checks[k]=dict(tokens=len(q["ids"]),fresh_native_equal=True,fp32_choice=result["choice"],
                                       unsplit_choice=names[uncached.argmax().item()],unsplit_max_logit_delta=drift,
                                       alternate_block_choice=alt["choice"],alternate_block_max_logit_delta=alt_drift,
                                       primary_unmodified_attention=len(q["ids"])<=DENSE_LIMIT,
                                       unsplit_logits=dict(zip(names,uncached.tolist(),strict=True)))
                        write_json(probe_path,checks)
                    row=dict(sample_id=k,labels=list(r["menu"]),tokens=len(q["ids"]),state_tokens=n_state,**result)
                    stream.write(json.dumps(row,ensure_ascii=False,allow_nan=False)+"\n")
                    stream.flush()
                    seen.add(k)
                print("rows",len(seen),len(expected),flush=True)
                del prefix
        peak=torch.cuda.max_memory_allocated()/2**20
        assert seen==expected
        del model
        if probes & expected:
            import gc
            gc.collect()
            torch.cuda.empty_cache()
            torch.backends.cudnn.allow_tf32=True
            os.environ["KEV_DTYPE"]="bf16"
            tok,model=ck.load("cuda",LoadOptions.from_env())
            assert model.dtype=="bfloat16"
            with torch.inference_mode():
                for r in rows:
                    k=r["sample_id"]
                    if k not in probes & expected: continue
                    q,meta=get_query(tok,model,r,previous[k])
                    result=score(model,q,meta,r["question_id"],None)
                    old=previous[k]["native"]
                    assert all(result[f]==old[f] for f in result)
                    checks[k]["bf16_decision_probability_logits_exact"]=True
        assert set(checks)==probes & expected
        write_json(header,dict(identity=identity,output_sha256=digest(file),rows=len(seen),gpu=torch.cuda.get_device_name(),
                cuda=torch.version.cuda,hostname=socket.gethostname(),packages={m:importlib.metadata.version(m) for m in
                ("torch","transformers","peft","triton")},dtype="float32",tf32_matmul=False,tf32_cudnn=False,
                attention="sdpa",large_gqa_heads_per_call=1,dense_unmodified_through=DENSE_LIMIT,
                merge=False,fused=False,truncated=False,seconds=round(time.monotonic()-start,3),
                peak_mib=round(peak,1),checks=checks))


def merge(args):
    raw, shards, checks = {},[],{}
    for i in range(args.shards):
        file=SHARDS/f"{i:02}.jsonl"
        m=json.loads(file.with_suffix(".json").read_text())
        rc=read_jsonl(file)
        assert digest(file)==m["output_sha256"] and len(rc)==m["rows"]
        assert m["identity"]["requests_sha256"]==digest(DATA) and m["identity"]["previous_sha256"]==PREV_HASH
        assert not set(checks)&set(m["checks"])
        checks.update(m["checks"])
        for r in rc:
            assert r["sample_id"] not in raw
            raw[r["sample_id"]]=r
        shards.append(m)
    requests=read_jsonl(DATA)
    assert len(checks)==4 and all(c["bf16_decision_probability_logits_exact"] and c["fresh_native_equal"] for c in checks.values())
    assert set(raw)=={r["sample_id"] for r in requests} and len(raw)==len(requests)
    file=OUT/"predictions.jsonl"
    staged=file.with_suffix(".pending")
    with staged.open("w",encoding="utf8",newline="\n") as f:
        for r in requests: f.write(json.dumps(raw[r["sample_id"]],ensure_ascii=False,allow_nan=False)+"\n")
    staged.replace(file)
    write_json(OUT/"inference_manifest.json",dict(rows=len(raw),predictions_sha256=digest(file),requests_sha256=digest(DATA),
               previous_sha256=PREV_HASH,checks=checks,shards=shards))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("run","merge"))
    parser.add_argument("--gpu",type=int,default=0)
    parser.add_argument("--index",type=int,default=0)
    parser.add_argument("--shards",type=int,default=8)
    args=parser.parse_args()
    if args.stage=="run": run(args)
    else: merge(args)
