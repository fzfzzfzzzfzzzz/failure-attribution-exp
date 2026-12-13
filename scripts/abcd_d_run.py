"""Execute new native and tree forwards on D. No labels or prior scores are read."""
import argparse
from contextlib import ExitStack
import hashlib
from importlib.metadata import version
import json
import math
import os
from pathlib import Path
import socket
import subprocess
import sys
import time

from kev_mcq_deletion_run import REVISION, WEIGHTS, digest, read_jsonl
from kev_liu_tree_who_run import BASE, prep_tree, write_json


def parse():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True, help="Existing root with .cache/huggingface and vendor/kev")
    p.add_argument("--directory", type=Path, default=Path.cwd())
    p.add_argument("--gpu", type=int)
    p.add_argument("--cpu", action="store_true")
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--shards", type=int, default=1)
    p.add_argument("--index", type=int, default=0)
    p.add_argument("--smoke", action="store_true")
    args = p.parse_args()
    assert args.cpu == (args.gpu is None) and 0 <= args.index < args.shards
    return args


def load_model(args):
    cache = args.root/".cache/huggingface"
    gpu = ""
    if not args.cpu:
        gpu, used = subprocess.check_output(["nvidia-smi","-i",str(args.gpu),
                "--query-gpu=uuid,memory.used","--format=csv,noheader,nounits"],text=True).strip().split(", ")
        assert int(used) < 700, (gpu, used)
    os.environ.update(CUDA_VISIBLE_DEVICES=gpu, HF_HOME=str(cache), HF_HUB_CACHE=str(cache/"hub"),
                      HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", OMP_NUM_THREADS=str(args.threads),
                      MKL_NUM_THREADS=str(args.threads), KEV_BACKEND="torch", KEV_ATTN="sdpa", KEV_FUSED="0",
                      KEV_MERGE="0", KEV_CUDA_GRAPHS="0", KEV_TRUNCATE_STATES="0", KEV_MAX_BATCH="1",
                      KEV_PREFIX_CACHE="0", KEV_TEMPERATURE="1.0", KEV_DATE_FACTS="0", KEV_LORA_SCALE="1",
                      TOKENIZERS_PARALLELISM="false")
    sys.path.insert(0, str(args.root/"vendor/kev"))
    import torch
    from kev.checkpoint import Checkpoint, LoadOptions
    from kev_liu_tree import TreeScorer
    torch.set_num_threads(args.threads)
    torch.manual_seed(42)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    ckdir = cache/"hub/models--jaredpalmer--kev-4b/snapshots"/REVISION
    assert all(digest(ckdir/k) == v for k,v in WEIGHTS.items())
    ck = Checkpoint(str(ckdir))
    assert ck.meta.base_revision == BASE
    dtype = torch.float32 if args.cpu else torch.bfloat16
    opts = LoadOptions(dtype=dtype, merge=False, attn="sdpa", temperature=1., backend="torch",
                       cuda_graphs=False, fused=False)
    tok, model = ck.load("cpu" if args.cpu else "cuda", opts)
    model.eval().requires_grad_(False)
    assert not model.option_isolation and next(model.lm.parameters()).dtype == dtype
    assert model.head.q.weight.dtype == torch.float32
    scorer = TreeScorer(tok,model)
    meta = dict(host=socket.gethostname(), uuid=gpu, device="cpu" if args.cpu else torch.cuda.get_device_name(),
                physical=args.gpu, cuda=torch.version.cuda, precision=str(dtype), head="fp32",
                attention="sdpa", fused=False, merge=False, revision=REVISION, base_revision=BASE,
                weights=WEIGHTS, packages={p:version(p) for p in ("torch", "transformers", "peft")},
                scripts={n:digest(Path(__file__).with_name(n)) for n in
                         ("abcd_d_run.py", "kev_liu_tree.py", "kev_liu_tree_who_run.py", "kev_mcq_deletion_run.py")},
                vendor={n:digest(args.root/"vendor/kev/kev"/n) for n in ("model.py","api.py","checkpoint.py")})
    return tok, model, scorer, meta


def encode_view(r, order, tok, model):
    from kev.api import SystemOneRequest, to_record
    from kev.model import SERVE_MAX_BRANCH, SERVE_MAX_STATE, admit, encode
    prompt = dict(type="choice", instructions=r["instruction"], criteria={i:r["menu"][i] for i in order})
    rec, meta = to_record(SystemOneRequest(model="Kev", state=r["state"], questions={r["question_id"]:prompt}))
    assert meta[0]["keys"] == order and meta[0]["id"] == r["question_id"]
    native = admit(model, tok, rec, truncate=False)
    isolated = encode(tok, rec, max_state=SERVE_MAX_STATE, max_branch=SERVE_MAX_BRANCH, strict=True,
                      option_isolation=True)
    assert not native["state_truncated"] and not isolated["state_truncated"]
    assert all(native[key] == isolated[key] for key in ("ids","opt_idx","decide_idx","state_tokens"))
    return native, isolated


def measure(r, order, tok, model, tree, sync, flip):
    enc, iso = encode_view(r, order, tok, model)
    raw = json.dumps(enc["ids"], separators=(",", ":")).encode()
    info = dict(order=order, tokens=len(enc["ids"]), input_ids_sha256=hashlib.sha256(raw).hexdigest(),
                state_tokens=enc["state_tokens"], first="tree" if flip else "native")
    def native_read():
        return model.forward_batch([enc])[0][0].float().tolist()
    def tree_read():
        prepared = prep_tree(tree, iso, order)
        score, = tree.evaluate(prepared, [order])
        assert score["n_tokens"] == len(enc["ids"]) and list(score["logits"]) == order
        return list(score["logits"].values())
    for key, fn in ([("native", native_read), ("tree", tree_read)][::(-1 if flip else 1)]):
        sync()
        t = time.perf_counter()
        z = fn()
        sync()
        seconds = time.perf_counter()-t
        assert len(z) == len(order) and all(map(math.isfinite,z))
        info[key] = dict(logits=z, choice=order[z.index(max(z))], seconds=seconds)
    return info


def execute(args):
    path = args.directory
    inp = path/"inputs.jsonl"
    assert digest(inp) == json.loads((path/"freeze.json").read_bytes())["inputs_sha256"]
    rows = sorted(read_jsonl(inp), key=lambda r:-len(r["state"]))
    assert all(set(r) == {"qid","state","question_id","instruction","menu","short"} for r in rows)
    warm = rows[-1]
    rows = rows[args.index::args.shards]
    print("loading", args.index, len(rows), flush=True)
    tok, model, tree, meta = load_model(args)
    import torch
    sync = (lambda: None) if args.cpu else torch.cuda.synchronize
    meta.update(inputs=digest(inp), n=len(rows), index=args.index, shards=args.shards, threads=args.threads)
    with torch.inference_mode():
        print("warmup",warm["qid"], flush=True)
        tiny = measure(warm, warm["short"]["dependency"][:1], tok, model, tree, sync, False)
        print("warmup complete", tiny, flush=True)
        if args.smoke:
            return
        target = path/f"shard{args.index:02}.jsonl"
        manifest = target.with_suffix(".json")
        if manifest.exists():
            assert json.loads(manifest.read_bytes())["identity"] == meta
        else:
            assert not target.exists()
            write_json(manifest, dict(identity=meta))
        old = read_jsonl(target) if target.exists() else []
        assert [r["qid"] for r in old] == [r["qid"] for r in rows[:len(old)]]
        with target.open("a",encoding="utf8",newline="\n") as stream:
            for j, row in enumerate(rows[len(old):], len(old)):
                t0 = time.perf_counter()
                views = {}
                for k,(name, order) in enumerate({"full":list(row["menu"]),**row["short"]}.items()):
                    views[name] = measure(row, order, tok, model, tree, sync, bool((j+k+args.index)%2))
                result = dict(qid=row["qid"], views=views, elapsed=time.perf_counter()-t0)
                stream.write(json.dumps(result, allow_nan=False)+"\n")
                stream.flush()
                print(j+1,len(rows),row["qid"],round(result["elapsed"],3),flush=True)
        write_json(manifest, dict(identity=meta,sha256=digest(target),rows=len(rows),
                                  peak_mib=None if args.cpu else torch.cuda.max_memory_allocated()/2**20))


if __name__ == "__main__":
    import fcntl
    args = parse()
    with ExitStack() as stack:
        locks = [args.directory/f"shard{args.index:02}.lock"]
        if not args.cpu:
            locks.append(args.root/f".cache/p2_gpu{args.gpu}.lock")
        for name in locks:
            f = stack.enter_context(name.open("a"))
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        execute(args)
