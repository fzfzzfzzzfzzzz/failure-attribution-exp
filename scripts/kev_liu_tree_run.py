"""Compare unmodified FP32 Kev and the inference-only branch architecture on frozen MCQs."""
import argparse
from contextlib import ExitStack
import hashlib
import json
import math
import os
from pathlib import Path
import socket
import subprocess
import sys
import time

from guy_amit_mcq_deletion_run import ARMS, DATA, KEV, SAMPLE_SHA, permutations
from kev_mcq_deletion_run import INSTRUCTION, REVISION, WEIGHTS, Scorer, digest, json_line, read_jsonl, state_text


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/kev_liu_tree_mcq"
PRIOR_SHA = "e9a3d35013c7d183d87ac7fa7ba2a5eaf696180644f0d1e97f91ca192d3b575c"


def atomic_json(path, data):
    staging = path.with_suffix(".writing")
    staging.write_text(json_line(data)+"\n", encoding="utf8")
    staging.replace(path)


def winners(logits):
    high = max(logits.values())
    return {k for k, v in logits.items() if v == high}


def model_sources(variant):
    paths = [Path(__file__), Path(__file__).with_name("kev_mcq_deletion_run.py"),
             Path(__file__).with_name("guy_amit_mcq_deletion_run.py"), ROOT/"vendor/kev/kev/model.py"]
    if variant == "tree_fp32":
        paths.append(Path(__file__).with_name("kev_liu_tree.py"))
    return {p.name:digest(p) for p in paths}


def choose_reader(args, model, tok, stack):
    if args.variant == "tree_fp32":
        from kev_liu_tree import TreeScorer
        scorer = TreeScorer(tok, model)
        def make(state, menu):
            prepared = scorer.prepare(state, menu)
            def read(menus):
                result = []
                for i in range(0, len(menus), args.batch_size):
                    group = menus[i:i+args.batch_size]
                    result.extend(scorer.evaluate(prepared, group))
                return result
            return read
        return make
    scorer = Scorer(tok, model, stack)
    def make(state, menu):
        def read(menus):
            result = []
            for labels in menus:
                acc, _, _ = scorer.evaluate(state, {k:menu[k] for k in labels})
                result.append(dict(logits=acc["logits"], n_tokens=acc["input_tokens"]))
            return result
        return read
    return make


def run_shard(args, out):
    import fcntl
    cache = ROOT/".cache/huggingface"
    os.environ.update(CUDA_VISIBLE_DEVICES=str(args.gpu), HF_HOME=str(cache), HF_HUB_CACHE=str(cache/"hub"),
                      TRANSFORMERS_OFFLINE="1", HF_HUB_OFFLINE="1", OMP_NUM_THREADS="2", KEV_DTYPE="fp32",
                      KEV_BACKEND="torch", KEV_FUSED="0", KEV_MERGE="0", KEV_CUDA_GRAPHS="0",
                      KEV_TEMPERATURE="1.0", KEV_PREFIX_CACHE="0", KEV_DATE_FACTS="0", KEV_MAX_BATCH="1")
    sys.path.insert(0, str(ROOT/"vendor/kev"))
    import torch
    import transformers
    from kev.checkpoint import Checkpoint, LoadOptions
    anchor = out/f"{args.stage}_{args.index:02}.jsonl"
    if anchor.exists():
        meta = json.loads(anchor.with_suffix(".json").read_text())
        assert digest(anchor) == meta["sha256"] and meta["source"] == model_sources(args.variant)
        print("already completed", anchor, flush=True)
        return
    if args.stage == "delete":
        audit = json.loads((out/"order_audit.json").read_text())
        assert audit["rows"] == 600 and audit["source"] == model_sources(args.variant)
    items = read_jsonl(DATA)[args.index::args.shards]
    sensitive = {(r["dataset"],r["id"]) for r in read_jsonl(KEV) if r["arm"]=="stem_only" and r["events"]}
    assert len(sensitive) == 13
    start = time.monotonic()
    ckdir = cache/"hub/models--jaredpalmer--kev-4b/snapshots"/REVISION
    assert all(digest(ckdir/k) == v for k,v in WEIGHTS.items())
    with ExitStack() as stack:
        lock = stack.enter_context((ROOT/f".cache/p2_gpu{args.gpu}.lock").open("a"))
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        free, mode = subprocess.check_output(["nvidia-smi","-i",str(args.gpu),"--query-gpu=memory.free,compute_mode",
            "--format=csv,noheader,nounits"],text=True).strip().split(", ")
        assert int(free) >= 20500 and mode != "Prohibited"
        torch.manual_seed(42)
        torch.set_num_threads(2)
        torch.set_float32_matmul_precision("highest")
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        checkpoint = Checkpoint(str(ckdir))
        tok, model = checkpoint.load("cuda", LoadOptions.from_env())
        assert model.hybrid and not model.training and model.head.temperature == 1
        assert {p.dtype for p in model.parameters()} == {torch.float32}
        make = choose_reader(args, model, tok, stack)
        seen = set()
        pending = anchor.with_suffix(".pending")
        if pending.exists():
            old = read_jsonl(pending)
            seen = {(r["dataset"],r["id"],r["arm"]) for r in old}
            assert len(seen) == len(old)
            raise ValueError("Found incomplete unverified shard; move aside before retrying")
        count = 0
        with pending.open("w",encoding="utf-8",newline="\n") as f, torch.inference_mode():
            for i,item in enumerate(items):
                labels = [c["label"] for c in item["choices"]]
                menu = {c["label"]:c["text"] for c in item["choices"]}
                for arm in ARMS:
                    state = state_text(item,arm)
                    read = make(state,menu)
                    full, = read([labels])
                    row = dict(dataset=item["dataset"], id=item["id"], arm=arm, answerKey=item["answerKey"],
                               labels=labels, state_sha256=hashlib.sha256(state.encode()).hexdigest(), full=full)
                    if args.stage == "order":
                        exhaustive = arm == "stem_only" and (item["dataset"],item["id"]) in sensitive
                        tests = [list(p) for p in permutations(labels,exhaustive)]
                        row["reordered"] = [dict(order=m,**s) for m,s in zip(tests,read(tests),strict=True)]
                        row["repeat"], = read([labels])
                        count += len(tests)+2
                    else:
                        tests = [[k for k in labels if k!=rm] for rm in labels]
                        row["deleted"] = dict(zip(labels,read(tests),strict=True))
                        count += len(tests)+1
                    assert list(full["logits"]) == labels and all(math.isfinite(v) for v in full["logits"].values())
                    f.write(json_line(row)+"\n")
                f.flush()
                if i%10 == 0: print("items",i+1,"/",len(items),"evaluations",count,flush=True)
        meta = dict(variant=args.variant, stage=args.stage, source=model_sources(args.variant), sha256=digest(pending),
                    data_sha256=SAMPLE_SHA, weights_sha256=WEIGHTS, revision=REVISION, base=checkpoint.meta.base,
                    base_revision=checkpoint.meta.base_revision, rows=len(items)*len(ARMS), evaluations=count,
                    torch=torch.__version__, transformers=transformers.__version__, hostname=socket.gethostname(),
                    device=torch.cuda.get_device_name(), gpu=args.gpu, dtype="float32", tf32=False,
                    instruction=INSTRUCTION, tree_batch_size=args.batch_size, seconds=time.monotonic()-start)
        pending.replace(anchor)
        atomic_json(anchor.with_suffix(".json"),meta)


def merge(args,out):
    source = model_sources(args.variant)
    order, deleted, meta = {}, {}, []
    for phase,store in (("order",order),("delete",deleted)):
        if phase=="delete" and args.stage=="audit": break
        for i in range(args.shards):
            path = out/f"{phase}_{i:02}.jsonl"
            m = json.loads(path.with_suffix(".json").read_text())
            assert m["source"]==source and digest(path)==m["sha256"] and m["stage"] == phase
            meta.append(m)
            for r in read_jsonl(path):
                key = r["dataset"],r["id"],r["arm"]
                assert key not in store
                store[key] = r
    items = read_jsonl(DATA)
    expected = {(q["dataset"],q["id"],a) for q in items for a in ARMS}
    assert set(order) == expected and len(expected)==600
    if args.stage=="audit":
        moved, flips, repeats = 0,0,0
        for r in order.values():
            w = winners(r["full"]["logits"])
            repeats += winners(r["repeat"]["logits"]) != w
            for s in r["reordered"]:
                assert set(s["logits"])==set(r["labels"]) and list(s["logits"])==s["order"]
                assert s["n_tokens"]==r["full"]["n_tokens"]
                moved += 1
                flips += w != winners(s["logits"])
        audit = dict(rows=len(order), reorders=moved, changed=flips, changed_repeat=repeats, source=source)
        atomic_json(out/"order_audit.json",audit)
        print(audit,flush=True)
        return
    assert set(deleted)==expected
    final = out/"predictions.jsonl"
    pending = final.with_suffix(".pending")
    with pending.open("w",encoding="utf8",newline="\n") as stream:
        for item in items:
            for arm in ARMS:
                key = item["dataset"],item["id"],arm
                r,d = order[key], deleted[key]
                assert d["full"]==r["full"] and r["state_sha256"]==d["state_sha256"]
                assert list(d["deleted"])==r["labels"]
                r["deleted"] = d["deleted"]
                stream.write(json_line(r)+"\n")
    pending.replace(final)
    manifest = dict(revision=REVISION,variant=args.variant, shell_model="jaredpalmer/kev-4b",
                    predictions_sha256=digest(final),inputs_sha256=SAMPLE_SHA, prior_kev_sha256=PRIOR_SHA,
                    source=source,shards=meta, rows=len(order), evaluations=sum(m["evaluations"] for m in meta),
                    order_audit=json.loads((out/"order_audit.json").read_text()))
    atomic_json(out/"inference_manifest.json",manifest)
    print("merged",len(order),manifest["evaluations"],manifest["predictions_sha256"],flush=True)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("variant",choices=("native_fp32","tree_fp32"))
    p.add_argument("stage",choices=("order","audit","delete","merge"))
    p.add_argument("--gpu",type=int,default=0)
    p.add_argument("--index",type=int,default=0)
    p.add_argument("--shards",type=int,default=7)
    p.add_argument("--batch-size",type=int,default=4)
    args = p.parse_args()
    assert digest(DATA)==SAMPLE_SHA and digest(KEV)==PRIOR_SHA
    destination=OUT/args.variant
    destination.mkdir(parents=True,exist_ok=True)
    if args.stage in ("audit","merge"):
        merge(args,destination)
    else:
        run_shard(args,destination)
