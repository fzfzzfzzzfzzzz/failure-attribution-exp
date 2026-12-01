"""Physically score every ordered frozen menu with the native and isolated-branch Kev."""
import argparse
from collections import defaultdict
import hashlib
import importlib.metadata
import json
import os
import socket
import subprocess
import sys
import time

from kev_liu_tree_who_run import BASE, ROOT, TREE_HASH, prep_tree, source_hashes, write_json
from kev_mcq_deletion_run import REVISION, WEIGHTS, digest, read_jsonl


OUT = ROOT / "results/who_dev_menu_robustness"
DATA = OUT / "requests.jsonl"
ARCHIVE = ROOT / "results/kev_liu_tree_who_dev/predictions.jsonl"
ARCHIVE_HASH = "fe5769a0613bb451f33e27dd553b8ae53f225e7e9812a57a843965bd58653995"


def group_rows(rows, shards):
    by_context = defaultdict(list)
    for row in rows:
        by_context[(row["state"], row["instruction"], row["question_id"])].append(row)
    groups = [[] for _ in range(shards)]
    cost = [0.0] * shards
    def estimate(group):
        branches = {s for r in group for s in r["menu"]}
        return len(group[0]["state"]) * (len(branches) + 2) + 2500 * len(group)
    for group in sorted(by_context.values(), key=estimate, reverse=True):
        i = min(range(shards), key=cost.__getitem__)
        groups[i].append(group)
        cost[i] += estimate(group)
    return groups


def encoded(tok, row, menu):
    from kev.api import SystemOneRequest, to_record
    qid = row["question_id"]
    body = dict(model="kev-4b", state=row["state"], questions={qid:dict(
        type="choice", instructions=row["instruction"], criteria=menu)})
    key = hashlib.sha256(json.dumps(body, ensure_ascii=False, separators=(",",":")).encode()).hexdigest()
    record, meta = to_record(SystemOneRequest(**body))
    return key, record, meta


def score_group(group, model, tok, tree, done):
    import torch
    from kev.api import to_answers
    from kev.model import SERVE_MAX_BRANCH, SERVE_MAX_STATE, admit, encode
    combined = {}
    for row in group:
        for label, text in row["menu"].items():
            assert label not in combined or combined[label] == text
            combined[label] = text
    row = group[0]
    _, rec, _ = encoded(tok, row, combined)
    enc = encode(tok, rec, max_state=SERVE_MAX_STATE, max_branch=SERVE_MAX_BRANCH, strict=True, option_isolation=True)
    assert not enc["state_truncated"]
    prepared = prep_tree(tree, enc, list(combined))
    prefix = model.prefix(enc)
    state_tokens = enc["state_tokens"]
    state_ids = enc["ids"][:state_tokens]
    assert state_tokens == prefix[0]
    for row in group:
        if row["sample_id"] in done:
            continue
        key, rec, meta = encoded(tok, row, row["menu"])
        assert key == row["sample_id"]
        native_enc = admit(model, tok, rec, truncate=False)
        assert native_enc["ids"][:state_tokens] == state_ids and native_enc["state_tokens"] == state_tokens
        assert not native_enc["state_truncated"]
        labels = list(row["menu"])
        assert meta[0]["keys"] == labels
        captures = []
        handle = model.head.register_forward_hook(lambda m, ins, out: captures.append(out.detach().float().cpu()))
        try:
            probs, _ = model.probs_batch([native_enc], [prefix], [False])
        finally:
            handle.remove()
        assert len(captures) == 1 and torch.allclose(captures[0].softmax(-1),probs[0][0])
        qid = row["question_id"]
        native = to_answers([probs[0][0].tolist()],meta)[qid]
        native["logits"] = dict(zip(labels,captures[0].tolist(),strict=True))
        reading, = tree.evaluate(prepared, [labels])
        logits = torch.tensor(list(reading["logits"].values()))
        assert torch.isfinite(logits).all() and torch.isfinite(captures[0]).all()
        structural = to_answers([logits.softmax(-1).tolist()],meta)[qid]
        structural["logits"] = reading["logits"]
        assert list(reading["logits"]) == labels and reading["n_tokens"] == len(native_enc["ids"])
        yield dict(sample_id=key, labels=labels, tokens=reading["n_tokens"],state_tokens=state_tokens,
                   native=native, tree=structural)


def source():
    from pathlib import Path
    evidence = source_hashes()
    evidence[Path(__file__).name] = digest(Path(__file__))
    assert evidence["kev_liu_tree.py"] == TREE_HASH
    return evidence


def run(args):
    import fcntl
    cache = ROOT/".cache/huggingface"
    os.environ.update(CUDA_VISIBLE_DEVICES=str(args.gpu), HF_HOME=str(cache), HF_HUB_CACHE=str(cache/"hub"),
        HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", OMP_NUM_THREADS="2", KEV_DTYPE="bf16", KEV_BACKEND="torch",
        KEV_ATTN="sdpa", KEV_FUSED="0", KEV_CUDA_GRAPHS="0", KEV_PREFIX_CACHE="0", KEV_DATE_FACTS="0",
        KEV_MAX_BATCH="1", KEV_MERGE="0", KEV_TEMPERATURE="1.0", KEV_TRUNCATE_STATES="0")
    sys.path.insert(0,str(ROOT/"vendor/kev"))
    import torch
    from kev.checkpoint import Checkpoint, LoadOptions
    from kev_liu_tree import TreeScorer
    torch.manual_seed(42)
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = True
    groups = group_rows(read_jsonl(DATA),args.shards)[args.index]
    part = OUT/"kev_shards"/f"{args.index:02}.jsonl"
    part.parent.mkdir(exist_ok=True)
    header = part.with_suffix(".json")
    expected = {r["sample_id"] for g in groups for r in g}
    identity = dict(data=digest(DATA), source=source(), weights=WEIGHTS, revision=REVISION,
                    base=BASE,index=args.index,shards=args.shards,rows_expected=len(expected))
    if header.exists():
        assert json.loads(header.read_text(encoding="utf8"))["identity"] == identity
    else:
        assert not part.exists()
        write_json(header,dict(identity=identity))
    existing = read_jsonl(part) if part.exists() else []
    done = {r["sample_id"] for r in existing}
    assert len(done) == len(existing) and done <= expected
    archive = {r["sample_id"]:r for r in read_jsonl(ARCHIVE)}
    assert len(archive) == 263 and digest(ARCHIVE) == ARCHIVE_HASH
    start = time.monotonic()
    with (ROOT/f".cache/p2_gpu{args.gpu}.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX|fcntl.LOCK_NB)
        free,mode = subprocess.check_output(["nvidia-smi","-i",str(args.gpu),"--query-gpu=memory.free,compute_mode",
            "--format=csv,noheader,nounits"],text=True).strip().split(", ")
        assert int(free) > 18000 and mode != "Prohibited"
        ckdir = cache/"hub/models--jaredpalmer--kev-4b/snapshots"/REVISION
        assert all(digest(ckdir/k) == v for k,v in WEIGHTS.items())
        ck = Checkpoint(str(ckdir))
        assert ck.meta.base_revision == BASE
        tok, model = ck.load("cuda",LoadOptions.from_env())
        assert model.dtype == "bfloat16" and not model.training and model.head.temperature == 1
        tree = TreeScorer(tok,model)
        with torch.inference_mode(), part.open("a",encoding="utf8",newline="\n") as f:
            for i,g in enumerate(groups):
                if all(r["sample_id"] in done for r in g):
                    continue
                for r in score_group(g,model,tok,tree,done):
                    key = r["sample_id"]
                    if key in archive:
                        old = archive[key]
                        assert old["tokens"] == r["tokens"] and old["labels"] == r["labels"]
                        for name in ("native","tree"):
                            assert all(old[name][k] == r[name][k] for k in ("choice","probabilities","logits")), (key, name, old[name], r[name])
                    f.write(json.dumps(r,ensure_ascii=False,allow_nan=False)+"\n")
                    f.flush()
                    done.add(key)
                print("group",i+1,len(groups),"requests",len(done),len(expected),flush=True)
        assert expected == done
        write_json(header,dict(identity=identity, output=digest(part), rows=len(done),
                packages={s:importlib.metadata.version(s) for s in ("torch","transformers","peft","triton")},
                hostname=socket.gethostname(), gpu=torch.cuda.get_device_name(),
                dtype="bfloat16",sdpa=True,tf32_matmul=False,tf32_cudnn=True,merge=False,
                seconds=time.monotonic()-start,peak_memory_mib=torch.cuda.max_memory_allocated()/2**20))


def merge(args):
    by_key, manifests = {}, []
    data_hash = digest(DATA)
    for i in range(args.shards):
        p = OUT/"kev_shards"/f"{i:02}.jsonl"
        meta = json.loads(p.with_suffix(".json").read_text(encoding="utf8"))
        entries = read_jsonl(p)
        assert meta["output"] == digest(p) and meta["rows"] == len(entries) == meta["identity"]["rows_expected"]
        assert meta["identity"]["data"] == data_hash and meta["identity"]["source"] == source()
        for r in entries:
            assert r["sample_id"] not in by_key
            by_key[r["sample_id"]] = r
        manifests.append(meta)
    data = read_jsonl(DATA)
    assert {r["sample_id"] for r in data} == set(by_key) and len(by_key) == len(data)
    assert digest(ARCHIVE) == ARCHIVE_HASH
    old = read_jsonl(ARCHIVE)
    for original in old:
        new = by_key[original["sample_id"]]
        for name in ("tree","native"):
            assert all(new[name][k] == original[name][k] for k in ("choice","probabilities","logits"))
    out = OUT/"kev_predictions.jsonl"
    tmp = out.with_suffix(".pending")
    with tmp.open("w",encoding="utf8",newline="\n") as f:
        for r in data:
            f.write(json.dumps(by_key[r["sample_id"]],ensure_ascii=False,allow_nan=False)+"\n")
    tmp.replace(out)
    write_json(OUT/"kev_manifest.json",dict(predictions_sha256=digest(out),requests_sha256=data_hash,
            rows=len(by_key),archive_sha256=ARCHIVE_HASH,all_original_logits_exact=len(old),shards=manifests))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("run","merge"))
    p.add_argument("--gpu",type=int,default=0)
    p.add_argument("--index",type=int,default=0)
    p.add_argument("--shards",type=int,default=8)
    args = p.parse_args()
    if args.stage == "run":
        run(args)
    else:
        merge(args)
