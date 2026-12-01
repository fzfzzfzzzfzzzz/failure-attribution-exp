"""Score frozen Who&When menus with the published Kev pointer and its tree adaptation."""
import argparse
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import time

from kev_mcq_deletion_run import REVISION, WEIGHTS, digest, read_jsonl


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/kev_liu_tree_who_dev"
DATA = OUT / "frozen_menus.jsonl"
TREE_HASH = "25c51d6d87d44e60ec4e612ed633b55b863cb4423cae14fe4ddba8978a00469a"
BASE = "1001bb4d826a52d1f399e183466143f4da7b741b"


def source_hashes():
    sources = [Path(__file__), ROOT/"scripts/kev_liu_tree.py", ROOT/"vendor/kev/kev/model.py",
               ROOT/"vendor/kev/kev/api.py", ROOT/"vendor/kev/kev/checkpoint.py"]
    return {x.name:digest(x) for x in sources}


def prep_tree(tree, encoded, labels):
    """Prepare the previous scorer's branch banks from an arbitrary encoded choice request.

    Run the same full prefix+option forwards as TreeScorer.prepare. Discard each
    redundant full-attention prefix immediately to fit long traces on a single card.
    """
    import torch
    from kev_liu_tree import Prepared
    tags = encoded["opt"]
    P = tags.index(0)
    spans = []
    left = P
    for j, right in enumerate(encoded["opt_idx"][0]):
        branch = range(left, right + 1)
        assert tags[left:right+1] == [j] * len(branch)
        assert encoded["pos"][left:right+1] == list(range(P, P + len(branch)))
        spans.append(branch)
        left = right + 1
    assert encoded["decide_idx"] == [left] and left == len(tags) - 1
    assert encoded["pos"][left] == P + max(map(len, spans))
    ids = encoded["ids"]

    def run(tokens):
        return tree.model.lm(input_ids=torch.tensor([tokens], device=tree.device), use_cache=True)

    # The caches are computed once per distinct prefix / full branch, as in the MCQ implementation.
    layers = tree.trunk.layers
    full_layers = [i for i, layer in enumerate(layers) if layer.block_type == "full_attention"]
    prefix = run(ids[:P]).past_key_values
    banks = [([], []) for _ in layers]
    for i in full_layers:
        banks[i][0].append(prefix.layers[i].keys)
        banks[i][1].append(prefix.layers[i].values)
    del prefix
    endpoints = []
    for branch in spans:
        output = run(ids[:P] + ids[branch.start:branch.stop])
        endpoints.append(output.last_hidden_state[0,-1].float().clone())
        cache = output.past_key_values
        for i, layer in enumerate(layers):
            first, second = banks[i]
            if layer.block_type == "full_attention":
                first.append(cache.layers[i].keys[:, :, P:].clone())
                second.append(cache.layers[i].values[:, :, P:].clone())
            else:
                assert layer.block_type == "linear_attention"
                first.append(cache.get_conv_state(i, state_idx=0))
                second.append(cache.get_recurrent_state(i, state_idx=0))
        del output, cache
    merged = []
    for i,(first, second) in enumerate(banks):
        dim = 2 if i in full_layers else 0
        merged.append((torch.cat(first, dim=dim), torch.cat(second, dim=dim)))
    return Prepared(tuple(labels), P, spans, ids[left], torch.stack(endpoints), merged)


def score_row(row, tok, model, tree):
    import torch
    from kev.api import SystemOneRequest, to_answers, to_record
    from kev.model import SERVE_MAX_BRANCH, SERVE_MAX_STATE, admit, encode
    qid = row["question_id"]
    menu = row["menu"]
    body = dict(model="kev-4b", state=row["state"], questions={qid:dict(
        type="choice", instructions=row["instruction"], criteria=menu)})
    key = hashlib.sha256(json.dumps(body, ensure_ascii=False, separators=(",",":")).encode()).hexdigest()
    assert row["sample_id"] == key
    rec, meta = to_record(SystemOneRequest(**body))
    labels = list(menu)
    assert meta[0]["keys"] == labels
    standard = admit(model, tok, rec, truncate=False)
    isolated = encode(tok, rec, max_state=SERVE_MAX_STATE, max_branch=SERVE_MAX_BRANCH, strict=True, option_isolation=True)
    assert standard["ids"] == isolated["ids"] and len(standard["ids"]) == row["expected_tokens"]
    assert standard["opt_idx"] == isolated["opt_idx"] and standard["decide_idx"] == isolated["decide_idx"]
    assert not standard["state_truncated"] and standard["state_tokens"] == standard["seg"].count(0)
    native_z = []
    hook = model.head.register_forward_hook(lambda m,ins,out: native_z.append(out.detach().float().cpu()))
    try:
        ps, _ = model.probs_batch([standard], [None], [False])
    finally:
        hook.remove()
    assert len(native_z) == 1 and torch.allclose(native_z[0].softmax(-1), ps[0][0])
    native = to_answers([ps[0][0].tolist()], meta)[qid]
    prepared = prep_tree(tree, isolated, labels)
    reading, = tree.evaluate(prepared, [labels])
    tree_logits = torch.tensor(list(reading["logits"].values()))
    assert list(reading["logits"]) == labels and reading["n_tokens"] == row["expected_tokens"]
    assert all(torch.isfinite(s).all().item() for s in (native_z[0], tree_logits))
    structural = to_answers([tree_logits.softmax(-1).tolist()], meta)[qid]
    return dict(sample_id=key, tokens=len(standard["ids"]), state_tokens=standard["state_tokens"], labels=labels,
                native=dict(choice=native["choice"], probabilities=native["probabilities"],
                            logits=dict(zip(labels,native_z[0].tolist(),strict=True))),
                tree=dict(choice=structural["choice"], probabilities=structural["probabilities"], logits=reading["logits"]))


def write_json(path, obj):
    tmp = path.with_suffix(".writing")
    tmp.write_text(json.dumps(obj,ensure_ascii=False,indent=2)+"\n", encoding="utf8")
    tmp.replace(path)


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
    sources = source_hashes()
    assert sources["kev_liu_tree.py"] == TREE_HASH
    ckdir = cache/"hub/models--jaredpalmer--kev-4b/snapshots"/REVISION
    assert all(digest(ckdir/k) == v for k,v in WEIGHTS.items())
    ck = Checkpoint(str(ckdir))
    assert ck.meta.base_revision == BASE
    rows = sorted(read_jsonl(DATA),key=lambda r:-r["expected_tokens"])[args.index::args.shards]
    assert rows and len({r["sample_id"] for r in rows}) == len(rows)
    parts = OUT/"shards"
    parts.mkdir(exist_ok=True)
    file = parts/f"{args.index:02}.jsonl"
    identity = dict(data=digest(DATA), source=sources, weights=WEIGHTS, revision=REVISION, base=BASE,
                    index=args.index, shards=args.shards, rows_expected=len(rows))
    header = file.with_suffix(".json")
    if header.exists():
        old_meta = json.loads(header.read_text(encoding="utf8"))
        assert old_meta["identity"] == identity
    else:
        assert not file.exists()
        write_json(header,dict(identity=identity))
    # A line is durable before beginning the next long record. Reject partial/mismatched evidence on resume.
    existing = read_jsonl(file) if file.exists() else []
    assert [r["sample_id"] for r in existing] == [r["sample_id"] for r in rows[:len(existing)]]
    with (ROOT/f".cache/p2_gpu{args.gpu}.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX|fcntl.LOCK_NB)
        free,mode = subprocess.check_output(["nvidia-smi","-i",str(args.gpu),"--query-gpu=memory.free,compute_mode",
            "--format=csv,noheader,nounits"],text=True).strip().split(", ")
        assert int(free)>18000 and mode!="Prohibited"
        tok, model = ck.load("cuda", LoadOptions.from_env())
        assert model.dtype == "bfloat16" and model.head.temperature == 1 and not model.training
        tree = TreeScorer(tok,model)
        with torch.inference_mode(), file.open("a",encoding="utf8",newline="\n") as f:
            for i, row in enumerate(rows[len(existing):], len(existing)):
                start = time.monotonic()
                torch.cuda.reset_peak_memory_stats()
                record = score_row(row,tok,model,tree)
                record.update(seconds=time.monotonic()-start, peak_memory_mib=torch.cuda.max_memory_allocated()/2**20)
                f.write(json.dumps(record,ensure_ascii=False,allow_nan=False)+"\n")
                f.flush()
                print(i+1,len(rows),row["expected_tokens"],round(record["seconds"],2),round(record["peak_memory_mib"]),flush=True)
    write_json(header,dict(identity=identity, output=digest(file), rows=len(read_jsonl(file)),
                        packages={s:importlib.metadata.version(s) for s in ("torch","transformers","peft","triton")},
                        hostname=socket.gethostname(), gpu=torch.cuda.get_device_name(), cuda=torch.version.cuda,
                        dtype="bfloat16", sdpa=True, fused=False, tf32_matmul=False, tf32_cudnn=True, merge=False))


def merge(args):
    table = {}
    manifests = []
    sources = source_hashes()
    for i in range(args.shards):
        part = OUT/"shards"/f"{i:02}.jsonl"
        meta = json.loads(part.with_suffix(".json").read_text(encoding="utf8"))
        rows = read_jsonl(part)
        assert meta["output"] == digest(part) and meta["rows"] == len(rows) == meta["identity"]["rows_expected"]
        assert meta["identity"]["data"] == digest(DATA) and meta["identity"]["source"] == sources
        manifests.append(meta)
        for r in rows:
            assert r["sample_id"] not in table
            table[r["sample_id"]] = r
    requests = read_jsonl(DATA)
    assert len(requests) == len(table) and {r["sample_id"] for r in requests} == set(table)
    raw = OUT/"predictions.jsonl"
    tmp = raw.with_suffix(".pending")
    with tmp.open("w",encoding="utf8",newline="\n") as f:
        for req in requests:
            f.write(json.dumps(table[req["sample_id"]],ensure_ascii=False,allow_nan=False)+"\n")
    tmp.replace(raw)
    write_json(OUT/"inference_manifest.json",dict(predictions_sha256=digest(raw), frozen_sha256=digest(DATA),
               source=sources, rows=len(table), shards=manifests))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage",choices=["run","merge"])
    p.add_argument("--shards",type=int,default=7)
    p.add_argument("--index",type=int,default=0)
    p.add_argument("--gpu",type=int,default=0)
    args = p.parse_args()
    if args.stage == "run":
        run(args)
    else:
        merge(args)
