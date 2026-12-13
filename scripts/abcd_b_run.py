"""Run B in a dedicated directory with plan.jsonl, manifest.json and native scale runner."""
import argparse
from contextlib import ExitStack
import hashlib
import json
import os
from pathlib import Path
import time
from types import SimpleNamespace

import kev_scale_stability_run as native


def check(ok, msg):
    if not ok:
        raise ValueError(msg)


def input_digest(enc):
    return hashlib.sha256(json.dumps(enc["ids"], separators=(",", ":")).encode()).hexdigest()


def audit(qs, tok, model, meta):
    entries, seen = [], set()
    for q in qs:
        for v in q["views"]:
            ids = tuple(v["order"])
            k = (*native.qkey(q), ids)
            check(k not in seen, "Duplicate input")
            seen.add(k)
            enc = native.encode(q, ids, tok, model)
            digest = input_digest(enc)
            check(len(enc["ids"]) > 512, "A non-singleton menu needs the original batch plan")
            if v["arm"] == "cached":
                check(v["sha256"] == digest, "Input differs from cached IDs " + str(k))
            entries.append(dict(dataset=q["dataset"], qid=q["qid"], order=ids, arm=v["arm"],
                                tokens=len(enc["ids"]), input_ids_sha256=digest))
    check(len(seen) == meta["requests"] and sum(r["arm"] == "cached" for r in entries) == meta["cached"],
          "Wrong cache counts")
    path = Path("encoded.jsonl")
    path.write_bytes(b"".join(native.dump(r).encode() + b"\n" for r in entries))
    print("Verified", len(entries), "inputs including", meta["cached"], "cached IDs",
          "token range", min(r["tokens"] for r in entries), max(r["tokens"] for r in entries), flush=True)
    return entries


def run(args, qs, meta, stack):
    import torch
    import fcntl
    check(len(args.gpus.split(",")) == 1 and os.environ.get("CUDA_VISIBLE_DEVICES") == args.gpus,
          "Expose exactly the assigned GPU to the worker")
    lock = stack.enter_context(Path("run.lock").open("a"))
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    tok, model, identity, sync = native.release(args, stack)
    config = {k: v for k, v in identity.items() if k not in ("host", "physical_gpus", "gpus")}
    check(config == meta["identity"], "Model or framework differs: " +
          str({k:v for k,v in config.items() if v != meta["identity"].get(k)}))
    stack.enter_context(torch.inference_mode())
    entries = audit(qs, tok, model, meta)
    setup = dict(identity=identity, plan_sha256=args.sha256, runner_sha256=native.sha(native.__file__),
                 worker_sha256=native.sha(__file__), inputs_sha256=native.sha("encoded.jsonl"))
    if Path("setup.json").exists():
        check(setup == json.loads(Path("setup.json").read_bytes()), "Changed setup on resume")
    native.write_json(Path("setup.json"), setup)
    by_q = {native.qkey(q): q for q in qs}
    def score(r):
        q = by_q[native.qkey(r)]
        ids = tuple(r["order"])
        enc = native.encode(q, ids, tok, model)
        check(input_digest(enc) == r["input_ids_sha256"], "Drift from audited encoding")
        z, = native.logits(model, [enc])
        return native.row(args, q, ids, enc, z, 1)
    # Warm up and check the shortest, median and longest cached requests at source precision.
    cached = sorted((r for r in entries if r["arm"] == "cached"), key=lambda r: r["tokens"])
    probes = [cached[0], cached[len(cached)//2], cached[-1]]
    smoke = [score(r) for r in probes]
    Path("smoke.jsonl").write_bytes(b"".join(native.dump(r).encode()+b"\n" for r in smoke))
    print("Smoke predictions", [(r["qid"],r["tokens"],r["prediction"]) for r in smoke], flush=True)
    if args.smoke_only:
        return
    check(meta["smoke_sha256"] == native.sha("smoke.jsonl"), "Native replay differs at score precision")
    plan = [r for r in entries if r["arm"] == "missing"]
    allowed = {native.rkey(r) for r in plan}
    path = Path("new.jsonl")
    seen = native.recover(path, allowed)
    check(len(allowed) == meta["missing"], "Incorrect number of new requests")
    start = time.monotonic()
    done = 0
    with path.open("a", encoding="utf8") as out:
        for r in plan:
            key = native.rkey(r)
            if key in seen:
                continue
            result = score(r)
            out.write(native.dump(result) + "\n")
            out.flush()
            seen.add(key)
            done += 1
            if done == 1 or done % 25 == 0 or seen == allowed:
                print("Finished", len(seen), "/", len(allowed), "new requests;",
                      round(time.monotonic()-start, 2), "s this session", flush=True)
    sync()
    check(seen == allowed, "Unfinished panel")
    native.write_json(Path("complete.json"), dict(menus=len(seen), new_sha256=native.sha(path),
                      setup_sha256=native.sha("setup.json"), plan_sha256=args.sha256,
                      smoke_sha256=native.sha("smoke.jsonl")))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--hf", type=Path, required=True, help="Existing HF root containing hub/")
    p.add_argument("--gpus", default="0")
    p.add_argument("--audit-only", action="store_true", help="CPU tokenizer only, no model forward")
    p.add_argument("--smoke-only", action="store_true")
    args = p.parse_args()
    meta = json.loads(Path("manifest.json").read_bytes())
    args.questions, args.size = Path("plan.jsonl"), "4B"
    args.sha256 = meta["hashes"]["plan.jsonl"]
    check(native.sha(native.__file__) == meta["runner_sha256"], "Runner differs")
    os.environ["HF_HUB_CACHE"] = str(args.hf.resolve() / "hub")
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    qs = native.dataset(args)
    if args.audit_only:
        from kev.model import load_tokenizer, encode
        tok = load_tokenizer(meta["identity"]["base"], revision=meta["identity"]["base_revision"])
        audit(qs, tok, SimpleNamespace(encode=encode), meta)
    else:
        with ExitStack() as stack:
            run(args, qs, meta, stack)


if __name__ == "__main__":
    main()
