"""Run every frozen logical menu, including repeated orders, as an independent native request."""
import argparse
from contextlib import ExitStack
import hashlib
import json
import math
import os
from pathlib import Path
import random
import time

import kev_scale_stability_run as native


def key(r):
    return r["dataset"], r["qid"], r["view_id"]


def panel(args):
    if native.sha(args.questions) != args.sha256:
        raise ValueError("Input SHA256 differs from frozen manifest")
    qs = native.records(args.questions)
    if not qs or len({native.qkey(q) for q in qs}) != len(qs):
        raise ValueError("Expected unique nonempty questions")
    for q in qs:
        if set(q) & {"label", "answer", "gold", "gold_id", "gold_ids", "rationale", "answerKey"}:
            raise ValueError("Private field in inference input")
        choices = {c["id"] for c in q["candidates"]}
        if len(choices) != len(q["candidates"]):
            raise ValueError("Duplicate candidate IDs")
        if not q["views"] or len({v["view_id"] for v in q["views"]}) != len(q["views"]):
            raise ValueError("Empty or duplicated logical views")
        for v in q["views"]:
            order, overrides = v["order"], v.get("overrides", {})
            if len(set(order)) != len(order) or len(order) < 2 or not set(order) <= choices | set(overrides):
                raise ValueError("Malformed logical menu")
            if not set(overrides) <= set(order) or not all(isinstance(t, str) for t in overrides.values()):
                raise ValueError("Invalid replacement texts")
    return qs


def encode(q, view, tok, model):
    if not view.get("overrides"):
        return native.encode(q, view["order"], tok, model)
    choices = {c["id"]: c["text"] for c in q["candidates"]}
    choices.update(view["overrides"])
    q = {**q, "candidates": [{"id": i, "text": t} for i, t in choices.items()]}
    return native.encode(q, view["order"], tok, model)


def span_data(enc, n):
    ends, = enc["opt_idx"]
    if len(ends) != n:
        raise ValueError("Incorrect option pointer count")
    starts = [enc["opt"].index(0)] + [end + 1 for end in ends[:-1]]
    digests = []
    for i, (start, end) in enumerate(zip(starts, ends)):
        if end <= start or enc["opt"][start:end+1] != [i] * (end-start+1):
            raise ValueError("Incorrect native option span")
        data = json.dumps(enc["ids"][start:end+1], separators=(",", ":")).encode()
        digests.append(hashlib.sha256(data).hexdigest())
    return dict(choice_positions=ends, choice_starts=starts, choice_span_sha256=digests)


def plan(qs):
    return {(*native.qkey(q), v["view_id"]): v["order"] for q in qs for v in q["views"]}


def validate(r, expected, model):
    if (r["model"] != model or r["order"] != expected[key(r)] or r["physical_batch"] != 1
            or not 0 < r["seconds"] < math.inf or not r["warm"]):
        raise ValueError("Invalid request metadata")
    n = len(r["order"])
    if any(len(r[k]) != n for k in ("logits", "choice_positions", "choice_starts", "choice_span_sha256")):
        raise ValueError("Invalid candidate metadata")
    if not all(map(math.isfinite, r["logits"])) or r["prediction"] != r["order"][r["logits"].index(max(r["logits"]))]:
        raise ValueError("Invalid native score")
    if not all(0 <= a < b < r["tokens"] for a, b in zip(r["choice_starts"], r["choice_positions"])):
        raise ValueError("Invalid pointer bounds")


def recover(path, expected, model):
    seen = set()
    if path.exists():
        with path.open("rb+") as f:
            offset = 0
            for line in f:
                if not line.endswith(b"\n"):
                    f.truncate(offset)
                    break
                r = json.loads(line)
                validate(r, expected, model)
                if key(r) in seen:
                    raise ValueError("Duplicate physical execution in saved data")
                seen.add(key(r))
                offset += len(line)
    return seen


def run_shard(args, folder, qs, tok, model, info, sync):
    import fcntl
    import torch
    folder.mkdir(parents=True, exist_ok=True)
    with (folder/"worker.lock").open("a") as lock, torch.inference_mode():
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        setup = dict(identity=info, questions_sha256=args.sha256, runner_sha256=native.sha(__file__),
                     loader_sha256=native.sha(native.__file__), shard=folder.name, num_questions=len(qs),
                     physical_batch=1, schedule="Per-question view shuffling with deterministic SHA256 seed",
                     timing="Warm CUDA-synchronized wall time from admission through forward and argmax")
        setup_file, out = folder/"setup.json", folder/"predictions.jsonl"
        if setup_file.is_file() and json.loads(setup_file.read_bytes()) != setup:
            raise ValueError("Incompatible setup on resume")
        native.write_json(setup_file, setup)
        expected = plan(qs)
        done = recover(out, expected, info["model"])
        if (folder/"complete.json").is_file():
            completed = json.loads((folder/"complete.json").read_bytes())
            if done != set(expected) or completed["predictions_sha256"] != native.sha(out):
                raise ValueError("Modified completed shard")
            return
        if qs:
            lengths = sorted(qs, key=lambda q: len(q["evidence"]))
            for q in (lengths[0], lengths[-1]):
                native.logits(model, [encode(q, q["views"][0], tok, model)])
            sync()
        with out.open("a", encoding="utf8", newline="\n") as f:
            for q in qs:
                views = list(q["views"])
                random.Random(native.rank("followup-view-order", q)).shuffle(views)
                for v in views:
                    k = (*native.qkey(q), v["view_id"])
                    if k in done:
                        continue
                    sync()
                    start = time.perf_counter()
                    enc = encode(q, v, tok, model)
                    z, = native.logits(model, [enc])
                    winner = v["order"][z.index(max(z))]
                    sync()
                    elapsed = time.perf_counter() - start
                    r = native.row(args, q, v["order"], enc, z, 1)
                    r.update(view_id=v["view_id"], seconds=elapsed, warm=True,
                             **span_data(enc, len(v["order"])))
                    if r["prediction"] != winner:
                        raise ValueError("Timed argmax mismatch")
                    validate(r, expected, info["model"])
                    f.write(native.dump(r) + "\n")
                    f.flush()
                    done.add(k)
        if done != set(expected):
            raise ValueError("Incomplete logical menu panel")
        native.write_json(folder/"complete.json", dict(questions_sha256=args.sha256, rows=len(done),
                          predictions_sha256=native.sha(out)))
        print(folder.name, "complete", len(done), flush=True)


def merge(args, groups):
    rows, setups, identities = [], [], set()
    for i, qs in enumerate(groups):
        folder = args.out/native.part_name(i, args.shards)
        s = json.loads((folder/"setup.json").read_bytes())
        c = json.loads((folder/"complete.json").read_bytes())
        path = folder/"predictions.jsonl"
        if c["questions_sha256"] != args.sha256 or s["questions_sha256"] != args.sha256 or c["predictions_sha256"] != native.sha(path):
            raise ValueError("Changed shard or panel")
        identity = s["identity"]
        frozen = ("model","revision","base_revision","release_files","base_digests","native_sources","placement","parity",
                  "precision","head_dtype","temperature","merged","attention","cuda_graphs","fused","torch","transformers","peft")
        identities.add(native.dump([s["runner_sha256"],s["loader_sha256"],{k: identity[k] for k in frozen}]))
        if s["runner_sha256"] != native.sha(__file__) or s["loader_sha256"] != native.sha(native.__file__):
            raise ValueError("Running source does not match production source")
        expected = plan(qs)
        part = native.records(path)
        if len(part) != c["rows"] or len(part) != len(expected) or {key(r) for r in part} != set(expected):
            raise ValueError("Missing or duplicated view IDs")
        for r in part:
            validate(r, expected, identity["model"])
        rows.extend(part)
        setups.append(s)
    if len(identities) != 1:
        raise ValueError("Incompatible deployments")
    path = args.out/"predictions.jsonl"
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", encoding="utf8", newline="\n") as f:
        for r in sorted(rows, key=key):
            f.write(native.dump(r)+"\n")
    tmp.replace(path)
    native.write_json(args.out/"setup.json", dict(model=setups[0]["identity"]["model"], questions_sha256=args.sha256,
                      runner_sha256=native.sha(__file__), shards=setups))
    native.write_json(args.out/"complete.json", dict(questions=sum(map(len,groups)), rows=len(rows),
                      questions_sha256=args.sha256, predictions_sha256=native.sha(path)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["run","merge"])
    parser.add_argument("--questions", type=Path, required=True)
    parser.add_argument("--sha256", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--shards", type=int, required=True)
    parser.add_argument("--shard", type=int)
    parser.add_argument("--gpus")
    parser.add_argument("--size", choices=["9B","27B"])
    parser.add_argument("--hf",type=Path)
    parser.add_argument("--d46-27b-dir",type=Path)
    args = parser.parse_args()
    if args.shards < 1:
        parser.error("Need one or more shards")
    groups = native.shards(panel(args), args.shards)
    if args.mode == "merge":
        merge(args, groups)
        return
    if args.shard is None or not 0 <= args.shard < args.shards or not args.gpus or not args.hf or not args.size:
        parser.error("run requires --shard, --size, --hf and --gpus")
    if args.size=="27B" and (len(set(args.gpus.split(",")))!=3 or not args.d46_27b_dir):
        parser.error("27B requires three distinct GPUs and an offline release directory")
    args.hf = args.hf.resolve()
    os.environ.update(CUDA_VISIBLE_DEVICES=args.gpus, HF_HOME=str(args.hf), HF_HUB_CACHE=str(args.hf/"hub"),
                      HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", OMP_NUM_THREADS="2")
    with ExitStack() as stack:
        tok, model, info, sync = native.release(args, stack)
        run_shard(args, args.out/native.part_name(args.shard,args.shards), groups[args.shard],tok,model,info,sync)


if __name__ == "__main__":
    main()
