"""Run frozen D4/D6 public inputs through native Kev and the existing 4B D3 head."""
import argparse
from collections import defaultdict
from contextlib import ExitStack
import hashlib
import json
import math
import os
from pathlib import Path
import random
import socket
import sys
import time


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def dump(obj):
    return json.dumps(obj, ensure_ascii=False, allow_nan=False, sort_keys=True)


def key(q):
    return q["qid"], q["cut"], q["condition"]


def collect(args, tok, model, identity, head=None, sync=None):
    import torch
    from system_one_recovery_native import native_question, serialize

    if sha(args.public) != args.sha256:
        raise ValueError("Public file hash differs from the frozen panel")
    rows = [json.loads(line) for line in args.public.read_bytes().splitlines()]
    if not rows or len({key(q) for q in rows}) != len(rows):
        raise ValueError("Empty panel or duplicate public input")
    if any(set(q) & {"answer", "gold", "state_values", "final_value", "gold_id"} for q in rows):
        raise ValueError("Private fields found in public panel")
    schedule = [(q, "native") for q in rows]
    if head is not None:
        from system_one_d123_features import prepare, Extractor
        from system_one_d123_benchmark import padded
        extractor = Extractor(model)
        schedule += [(q, "d3_k2") for q in rows]
    random.Random(20261203).shuffle(schedule)
    sync = sync or torch.cuda.synchronize

    def forward(q, method):
        sync()
        start = time.perf_counter()
        menu = {c["id"]: c["text"] for c in q["candidates"]}
        if method == "native":
            enc = serialize(tok, model, q, native_question(q, menu))
            logits = model.forward_batch([enc])[0][0]
            base = None
        else:
            item = prepare(q, tok, model)
            enc = item.enc
            raw, features, _ = extractor.run([item], "last")
            logits = head(*padded(features))[0, :len(menu)]
            base = raw[0]
        values = logits.float().tolist()
        choice = list(menu)[values.index(max(values))]
        sync()
        seconds = time.perf_counter() - start
        if len(values) != len(q["candidates"]) or not all(map(math.isfinite, values)):
            raise ValueError("Invalid candidate scores")
        return dict(model="Kev-" + args.size, method=method, seed=101 if method == "d3_k2" else 0,
                    qid=q["qid"], task=q["task"], depth=q["depth"], remaining_depth=q["remaining_depth"],
                    cut=q["cut"], condition=q["condition"], order=list(menu), logits=values,
                    prediction=choice, tokens=len(enc["ids"]), seconds=seconds,
                    input_ids_sha256=hashlib.sha256(json.dumps(enc["ids"]).encode()).hexdigest(),
                    candidate_positions=enc["opt_idx"][0], decision_position=enc["decide_idx"][0],
                    **({"native_logits": base.float().tolist()} if base is not None else {}))

    args.out.mkdir(parents=True, exist_ok=True)
    meta = dict(identity=identity, public_sha256=args.sha256, runner_sha256=sha(__file__),
                raw_rows=len(rows), measured_requests=len(schedule), physical_batch=1, schedule_seed=20261203,
                timing="Warm fresh serialization plus full forward and CPU decision, synchronized. No file I/O or model load.",
                sources={name:sha(sys.modules[name].__file__) for name in
                         ("system_one_recovery_native", "system_one_d123_features", "system_one_d123_model",
                          "system_one_d123_benchmark", "kev.model", "kev.checkpoint") if name in sys.modules})
    config = args.out / "setup.json"
    if config.exists() and json.loads(config.read_bytes()) != json.loads(dump(meta)):
        raise ValueError("Run identity has changed")
    if not config.exists():
        config.write_text(dump(meta) + "\n", encoding="utf-8")
    pending = args.out / "predictions.partial.jsonl"
    final = args.out / "predictions.jsonl"
    if final.exists():
        raise FileExistsError(final)
    existing = [json.loads(line) for line in pending.read_bytes().splitlines()] if pending.exists() else []
    completed = [(key(r), r["method"]) for r in existing]
    if completed != [(key(q), m) for q, m in schedule[:len(existing)]]:
        raise ValueError("Saved predictions differ from the frozen schedule")
    with torch.inference_mode():
        # Prime both short and hinted paths. Warmup outputs are discarded.
        for method in sorted({m for _, m in schedule}):
            for cond in ("none", "oracle", "irrelevant"):
                forward(next(q for q in rows if q["condition"] == cond), method)
        with pending.open("a", encoding="utf-8") as stream:
            for index, (q, method) in enumerate(schedule[len(existing):], len(existing) + 1):
                record = forward(q, method)
                stream.write(dump(record) + "\n")
                stream.flush()
                existing.append(record)
                if index % 100 == 0:
                    print(index, "/", len(schedule), flush=True)
    positions = defaultdict(set)
    for r in existing:
        if r["condition"] != "none":
            positions[r["qid"], r["cut"]].add((r["tokens"], tuple(r["candidate_positions"]), r["decision_position"]))
    if any(len(s) != 1 for s in positions.values()):
        raise ValueError("Token lengths or decision positions differ across paired hints")
    pending.rename(final)
    (args.out / "complete.json").write_text(dump(dict(rows=len(existing), sha256=sha(final),
            public_sha256=args.sha256, matched_hinted_positions=len(positions))) + "\n", encoding="utf-8")
    print("Completed", len(existing), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--public", required=True, type=Path)
    p.add_argument("--sha256", required=True)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--size", required=True, choices=["4B", "9B"])
    p.add_argument("--gpu", required=True, type=int)
    p.add_argument("--hf", required=True, type=Path)
    p.add_argument("--head", type=Path)
    args = p.parse_args()
    if bool(args.head) != (args.size == "4B"):
        p.error("Supply the frozen D3 checkpoint for the 4B run")
    os.environ.update(CUDA_VISIBLE_DEVICES=str(args.gpu), HF_HOME=str(args.hf),
                      HF_HUB_CACHE=str(args.hf / "hub"), HF_HUB_OFFLINE="1",
                      TRANSFORMERS_OFFLINE="1", OMP_NUM_THREADS="2")
    import fcntl
    from importlib.metadata import version
    import torch
    from kev.checkpoint import Checkpoint, LoadOptions
    from system_one_recovery_native import gpu_free

    revisions = {"4B": "6cfce5c2fa4b4bd64026336ab649c5ca78857d52", "9B": "b5d8c18e44c60888d138b65cb6507ff0a5a448a0"}
    revision = revisions[args.size]
    ckdir = args.hf / "hub" / ("models--jaredpalmer--kev-" + args.size.lower()) / "snapshots" / revision
    ck = Checkpoint(str(ckdir))
    args.out.mkdir(exist_ok=True, parents=True)
    with ExitStack() as stack:
        lock = stack.enter_context((Path.cwd() / ".cache" / f"p2_gpu{args.gpu}.lock").open("a"))
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        physical = gpu_free(args.gpu)
        torch.manual_seed(42)
        torch.set_num_threads(2)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        options = LoadOptions(dtype=torch.bfloat16, merge=False, attn="sdpa", temperature=1.,
                              backend="torch", cuda_graphs=False, fused=False)
        tok, model = ck.load("cuda", options)
        model.eval().requires_grad_(False)
        head = None
        if args.head:
            from system_one_d123_model import load_deployment
            if sha(args.head) != "b99d722764ee6d9afc4d2ea65e0e7fdc698e2df883884076c5758b5975fdb054":
                raise ValueError("Unexpected M4 seed 101 checkpoint")
            head = load_deployment(args.head, "cuda")
            assert head.model.spec.iterations == 2 and head.model.spec.shared
        identity = dict(host=socket.gethostname(), gpu=torch.cuda.get_device_name(0), gpu_uuid=physical.split(",")[0],
                        revision=revision, base=ck.meta.base, base_revision=ck.meta.base_revision,
                        files={s:sha(ckdir / s) for s in ("head.pt", "adapter_model.safetensors")},
                        versions={k:version(k) for k in ("torch", "transformers", "peft")},
                        cuda=torch.version.cuda, merge=False, temperature=1., precision=str(next(model.lm.parameters()).dtype),
                        head_dtype=str(next(model.head.parameters()).dtype), attn="sdpa",
                        d3_sha256=sha(args.head) if args.head else None)
        collect(args, tok, model, identity, head)


if __name__ == "__main__":
    main()
