"""Score a frozen panel with a pinned native model, with per-item restart and sharding."""
import argparse
from contextlib import nullcontext
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import socket
import time

from filelock import FileLock
import torch

INSTRUCTION = "Choose the correct answer from the listed options."


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def dump(obj):
    return json.dumps(obj, ensure_ascii=False, allow_nan=False, sort_keys=True)


def rows(path):
    return [json.loads(line) for line in path.read_bytes().splitlines() if line.strip()]


def predict(model, row, loops):
    kwargs = {"loops": loops} if loops is not None else {}
    return model.predict(row["question"], INSTRUCTION, row["choices"], **kwargs)


def run(a):
    from system_one_math_models import RELEASES, load_adapter
    original = rows(a.input)
    if not original or len(original) != len({r["item_id"] for r in original}):
        raise ValueError("Panel requires unique item IDs")
    selected = [r for i, r in enumerate(original) if i % a.shards == a.shard]
    if not selected:
        raise ValueError("Empty shard")
    native_loop_control = a.model.startswith("ouro-")
    if native_loop_control and a.mode != "option_logits":
        raise ValueError("The Ouro loop-control adapter returns option logits")
    if a.mode != "decision" and not (a.model_dir and a.revision):
        raise ValueError("Backbone controls require weights path and immutable revision")
    revision = a.revision or RELEASES[a.model][1]
    if len(revision) != 40:
        raise ValueError("Pin the complete snapshot revision")
    a.out.mkdir(parents=True, exist_ok=True)
    gpu = torch.cuda.get_device_name(a.device) if a.device.startswith("cuda") else None
    resume = dict(input_sha256=sha(a.input), model=a.model, revision=revision, mode=a.mode,
        prompt=INSTRUCTION, loops=a.loops, seed=20261203, shard=a.shard, shards=a.shards,
        cap=a.max_new_tokens if a.mode in ("direct","cot") else None, chat=a.chat,
        runner_sha256=sha(__file__), adapter_sha256=sha(Path(__file__).with_name(
            "system_one_math_models.py" if a.mode=="decision" or native_loop_control else "system_one_math_backbone.py")),
        device=a.device, host=socket.gethostname(), gpu=gpu, batch_size=1, torch=str(torch.__version__),
        transformers=importlib.metadata.version("transformers"), protocol=a.protocol)
    identity = a.out / "config.json"
    if identity.exists() and json.loads(identity.read_bytes()) != resume:
        raise ValueError("Existing result uses a different protocol. Choose another output directory.")
    identity.write_text(dump(resume) + "\n", encoding="utf-8")
    out = a.out / "predictions.jsonl"
    if out.exists() and out.stat().st_size:
        with out.open("rb+") as f:
            data = f.read()
            if not data.endswith(b"\n"):
                f.truncate(data.rfind(b"\n") + 1)
    prior = rows(out) if out.exists() else []
    if [r["item_id"] for r in prior] != [r["item_id"] for r in selected[:len(prior)]]:
        raise ValueError("Resume prefix differs from frozen shard")
    if len(prior) == len(selected) and (a.out/"complete.json").exists():
        if json.loads((a.out/"complete.json").read_bytes())["sha256"] != sha(out):
            raise ValueError("Completed file checksum changed")
        return
    torch.manual_seed(20261203)
    torch.set_num_threads(a.threads)
    begin = time.perf_counter()
    if a.mode == "decision" or native_loop_control:
        model = load_adapter(a.model, device=a.device, model_dir=a.model_dir,
                             backbone_dir=a.backbone_dir, revision=revision)
    else:
        from system_one_math_backbone import Backbone
        model = Backbone(a.model_dir, a.mode, a.device, revision, a.chat, a.max_new_tokens)
    sync = (lambda: torch.cuda.synchronize(a.device)) if gpu else (lambda: None)
    sync()
    loaded = time.perf_counter() - begin
    warm = rows(a.smoke)
    smoke_data = []
    with torch.inference_mode(), out.open("a", encoding="utf-8", newline="\n") as stream:
        for r in warm:
            s = time.perf_counter()
            answer = predict(model, r, a.loops)
            sync()
            smoke_data.append(dict(item_id=r["item_id"], result=answer, latency_ms=(time.perf_counter()-s)*1000))
        (a.out/"smoke.json").write_text(dump(dict(load_seconds=loaded, results=smoke_data,
               input_sha256=sha(a.smoke), python=platform.python_version(), cuda=torch.version.cuda,
               visible_devices=os.environ.get("CUDA_VISIBLE_DEVICES"))) + "\n", encoding="utf-8")
        if gpu:
            torch.cuda.reset_peak_memory_stats(a.device)
        for i, r in enumerate(selected[len(prior):], len(prior)+1):
            sync()
            start = time.perf_counter()
            ans = predict(model, r, a.loops)
            sync()
            ms = (time.perf_counter()-start)*1000
            prob, pred = ans.pop("probabilities"), ans.pop("choice_index")
            record = dict(r, **dict(model=a.model, revision=revision, mode=a.mode,
                probs=prob, pred=pred, latency_ms=ms, protocol=a.protocol,
                loop=a.loops, peak_memory_mib=torch.cuda.max_memory_allocated(a.device)/2**20 if gpu else None))
            record.update(ans)
            stream.write(dump(record) + "\n")
            stream.flush()
            if i%25==0 or i==len(selected):
                print(f"{a.model} {a.mode} {i}/{len(selected)}", flush=True)
    (a.out/"complete.json").write_text(dump(dict(rows=len(selected), sha256=sha(out)))+"\n", encoding="utf-8")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--smoke", type=Path, required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--mode", choices=["decision", "option_logits", "direct","cot"], default="decision")
    p.add_argument("--model-dir")
    p.add_argument("--backbone-dir")
    p.add_argument("--revision")
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--loops", type=int)
    p.add_argument("--max-new-tokens", type=int, default=256)
    p.add_argument("--chat", action="store_true")
    p.add_argument("--shards", type=int, default=1)
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--protocol", required=True, help="Host/GPU, precision, batch, cache and timing scope label")
    args = p.parse_args()
    if not 0 <= args.shard < args.shards or args.max_new_tokens < 1:
        p.error("Invalid shard or token budget")
    args.out.mkdir(parents=True, exist_ok=True)
    with FileLock(str(args.out / "writer.lock"), timeout=0):
        run(args)
