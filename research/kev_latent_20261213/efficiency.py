"""Single-trace wall time and dense MAC estimates after frozen KEV encoding.

Run from the experiment checkout after sealing lock.json:
    python -B research/kev_latent_20261213/efficiency.py --out RUN --device cpu
"""
import argparse
from collections import Counter
from contextlib import ExitStack
from hashlib import sha256
import json
from pathlib import Path
import time
from unittest.mock import patch

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from model import Config, create


SEED = 41
REPEATS = 5
QUARTILES = 4


def panel_indices(rows):
    """Four quantiles of step count within each token quartile, ignoring labels."""
    ordered = sorted(range(len(rows)), key=lambda j: (rows[j]["tokens"], rows[j]["qid"]))
    chosen = []
    for group in np.array_split(ordered, QUARTILES):
        by_steps = sorted(group.tolist(), key=lambda j: (len(rows[j]["order"]), rows[j]["tokens"],
                                                         rows[j]["qid"]))
        chosen.extend(by_steps[i] for i in np.linspace(0, len(group)-1, 4).round().astype(int))
    if len(set(chosen)) != 16:
        raise ValueError("Need 16 distinct development traces")
    return chosen


def profile(model, batch, adaptive):
    """Count projections and dot products in one *untimed* inference call.

    SDPA receives the actual tensors after packing. Its dense score and weighted
    value products cost B * H * Q * K * (Dq + Dv) MACs, even on masked positions.
    The two extra A products and the D weighted reduction are not inside SDPA.
    """
    macs = Counter()
    sdpa = F.scaled_dot_product_attention
    cfg = model.cfg

    def attention(q, k, v, *args, **kwargs):
        macs["attention"] += q.numel() // q.size(-1) * k.size(-2) * (q.size(-1) + v.size(-1))
        return sdpa(q, k, v, *args, **kwargs)

    def linear(module, inputs, output):
        macs["linear"] += output.numel() * module.in_features

    def readout(module, inputs, output):
        # The native query and original logits were computed before the cache boundary.
        macs["pointer"] += output.numel()

    with ExitStack() as stack:
        stack.enter_context(patch.object(F, "scaled_dot_product_attention", attention))
        for module in model.modules():
            if isinstance(module, nn.Linear):
                stack.enter_context(module.register_forward_hook(linear))
        endpoint = model.head.read_candidate if cfg.route == "legacy" else model.key_delta
        stack.enter_context(endpoint.register_forward_hook(readout))
        scores, _, active = model(batch, adaptive=adaptive)
    counts = [int(n.item()) for n in active]
    rounds = sum(n > 0 for n in counts) if adaptive else cfg.rounds
    if len(scores) != cfg.rounds + 1 or (adaptive and len(counts) != cfg.rounds):
        raise ValueError("Reader depth does not match its configuration")
    if rounds and cfg.route != "flat" and not macs["attention"]:
        raise ValueError("No attention operations recorded")
    positions = batch["valid"].numel()
    if cfg.route == "A":
        macs["slot_mix"] += 2 * positions * cfg.slots * cfg.width * rounds
    if cfg.route == "D":
        # Feedback summary uses all candidates, including stopped ones.
        macs["feedback"] += positions * cfg.width * rounds
    return dict(flops=2 * sum(macs.values()), macs=dict(macs), rounds=rounds,
                active=counts if adaptive else None)


def run_once(readers, batch):
    model, adaptive = readers[0]
    result = model(batch, adaptive=adaptive)[0][-1]
    if len(readers) == 2:
        second, adaptive = readers[1]
        scores = second(batch, adaptive=adaptive)[0][-1]
        result = .5 * (result.softmax(-1) + scores.softmax(-1))
    return result.argmax(-1).item()


def measure(out, configs, batches, device):
    gpu = device == "cuda"
    if gpu:
        torch.cuda.synchronize()
        cached = torch.cuda.memory_allocated()
    readers = []
    hashes = {}
    for info in configs:
        model = create(Config(**info["cfg"]))
        path = out / "weights" / f"{info['source']}_{SEED}.pt"
        hashes[path.name] = sha256(path.read_bytes()).hexdigest()
        model.load_state_dict(torch.load(path, weights_only=True, map_location="cpu"))
        readers.append((model.to(device).eval(), info["adaptive"]))
    all_params = [p for model, _ in readers for p in model.parameters()]
    # A full untimed panel warms each sequence shape. No profiling hooks when timing.
    choices = [run_once(readers, batch) for batch in batches]
    if gpu:
        torch.cuda.synchronize()
        resident = torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()

    rng = np.random.default_rng(SEED)
    samples = np.empty((len(batches), REPEATS))
    for repeat in range(REPEATS):
        for j in rng.permutation(len(batches)):
            batch = batches[j]
            if gpu:
                torch.cuda.synchronize()
            start = time.perf_counter_ns()
            choice = run_once(readers, batch)
            if gpu:
                torch.cuda.synchronize()
            samples[j, repeat] = (time.perf_counter_ns() - start) / 1e6
            if choice != choices[j]:
                raise ValueError(f"Non-reproducible prediction on panel row {j}")
    peak_mib = workspace_mib = None
    if gpu:
        peak = torch.cuda.max_memory_allocated()
        peak_mib, workspace_mib = (peak - cached) / 2**20, (peak - resident) / 2**20
    cases = []
    for batch, times in zip(batches, samples):
        costs = [profile(m, batch, a) for m, a in readers]
        cases.append(dict(ms=times.tolist(), flops=sum(x["flops"] for x in costs), components=costs))
    return dict(params=sum(p.numel() for p in all_params),
                trainable=sum(p.numel() for p in all_params if p.requires_grad),
                mean_flops=float(np.mean([x["flops"] for x in cases])),
                mean_ms=float(samples.mean()), p50_ms=float(np.quantile(samples, .50)),
                p95_ms=float(np.quantile(samples, .95)), peak_mib=peak_mib,
                workspace_mib=workspace_mib, weights=hashes, cases=cases)


@torch.inference_mode()
def execute(out, device):
    from data import load_bank, read
    target = out / f"efficiency_{device}.json"
    if target.exists():
        raise FileExistsError(target)
    torch.set_num_threads(1)
    if device == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False
    lock = read(out / "lock.json")
    dev = load_bank("dev", device, final=False)
    indices = panel_indices(dev.rows)
    panel = [dict(qid=dev.rows[i]["qid"], tokens=dev.rows[i]["tokens"],
                  steps=len(dev.rows[i]["order"])) for i in indices]
    batches = [dev.batch([i]) for i in indices]
    specs = {name: [cfg] for name, cfg in lock["models"].items()}
    if len(set(lock["pair"])) != 2 or "pair" in specs:
        raise ValueError("Expected a separate two-reader fusion")
    specs["pair"] = [lock["models"][name] for name in lock["pair"]]
    report = dict(
        device=device, accelerator=torch.cuda.get_device_name() if device == "cuda" else "cpu",
        torch=str(torch.__version__), threads=torch.get_num_threads(), seed=SEED,
        lock_sha256=sha256((out / "lock.json").read_bytes()).hexdigest(),
        panel=panel, repeats=REPEATS, pair=lock["pair"], methods={},
        scope="FP32 batch 1 after caching, through CPU top-1 index. No transfer, KEV or cache build. "
              "One warm panel, then randomized panel order. Percentiles pool all individual requests.",
        flops="2 per MAC. Linear, dense SDPA QK and AV, A slot mixing, D weighted summary and pointer "
              "dot products. Actual packed dimensions, no skipped rounds counted. Excludes elementwise "
              "operations, bias, normalization, softmax, control flow, memory traffic and fusion average.",
        memory="PyTorch peak allocated MiB above cached inputs. workspace_mib also excludes reader "
               "weights and buffers. CPU memory unmeasured.")
    for name, configs in specs.items():
        result = measure(out, configs, batches, device)
        report["methods"][name] = result
        print(name, result["mean_flops"], round(result["p50_ms"], 4), round(result["p95_ms"], 4),
              result["peak_mib"], flush=True)
    with target.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, allow_nan=False, indent=2)
        stream.write("\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), required=True)
    args = parser.parse_args()
    execute(args.out, args.device)
