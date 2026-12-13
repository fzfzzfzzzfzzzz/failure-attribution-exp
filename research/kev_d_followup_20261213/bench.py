"""Warm single-trace GPU latency, trainable parameters and per-panel matrix operations."""
import argparse
import time
from pathlib import Path

import numpy as np
import torch

from refinement import make,ALL
from efficiency import panel_indices,profile
from data import load_bank,sha,read,save


@torch.inference_mode()
def run(out):
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False
    bank = load_bank("dev","cuda")
    panel = panel_indices(bank.rows)
    batches = [bank.batch([i]) for i in panel]
    seals = read(out/"main/seal.json")
    # Trigger CUDA stream and BLAS workspace creation before measuring any variant.
    prep = make("D").to("cuda").eval()
    for b in batches:
        prep(b)
    del prep
    torch.cuda.synchronize()
    metrics = {}
    for name in ALL:
        net = make(name)
        path = out/"main/weights"/f"{name}_41.pt"
        assert sha(path)==seals["weights"][name]["41"]
        net.load_state_dict(torch.load(path,map_location="cpu",weights_only=True))
        cached = torch.cuda.memory_allocated()
        net = net.to("cuda").eval()
        def once(b):
            return net(b)[0][-1].argmax().item()
        reference = [once(b) for b in batches]
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        elapsed = []
        random = np.random.default_rng(41)
        for _ in range(5):
            for i in random.permutation(len(batches)):
                torch.cuda.synchronize()
                t = time.perf_counter_ns()
                top = once(batches[i])
                torch.cuda.synchronize()
                elapsed.append(dict(index=int(i),ms=(time.perf_counter_ns()-t)/1e6))
                assert top == reference[i]
        peak = (torch.cuda.max_memory_allocated()-cached)/2**20
        ops = []
        for b in batches:
            # Reuse projection and attention hooks. Replace the generic D aggregation estimate.
            mac = profile(net,b,False)["macs"]
            k = b["valid"].numel()
            aggregate = 0 if name in ("scalar","none") else k*k if name in ("rival","rival_fixed") else k
            mac["feedback"] = aggregate*net.cfg.width*net.cfg.rounds
            ops.append(2*sum(mac.values()))
        tms = [x["ms"] for x in elapsed]
        metrics[name] = dict(mean_flops=float(np.mean(ops)),p50=float(np.median(tms)),
             p95=float(np.quantile(tms,.95)),peak_mib=peak,measured=elapsed,flops=ops,
             trainable=sum(p.numel() for p in net.parameters() if p.requires_grad))
        del net
    result = dict(device=torch.cuda.get_device_name(),torch=str(torch.__version__),
                  panel=[bank.rows[i]["qid"] for i in panel],seed=41,
                  precision="fp32",batch=1,repeats=5,results=metrics,
                  scope="Cached features through synchronized CPU top-1. Two FLOPs per MAC. Linear maps, attention, feedback pooling and pointer product only. Memory above preloaded cache, including model.")
    save(out/"bench.json",result)
    print(result["device"],len(metrics),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--out",type=Path,required=True)
    run(p.parse_args().out)
