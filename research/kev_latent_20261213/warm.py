"""Repeat timing without simultaneous scoring, after CUDA initializes its shared workspace."""
import argparse
from pathlib import Path
import torch
from data import load_bank, read, save, sha
from prefix import prefix_bank
from efficiency import measure, panel_indices, REPEATS, SEED


@torch.inference_mode()
def run(out):
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    lock = read(out/"lock.json")
    original = read(out/"efficiency_cuda.json")
    assert original["lock_sha256"] == sha(out/"lock.json")
    dev = load_bank("dev","cuda")
    indices = panel_indices(dev.rows)
    batches = [dev.batch([i]) for i in indices]
    assert [dev.rows[i]["qid"] for i in indices] == [r["qid"] for r in original["panel"]]
    # First use of a CUDA stream initializes library workspaces. Do that before the baseline.
    _ = measure(out,[lock["models"]["flat"]],batches,"cuda")
    methods = {}
    for m, c in lock["models"].items():
        methods[m] = measure(out,[c],batches,"cuda")
    methods["pair"] = measure(out,[lock["models"][m] for m in lock["pair"]],batches,"cuda")
    for m, stats in methods.items():
        assert stats["mean_flops"] == original["methods"][m]["mean_flops"]
    independent = prefix_bank(dev)
    batches = [independent.batch([i]) for i in indices]
    for m,c in read(out/"prefix/lock.json")["models"].items():
        methods[m] = measure(out/"prefix", [c], batches, "cuda")
    save(out/"warm_cuda.json", dict(original, methods=methods, seed=SEED, repeats=REPEATS,
         protocol="Same panel, additional whole flat run before recording allocated memory. No simultaneous evaluation.",
         first_pass_sha256=sha(out/"efficiency_cuda.json")))
    print(len(methods), "warm readers", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out",type=Path,required=True)
    run(parser.parse_args().out)
