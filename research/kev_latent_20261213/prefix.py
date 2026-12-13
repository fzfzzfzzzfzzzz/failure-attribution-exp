"""Separately supervised no-menu query controls. No access to the experiment ranking."""
import argparse
from dataclasses import asdict
from pathlib import Path

import torch
from data import load_bank, sha, read, save, Pointer, HERE
from train_latent import ARMS, SEEDS, smoke, fit

PREFIX = ("B_local", "D", "D_cons")


def prefix_bank(bank):
    """A prefix-only decision query and per-option branch are menu-independent."""
    import copy
    altered = copy.copy(bank)
    altered.base = torch.full_like(bank.base, -torch.inf)
    for j, row in enumerate(bank.rows):
        altered.base[j, :bank.k[j]] = torch.tensor(row["logits"]["context"], device=bank.device)
    # A separate copy prevents changing a shared Bank instance.
    altered.x = bank.x.clone()
    altered.x[:, -2] = bank.x[:, -1]
    with torch.no_grad():
        ptr = Pointer().to(bank.device)
        altered.q = ptr.q(altered.x[:, -2])
    return altered


def run(out):
    config = read(out / "config.json")
    torch.set_num_threads(config["threads"])
    device = config["device"]
    arms = {"ctx_" + m: ARMS[m] for m in PREFIX}
    for name in PREFIX:
        assert config["arms"][name] == asdict(ARMS[name])
    sub = out / "prefix"
    save(sub/"config.json", dict(main=sha(out/"config.json"), code=sha(Path(__file__)),
                                 protocol=sha(HERE/"SUPPLEMENT.md"),
                                 query="context", arms={m:asdict(v) for m,v in arms.items()}))
    dev = prefix_bank(load_bank("dev", device))
    save(sub/"smoke.json", smoke(dev, arms))
    train = prefix_bank(load_bank("train", device))
    weights = {}
    for m, cfg in arms.items():
        runs = [fit(sub, m, cfg, s, train, dev) for s in SEEDS]
        weights[m] = {str(r["seed"]):r["sha256"] for r in runs}
    save(sub/"lock.json", dict(weights=weights, config=sha(sub/"config.json"), seeds=SEEDS,
                               models={m:dict(source=m, cfg=asdict(v), adaptive=False) for m,v in arms.items()}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    run(parser.parse_args().out)
