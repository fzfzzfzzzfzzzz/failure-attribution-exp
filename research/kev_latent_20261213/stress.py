"""Post hoc exhaustive one-negative deletion and full-test compute audit."""
import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path
import time
import numpy as np
import torch

from data import load_bank, labels, view, sha, save, read
from prefix import prefix_bank
from score import read_locks, model_for
from efficiency import profile


@torch.inference_mode()
def stress(out, lock, extra):
    ys = labels("test")
    full = load_bank("test", "cpu")
    prefix = prefix_bank(full)
    tasks = [(i,j) for i,r in enumerate(full.rows) for j,key in enumerate(r["order"])
             if key not in ys[r["qid"]]["gold"]]
    summary, detail = {}, []
    for name in ("A4","B_local","C","D","D_cons","E_plain_adaptive","ctx_B_local","ctx_D","ctx_D_cons"):
        ctx = name.startswith("ctx_")
        bank, directory, meta = (prefix, out/"prefix",extra) if ctx else (full,out,lock)
        mode = meta["models"][name]
        per = defaultdict(list)
        for seed in lock["seeds"]:
            model = model_for(directory, mode, seed)
            def run(b):
                return model(b,adaptive=mode["adaptive"])[0][-1]
            old = torch.cat([run(bank.batch([i]))[0,:bank.k[i]].argmax().reshape(1)
                             for i in range(bank.n)])
            for start in range(0,len(tasks),64):
                part = tasks[start:start+64]
                b = bank.batch([i for i,_ in part])
                keep = b["mask"].clone()
                keep[torch.arange(len(part)),[j for _,j in part]] = False
                ix = b["ix"].masked_fill(~keep,b["ix"].size(1)).argsort(1)
                reduced = view(b,ix,keep.gather(1,ix))
                new = ix.gather(1,run(reduced).argmax(1,keepdim=True)).flatten()
                for a,(i,j) in enumerate(part):
                    r = bank.rows[i]
                    qid, ids = r["qid"], r["order"]
                    before, after = ids[int(old[i])], ids[int(new[a])]
                    pos = ys[qid]["gold"]
                    assert after != ids[j] and ids[j] not in pos
                    per[qid,seed].append((before in pos, after in pos))
                    detail.append(dict(model=name, seed=seed, qid=qid, removed=ids[j], before=before,
                                       after=after, correct_before=int(before in pos),correct_after=int(after in pos)))
        correct = [v for v in per.values() if v[0][0]]
        summary[name] = dict(eligible=len(per), originally_correct=len(correct),
                ever_harmed=sum(any(not y for x,y in v) for v in correct),
                always_correct=sum(all(y for x,y in v) for v in per.values()),
                mean_accuracy=np.mean([np.mean([y for x,y in v]) for v in per.values()]).item(),
                deletions_per_seed=len(tasks))
    with (out/"exhaustive.csv").open("x", encoding="utf8", newline="") as f:
        writer = csv.DictWriter(f,fieldnames=list(detail[0]))
        writer.writeheader()
        writer.writerows(detail)
    save(out/"exhaustive.json", summary)


@torch.inference_mode()
def compute(out, lock, device):
    gpu = device=="cuda"
    bank = load_bank("test", device)
    modes = ("B_r1", "E_plain", "E_plain_adaptive")
    rows = []
    for seed in lock["seeds"]:
        nets = {m:model_for(out, lock["models"][m],seed).to(device) for m in modes}
        def run(name, b):
            return nets[name](b,adaptive=lock["models"][name]["adaptive"])[0][-1].argmax().item()
        for i in np.unique(bank.k,return_index=True)[1]:
            for m in modes:
                run(m, bank.batch([int(i)]))
        rng = np.random.default_rng(seed)
        for i in rng.permutation(bank.n):
            b = bank.batch([int(i)])
            for name in rng.permutation(modes):
                stats = profile(nets[name],b,lock["models"][name]["adaptive"])
                durations = []
                for j in range(3):
                    if gpu:
                        torch.cuda.synchronize()
                    start = time.perf_counter_ns()
                    choice = run(name, b)
                    if gpu:
                        torch.cuda.synchronize()
                    durations.append((time.perf_counter_ns()-start)/1e6)
                rows.append(dict(model=str(name),seed=seed,qid=bank.rows[i]["qid"],ms=durations,
                                 choice=bank.rows[i]["order"][choice], **stats))
    report = {}
    for m in modes:
        seq = [r for r in rows if r["model"]==m]
        ms = [d for r in seq for d in r["ms"]]
        report[m] = dict(mean_flops=float(np.mean([r["flops"] for r in seq])),
                         continued=sum(r["rounds"]>1 for r in seq),
                         mean_ms=float(np.mean(ms)),p50_ms=float(np.median(ms)),p95_ms=float(np.quantile(ms,.95)))
    print(report,flush=True)
    save(out/f"compute_{device}.json",dict(summary=report,cases=rows,lock_sha256=sha(out/"lock.json"),
                                          script=sha(Path(__file__))))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--device",default="cuda")
    args = p.parse_args()
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    primary, extra = read_locks(args.out)
    if not (args.out/"exhaustive.json").exists():
        stress(args.out, primary, extra)
    compute(args.out, primary, args.device)
