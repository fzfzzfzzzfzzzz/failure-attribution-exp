"""Post-lock interventions and equal-MAC allocation control. No model updates."""
import argparse
from collections import Counter, defaultdict
from contextlib import ExitStack
import csv
from pathlib import Path

import numpy as np
import torch

from data import load_bank, labels, read, save, sha, HERE
from score import read_locks, model_for
from metrics import _bootstrap


def donors(rows, ys):
    groups = defaultdict(list)
    for j, r in enumerate(rows):
        groups[ys[r["qid"]]["framework"], len(r["order"])].append(j)
    result = {}
    for members in groups.values():
        for a, i in enumerate(members):
            gid = ys[rows[i]["qid"]]["group"]
            for j in members[a+1:] + members[:a]:
                if ys[rows[j]["qid"]]["group"] != gid:
                    result[i] = j
                    break
    return result


def freeze_first(module):
    cache = []
    def hook(_, args):
        if not cache:
            cache.append(args)
        return cache[0]
    return module.register_forward_pre_hook(hook)


def preset(net, b, counts, priorities):
    """Replay an externally fixed nested schedule on the selected E parent."""
    valid, base = b["valid"], b["base"]
    h = net.project(b["steps"])
    cand = net.project(b["options"]) + h
    g = net.project(b["decision"])[:,None,:]
    z, logits = cand + g, base
    memory = torch.cat((h,cand),1)
    vis = torch.cat((valid,valid),1)[:,None,:]
    block = net.blocks[0]
    for t in range(net.cfg.rounds):
        active = (priorities < counts[:,t,None]) & valid
        assert torch.equal(active.sum(1),counts[:,t])
        if not active.any():
            break
        packed = active if t else None
        if net.cfg.route == "B":
            z = block(z, h, valid[:,None,:], active=packed)
            readout = z
        elif net.cfg.route == "C":
            proposal = block(z + g, h, valid[:,None,:], active=packed)
            z = torch.where(active[...,None], proposal, z)
            g = net.global_block(g, torch.cat((h,z),1), vis)
            readout = z + g
        elif net.cfg.route == "D":
            p = logits.softmax(-1)[...,None]
            x = z + net.prob(p) + net.compare((p*cand).sum(1,keepdim=True))
            z = torch.where(active[...,None], block(x,memory,vis,active=packed), z)
            readout = z
        else:
            raise ValueError(net.cfg.route)
        correction = (net.key_delta(readout)*b["pointer_q"][:,None]).sum(-1)/16.
        logits = torch.where(active, base+correction, logits)
    return logits


def matched(net, bank, seed):
    rng = np.random.default_rng(20261213+seed)
    keys = defaultdict(list)
    for i,k in enumerate(bank.k):
        keys[k].append(i)
    old, new = np.zeros(bank.n, int), np.zeros(bank.n, int)
    budgets = {}
    for k, ii in keys.items():
        b = bank.batch(ii)
        zs, _, c = net(b, adaptive=True)
        counts = torch.stack(c, 1)
        # Verify the separate forward against the actual schedule before randomization.
        live = b["valid"].clone()
        depth = live.long()
        for z in zs[1:-1]:
            p = z.softmax(-1)
            best = p.topk(2,dim=-1).values
            live &= ((best[:,0]-best[:,1])[:,None] <= .18) & ((best[:,:1]-p) <= .18)
            depth += live.long()
        ranks = (-depth).argsort(dim=1).argsort(dim=1)
        ref = preset(net,b,counts,ranks)
        torch.testing.assert_close(ref, zs[-1], rtol=1e-5, atol=1e-5)
        offset = int(rng.integers(1,len(ii))) if len(ii)>1 else 0
        swapped = counts.roll(offset, dims=0)
        assert Counter(map(tuple, counts.tolist())) == Counter(map(tuple, swapped.tolist()))
        random_ranks = torch.tensor(rng.random((len(ii),k)).argsort(axis=1))
        random_logits = preset(net, b, swapped, random_ranks)
        old[ii], new[ii] = zs[-1].argmax(-1).numpy(), random_logits.argmax(-1).numpy()
        budgets[str(int(k))] = dict(traces=len(ii), offset=offset, active=counts.sum(0).tolist(),
                                    nonempty=(counts>0).sum(0).tolist())
    return old,new,budgets


@torch.inference_mode()
def diagnose(out, split, lock):
    bank = load_bank(split, "cpu")
    ys = labels(split)
    alt = donors(bank.rows, ys)
    folder = out/"eval"/split
    summary = {}
    cases = []
    def contrast(key, base, changed, seed, indices, donors=None):
        for j in indices:
            row = bank.rows[j]
            gold = ys[row["qid"]]["gold"]
            before, after = [row["order"][int(x[j])] for x in (base, changed)]
            cases.append(dict(key=key, seed=seed, qid=row["qid"], group=ys[row["qid"]]["group"],
                              donor=bank.rows[donors[j]]["qid"] if donors else "",
                              before=before, after=after, old=int(before in gold), new=int(after in gold)))
    for name in sorted({lock["winner"],"flat","loop","D"}):
        for seed in lock["seeds"]:
            net = model_for(out,lock["models"][name],seed)
            original, first, frozen = [],[],[]
            for _, b in bank.batches(64):
                z = net(b)[0]
                original.extend(z[-1].argmax(1).tolist())
                first.extend(z[1].argmax(1).tolist())
                if name == "D":
                    with ExitStack() as stack:
                        for mod in (net.prob, net.compare):
                            stack.enter_context(freeze_first(mod))
                        frozen.extend(net(b)[0][-1].argmax(1).tolist())
            swapped = {i: original[j] for i,j in alt.items()}
            contrast(name+"_donor",original,swapped,seed,alt,alt)
            if name != "flat":
                # Shared weights + no time index. Resetting all states, including P,
                # to the first inputs is exactly the first trained-weight forward.
                contrast(name+"_reset",original,first,seed,range(bank.n))
            if name == "D":
                contrast("D_fixed_P0",original,frozen,seed,range(bank.n))
    budget = {}
    for seed in lock["seeds"]:
        net = model_for(out,lock["models"]["E_plain"],seed)
        old,new,budget[str(seed)] = matched(net,bank,seed)
        contrast("E_random",old,new,seed,range(bank.n))
    for key in sorted({row["key"] for row in cases}):
        rows = [v for v in cases if v["key"] == key]
        nseed = len(lock["seeds"])
        n = len(rows)//nseed
        if not n:
            continue
        groups = [r["group"] for r in rows[:n]]
        a,b = [np.array([r[k] for r in rows]).reshape(nseed,n) for k in ("old","new")]
        changes = _bootstrap(groups,(a-b).mean(0)[:,None])
        lo,hi = np.quantile(100*changes,[.025,.975])
        summary[key] = dict(n=n,groups=len(set(groups)),base=float(a.mean()),altered=float(b.mean()),
                            flips=sum(r["before"]!=r["after"] for r in rows)/nseed,
                            delta_pp=100*float((a-b).mean()), low_pp=float(lo),high_pp=float(hi))
    save(folder/"diagnostics.json", dict(summary=summary,budget=budget,
         code=sha(Path(__file__)), matched_protocol=sha(HERE/"MATCHED.md"), lock=sha(out/"lock.json")))
    with (folder/"diagnostics.csv").open("x",encoding="utf8",newline="") as f:
        w = csv.DictWriter(f,fieldnames=list(cases[0]))
        w.writeheader()
        w.writerows(cases)
    print(split,summary["E_random"],flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out",type=Path,required=True)
    out = p.parse_args().out
    torch.set_num_threads(2)
    lock, _ = read_locks(out)
    for split in ("dev","test","framework_holdout","ww"):
        diagnose(out, split, lock)
