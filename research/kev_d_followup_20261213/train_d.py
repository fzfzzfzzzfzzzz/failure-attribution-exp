"""Train the controlled variants. Each portion has an immutable config and an end seal."""
from pathlib import Path
import argparse
import hashlib
import time
import numpy as np
import torch

from refinement import make, CORE, ALL, HERE, PREV
from data import load_bank, read, save, sha, view, DATA, ROOT
from train_latent import LR, EPOCHS, BS, SEEDS, targets
from model import nll, create, Config


def batches(bank, train_idx, rng):
    order = np.argsort(bank.k[train_idx] + rng.uniform(0, 4, len(train_idx)))
    ids = train_idx[order]
    parts = [ids[i:i+BS] for i in range(0,len(ids),BS)]
    rng.shuffle(parts)
    for part in parts:
        yield part, bank.batch(part)


def smoke(bank, train_idx, names):
    ids = train_idx[:12]
    b = bank.batch(ids)
    gold = targets(bank, ids, b)
    rand = torch.Generator().manual_seed(99)
    ix = torch.rand(b["valid"].size(), generator=rand).masked_fill(~b["valid"], 2.).argsort(1)
    alt = view(b, ix, b["valid"])
    one = view(b, ix[:,:1], b["valid"][:,:1])
    report = {}
    for name in names:
        torch.manual_seed(41)
        net = make(name)
        z, states, _ = net(b, trace=True)
        if name in ("D","one"):
            old = create(Config("D", rounds=len(z)-1))
            old.load_state_dict(net.state_dict())
            for a,c in zip(z, old(b)[0], strict=True):
                torch.testing.assert_close(a, c, rtol=0, atol=0)
        loss = nll(z[-1],gold)
        loss.backward()
        grads = [p.grad for p in net.parameters() if p.requires_grad]
        assert all(g is not None and g.isfinite().all() for g in grads), name
        norm = float(torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True))
        assert norm > 0
        torch.optim.AdamW(net.parameters(),lr=LR).step()
        with torch.no_grad():
            zz = net(b)[0][-1]
            delta = float((zz-z[-1])[b["valid"]].abs().max())
            err = float((zz.gather(1,ix)-net(alt)[0][-1])[b["valid"]].abs().max())
            assert err<1.e-4 and delta>0 and net(one)[0][-1].isfinite().all()
            move = float((states[1]-states[0]).norm()) if len(states)>1 else None
            assert move is None or move>0
        report[name] = dict(loss=float(loss.detach()),after=float(nll(zz,gold)),grad=norm,
                            delta=delta, max_order_error=err, movement=move)
    return report


def fit(folder, name, seed, bank, indices):
    prefix = folder/"weights"/f"{name}_{seed}.pt"
    meta = prefix.with_suffix(".json")
    cfg_sha = sha(folder/"config.json")
    if meta.exists():
        stats = read(meta)
        assert stats["sha"]==sha(prefix) and stats["config"]==cfg_sha
        return stats
    start = time.perf_counter()
    torch.manual_seed(seed)
    net = make(name)
    rng = np.random.default_rng(seed)
    opt = torch.optim.AdamW(net.parameters(),lr=LR,weight_decay=.01)
    logs = []
    order = hashlib.sha256()
    for epoch in range(EPOCHS):
        total, hits, maximum, n, steps = 0.,0,0.,0,0
        for ids,b in batches(bank, indices,rng):
            order.update(ids.astype("<i4").tobytes())
            gold = targets(bank,ids,b)
            opt.zero_grad(set_to_none=True)
            z = net(b)[0][-1]
            loss = nll(z,gold)
            loss.backward()
            norm = float(torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True))
            opt.step()
            total += float(loss.detach())*len(ids)
            hits += int(gold.gather(1,z.detach().argmax(1,keepdim=True)).sum())
            maximum = max(norm,maximum)
            n += len(ids)
            steps += 1
        assert n == len(indices) and np.isfinite(total) and maximum > 0
        logs.append(dict(epoch=epoch+1, train_nll=total/n, max_grad_norm=maximum, hits=hits, n=n, steps=steps))
    prefix.parent.mkdir(exist_ok=True)
    with prefix.open("xb") as f:
        torch.save(net.state_dict(),f)
    stats = dict(name=name,seed=seed,config=cfg_sha,sha=sha(prefix),epochs=logs,order=order.hexdigest(),
                 trainable=sum(p.numel() for p in net.parameters() if p.requires_grad),
                 elapsed=time.perf_counter()-start)
    save(meta,stats)
    print(folder.name, name,seed,round(total/n,4),round(stats["elapsed"],2),flush=True)
    return stats


def run(root,parts):
    torch.set_num_threads(2)
    bank = load_bank("train","cpu")
    assignment = root/"folds/assignment.json"
    assert sha(assignment)==read(root/"folds/audit.json")["assignment_sha256"]
    ids = read(assignment)
    assert set(ids)=={r["qid"] for r in bank.rows}
    paths = [HERE/"PROTOCOL.md",HERE/"refinement.py",HERE/"train_d.py",HERE/"folds.py",
             PREV/"data.py",PREV/"model.py",PREV/"train_latent.py",DATA/"protocol.json",DATA/"train.zip"]
    code = {p.relative_to(ROOT).as_posix():sha(p) for p in paths}
    for part in parts:
        folder = root/part
        fold = -1 if part=="main" else int(part[-1])
        indices = np.asarray([i for i,r in enumerate(bank.rows) if ids[r["qid"]]["fold"]!=fold])
        names = ALL if part=="main" else CORE
        save(folder/"config.json",dict(arms=names,held_fold=fold,n=len(indices),seeds=SEEDS,
             optimizer="AdamW",lr=LR,weight_decay=.01,gradient_clip=1,epochs=EPOCHS,batch=BS,threads=2,
             torch=str(torch.__version__),device="cpu",folds=sha(assignment),hashes=code))
        save(folder/"smoke.json",smoke(bank,indices,names))
        print(part,"smoke passed",len(names),len(indices),flush=True)
        orders,hashes = {},{}
        for name in names:
            hashes[name] = {}
            for seed in SEEDS:
                stats = fit(folder,name,seed,bank,indices)
                assert orders.setdefault(seed,stats["order"])==stats["order"]
                hashes[name][str(seed)] = stats["sha"]
        save(folder/"seal.json",dict(config=sha(folder/"config.json"),order=orders,weights=hashes))
        print(part,"sealed",flush=True)


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("parts",nargs="+",choices=["main"]+[f"fold{i}" for i in range(5)])
    args = p.parse_args()
    run(args.out,args.parts)
