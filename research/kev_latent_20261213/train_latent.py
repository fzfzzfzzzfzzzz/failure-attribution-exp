"""Train fixed arms, freeze the dev selection, then train adaptive controls."""
from dataclasses import asdict, replace
from pathlib import Path
import argparse
import time

import numpy as np
import torch

from data import load_bank, labels, evaluation_views, augment, read, save, sha, DATA, HERE, SOURCE, ROOT
from model import create, Config, aligned_kl, nll


SEEDS = (41, 42, 43)
BS, EPOCHS, LR = 64, 8, .001
REP = ("A4", "B_local", "C", "D")
ARMS = {
    "flat": Config("flat", 1),
    "legacy1": Config("legacy", 1),
    "legacy2": Config("legacy"),
    "legacy_untied": Config("legacy", tied=False),
    "loop1": Config("loop", 1),
    "loop": Config("loop"),
    "untied": Config("loop", tied=False),
    "untied_matched": Config("loop", tied=False, width=28),
    **{f"A{k}": Config("A", slots=k) for k in (1, 2, 4, 8)},
    **{f"A4_r{r}": Config("A", r) for r in (1, 4, 8)},
    "A_ind": Config("A", interact=False),
    "A_partition": Config("A", partition=True),
    **{f"B_{s}": Config("B", state=s) for s in ("global", "local", "both")},
    "C": Config("C"),
    "C_slow": Config("C", every=2),
    "C_shared": Config("C", share_global=True),
    "C_mean": Config("C", aggregate=True),
    "D": Config("D"),
    "D_top": Config("D", feedback="top2"),
    "D_joint": Config("D", feedback="joint"),
    "D_acc": Config("D", accumulate=True),
    "D_aux": Config("D", aux=.3),
    "D_cons": Config("D", consistency=.5),
    **{f"D_{u}": Config("D", update=u) for u in ("residual", "gate", "clip")},
    "D_r1": Config("D", 1),
    "B_r1": Config("B", 1),
    "C_r1": Config("C", 1),
}


def objective(net, b, gold, trace=False):
    zs, states, _ = net(b, trace=trace)
    cfg = net.cfg
    loss = nll(zs[-1], gold)
    if cfg.aux:
        loss = loss + cfg.aux * torch.stack([nll(z, gold) for z in zs[1:-1]]).mean()
    if cfg.consistency:
        aug = augment(b, gold)
        z = net(aug)[0][-1]
        loss = loss + cfg.consistency * aligned_kl(zs[-1], z, aug["ix"], aug["valid"])
    return loss, zs, states


def targets(bank, ii, b):
    return bank.gold[:, :b["valid"].size(1)].index_select(0, torch.as_tensor(ii, device=bank.device))


def smoke(dev, arms, adaptive=False):
    ii = list(range(12))
    b = dev.batch(ii)
    alt, deleted = evaluation_views(dev, ii, b, labels("dev"))
    gold = targets(dev, ii, b)
    info = {}
    for name, cfg in arms.items():
        torch.manual_seed(41)
        net = create(cfg).to(dev.device)
        opt = torch.optim.AdamW(net.parameters(), lr=LR)
        loss, zs, states = objective(net, b, gold, trace=True)
        assert len(zs) == cfg.rounds+1 and torch.equal(zs[0], b["base"])
        assert all(torch.isfinite(z[b["valid"]]).all() for z in zs)
        moves = [float((a-bb).detach().norm()) for a, bb in zip(states, states[1:])]
        assert all(x > 0 for x in moves)
        loss.backward()
        grads = [p.grad for p in net.parameters() if p.requires_grad]
        assert all(g is not None and g.isfinite().all() for g in grads), name
        norm = float(torch.nn.utils.clip_grad_norm_(net.parameters(), 1., error_if_nonfinite=True))
        assert norm > 0
        opt.step()
        net.eval()
        with torch.no_grad():
            zz = net(b, adaptive=adaptive)[0][-1]
            za = net(alt, adaptive=adaptive)[0][-1]
            zd = net(deleted, adaptive=adaptive)[0][-1]
            err = float((zz.gather(1, alt["ix"])-za)[alt["valid"]].abs().max())
            diff = float((zs[-1]-zz)[b["valid"]].abs().max())
            assert err < 1e-4 and diff > 0 and zd[deleted["valid"]].isfinite().all(), name
        info[name] = dict(loss=loss.item(), grad_norm=norm, state_delta_norm=moves,
                          step_logit_change=diff, order_error=err, after=nll(zz, gold).item())
    return info


@torch.no_grad()
def accuracy(net, dev):
    net.eval()
    hits = 0
    for ii, b in dev.batches(BS):
        z = net(b)[0][-1]
        hits += int(targets(dev, ii, b).gather(1, z.argmax(1, keepdim=True)).sum())
    return hits


def fit(out, name, cfg, seed, train, dev):
    start = time.perf_counter()
    path = out/"weights"/f"{name}_{seed}.pt"
    meta = path.with_suffix(".json")
    if meta.exists():
        log = read(meta)
        assert log["sha256"] == sha(path) and log["cfg"] == asdict(cfg)
        assert log["protocol"] == sha(out/"config.json")
        return log
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    net = create(cfg).to(train.device)
    opt = torch.optim.AdamW(net.parameters(), lr=LR, weight_decay=.01)
    stats = []
    for epoch in range(EPOCHS):
        net.train()
        total, hits, max_grad = 0., 0, 0.
        for ii, b in train.batches(BS, rng):
            gold = targets(train, ii, b)
            opt.zero_grad(set_to_none=True)
            loss, zs, _ = objective(net, b, gold)
            loss.backward()
            grad = torch.nn.utils.clip_grad_norm_(net.parameters(), 1., error_if_nonfinite=True)
            opt.step()
            total += float(loss.detach()) * len(ii)
            hits += int(gold.gather(1, zs[-1].detach().argmax(1, keepdim=True)).sum())
            max_grad = max(max_grad, float(grad))
        assert np.isfinite(total) and max_grad > 0
        stats.append(dict(epoch=epoch+1, train_nll_plus_penalties=total/train.n,
                          max_preclip_norm=max_grad, train_hits=hits, dev_hits=accuracy(net, dev)))
    path.parent.mkdir(exist_ok=True)
    with path.open("xb") as f:
        torch.save(net.cpu().state_dict(), f)
    log = dict(name=name, cfg=asdict(cfg), seed=seed, epochs=stats, sha256=sha(path),
               parameters=sum(p.numel() for p in net.parameters() if p.requires_grad),
               seconds=time.perf_counter()-start, protocol=sha(out/"config.json"))
    save(meta, log)
    print(name, seed, log["parameters"], stats[-1]["dev_hits"], round(log["seconds"], 2), flush=True)
    return log


def main(out, device, threads, dry):
    torch.set_num_threads(threads)
    torch.backends.cuda.matmul.allow_tf32 = False
    dev = load_bank("dev", device)
    print("dev", dev.parity, flush=True)
    checks = smoke(dev, ARMS)
    print("Fixed smoke", len(checks), "ok", flush=True)
    if dry:
        return
    train = load_bank("train", device)
    print("train", train.parity, flush=True)
    paths = [HERE / f for f in ("PROTOCOL.md", "model.py", "train_latent.py", "data.py")]
    paths += [ROOT/"scripts/system_one_d123_model.py", SOURCE/"features.py", SOURCE/"readout.py",
              DATA/"protocol.json", DATA/"dev.zip", DATA/"train.zip", *sorted(DATA.glob("part??.jsonl"))]
    hashes = {str(p.relative_to(ROOT).as_posix()):sha(p) for p in paths}
    save(out/"config.json", dict(arms={k:asdict(c) for k,c in ARMS.items()}, seeds=SEEDS, batch=BS,
                                lr=LR, epochs=EPOCHS, device=device, torch=str(torch.__version__),
                                threads=threads, hashes=hashes, parity=[train.parity, dev.parity]))
    save(out/"smoke.json", checks)
    models, scores, weights = {}, {}, {}
    def suite(arms):
        for name, cfg in arms.items():
            results = [fit(out, name, cfg, seed, train, dev) for seed in SEEDS]
            scores[name] = sum(r["epochs"][-1]["dev_hits"] for r in results)/(dev.n*len(SEEDS))
            weights[name] = {str(r["seed"]): r["sha256"] for r in results}
            models[name] = dict(cfg=asdict(cfg), source=name, adaptive=False)
    suite(ARMS)
    rank = sorted(REP, key=lambda m: (-scores[m], m))
    parent = next(m for m in rank if m != "A4")
    extra = {"E_"+u:replace(ARMS[parent], rounds=4, update=u) for u in ("plain", "gate", "clip")}
    save(out/"stage2.json", dict(representatives=rank, dev=scores, parent=parent,
                                 extra={k:asdict(c) for k,c in extra.items()}))
    print("Stage 2", rank, parent, flush=True)
    save(out/"smoke_E.json", smoke(dev, extra, adaptive=True))
    suite(extra)
    for name in extra:
        models[name+"_adaptive"] = dict(models[name], adaptive=True)
    save(out/"lock.json", dict(config=sha(out/"config.json"), models=models, weights=weights,
                               dev=scores, winner=rank[0], parent=parent, pair=rank[:2], seeds=SEEDS))
    print("Sealed", len(weights)*len(SEEDS), "checkpoints", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--device", default="cpu")
    p.add_argument("--smoke", action="store_true")
    a = p.parse_args()
    main(a.out, a.device, a.threads, a.smoke)
