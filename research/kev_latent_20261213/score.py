"""Sealed-checkpoint scoring, deterministic perturbations and matched diagnostics."""
import argparse
from collections import Counter, defaultdict
import gzip
import json
from pathlib import Path
import numpy as np
import torch

from data import load_bank, labels, evaluation_views, read, save, sha, DATA, HERE, ROOT
from model import create, Config
from native import load_native
from metrics import evaluate
from prefix import prefix_bank


def read_locks(out):
    primary, extra = [read(d / "lock.json") for d in (out, out/"prefix")]
    for d, lock in zip((out, out/"prefix"), (primary, extra)):
        assert lock["config"] == sha(d/"config.json")
        for m, seeds in lock["weights"].items():
            for s, digest in seeds.items():
                assert sha(d/"weights"/f"{m}_{s}.pt") == digest
    for path, h in read(out/"config.json")["hashes"].items():
        assert sha(ROOT/path) == h, path
    assert read(out/"prefix/config.json")["main"] == primary["config"]
    assert primary["seeds"] == extra["seeds"]
    return primary, extra


def model_for(out, mode, seed):
    m = create(Config(**mode["cfg"]))
    path = out / "weights" / f"{mode['source']}_{seed}.pt"
    m.load_state_dict(torch.load(path, weights_only=True, map_location="cpu"))
    return m.eval()


def position_scores(rows):
    """Task-independent rule and a second rule conditional on public framework and K."""
    train = labels("train")
    sizes = {row["qid"]:list(row["menu"]) for row in
             map(json.loads, (DATA/"inputs.jsonl").read_bytes().splitlines()) if row["split"] == "train"}
    counts = defaultdict(Counter)
    for q, y in train.items():
        for key in ((y["framework"], len(sizes[q])), (None, len(sizes[q])), (None, None)):
            counts[key].update(sizes[q].index(g) for g in y["gold"])
    result = {"position":{}, "position_fw":{}}
    for row in rows:
        q, ids = row["qid"], row["order"]
        fw = q.rsplit("_", 2)[-2] if not q.startswith("ww-") else q[3:-5]
        n = len(ids)
        for m in result:
            table = counts.get((fw, n)) if m == "position_fw" else None
            table = table or counts.get((None, n)) or counts[None, None]
            result[m][q] = [float(table[j]) for j in range(n)]
    return result


def common(row, rounds):
    return dict(qid=row["qid"], order=row["order"], tokens=row["tokens"], rounds=rounds)


def static_rows(rows, scores):
    return {-1:[common(r, [scores[r["qid"]]]) for r in rows]}


def full_batch(net, b, adaptive):
    if net is None:
        return [b["base"]], [], []
    return net(b, adaptive=adaptive)


@torch.inference_mode()
def inference(bank, panels, net=None, adaptive=False):
    rows = []
    for ii, b, sh, de in panels:
        z, _, counts = full_batch(net, b, adaptive)
        z = torch.stack(z, 1).tolist()
        views = []
        for v in (sh, de):
            vs = full_batch(net, v, adaptive)[0][-1]
            views.append((v["ix"].tolist(), v["valid"].sum(1).tolist(), vs.tolist()))
        for j, i in enumerate(ii):
            source = bank.rows[i]
            ids = source["order"]
            n = len(ids)
            row = common(source, [a[:n] for a in z[j]])
            for name, (ix, lengths, logits) in zip(("shuffle", "delete"), views):
                k = lengths[j]
                if name == "delete" and k == n:
                    continue
                row[name] = dict(order=[ids[a] for a in ix[j][:k]], logits=logits[j][:k])
            if counts:
                row["active"] = [int(x[j]) for x in counts]
            rows.append(row)
    assert len(rows) == bank.n
    return rows


def fuse(a, b):
    def combine(x, y):
        def prob(z):
            v = np.exp(np.asarray(z) - max(z))
            return v / v.sum()
        return np.log((prob(x)+prob(y))*.5).tolist()
    rows = []
    for x, y in zip(a, b, strict=True):
        assert x["qid"] == y["qid"] and x["order"] == y["order"]
        r = common(x, [x["rounds"][0], combine(x["rounds"][-1], y["rounds"][-1])])
        for key in ("shuffle", "delete"):
            if key in x:
                assert x[key]["order"] == y[key]["order"]
                r[key] = dict(order=x[key]["order"], logits=combine(x[key]["logits"], y[key]["logits"]))
        rows.append(r)
    return rows


def archive(folder, preds):
    path = folder / "scores.jsonl.gz"
    with gzip.open(path, "xt", encoding="utf8", compresslevel=2) as f:
        for name, runs in preds.items():
            for seed, rows in runs.items():
                for r in rows:
                    f.write(json.dumps(dict(model=name, seed=seed, **r), allow_nan=False, separators=(",", ":"))+"\n")
    return sha(path)


def panels_for(bank, ys):
    return [(ii, b, *evaluation_views(bank, ii, b, ys)) for ii,b in bank.batches(64)]


def score(out, split, lock, ctx_lock):
    folder = out/"eval"/split
    if (folder/"complete.json").is_file():
        info = read(folder/"complete.json")
        assert info["lock"] == sha(out/"lock.json")
        assert all(sha(folder/f) == digest for f,digest in info["files"].items())
        return
    folder.mkdir(parents=True, exist_ok=True)
    bank = load_bank(split, "cpu")
    # Gold is used only by the deterministic wrong-candidate deletion builder and scoring.
    ys = labels(split)
    assert set(ys) == {r["qid"] for r in bank.rows}
    panels = panels_for(bank, ys)
    preds = {"tree":{-1:inference(bank, panels)}, "native":static_rows(bank.rows, load_native(split))}
    preds.update({m:static_rows(bank.rows, scores) for m,scores in position_scores(bank.rows).items()})
    for tag in ("loop2", "loop4", "raw2"):
        preds["frozen_"+tag] = {-1:[common(r, [r["logits"]["tree"],r["logits"][tag]]) for r in bank.rows]}
    for cfg, d in ((lock, out), (ctx_lock, out/"prefix")):
        if cfg is ctx_lock:
            bank = prefix_bank(bank)
            panels = panels_for(bank, ys)
            preds["context"] = {-1:inference(bank, panels)}
        for name, mode in cfg["models"].items():
            preds[name] = {s:inference(bank, panels, model_for(d, mode, s), mode["adaptive"])
                           for s in cfg["seeds"]}
            if split == "dev" and not mode["adaptive"]:
                for seed, rows in preds[name].items():
                    log = read(d/"weights"/f"{name}_{seed}.json")
                    hits = sum(r["order"][int(np.argmax(r["rounds"][-1]))] in ys[r["qid"]]["gold"] for r in rows)
                    assert hits == log["epochs"][-1]["dev_hits"], (name, seed)
    left, right = lock["pair"]
    preds["pair"] = {s:fuse(preds[left][s], preds[right][s]) for s in lock["seeds"]}
    archive(folder, preds)
    summary = evaluate(preds, ys, folder)
    active = {}
    for name, mode in lock["models"].items():
        if mode["adaptive"]:
            seq = [r for rows in preds[name].values() for r in rows]
            counts = np.asarray([r["active"] for r in seq])
            assert (np.diff(counts, axis=1) <= 0).all()
            active[name] = dict(mean_depth=float(counts.sum()/counts[:,0].sum()),
                                active_per_round=counts.sum(0).tolist(),
                                mean_executed_rounds=float((counts>0).sum(1).mean()))
    save(folder/"active.json", active)
    save(folder/"complete.json", dict(lock=sha(out/"lock.json"), extra=sha(out/"prefix/lock.json"),
         models=len(preds), scripts={p:sha(HERE/p) for p in ("score.py","metrics.py","native.py","prefix.py")},
         parity=bank.parity, zip_sha256=sha(DATA/(split+".zip")),
         files={p.name:sha(p) for p in folder.iterdir() if p.is_file()}))
    print(split, len(summary), "methods. Fixed winner", lock["winner"], summary[lock["winner"]]["accuracy"], flush=True)


def main(out):
    torch.set_num_threads(2)
    lock, ctx_lock = read_locks(out)
    groups = set()
    for split in ("train", "dev", "test", "framework_holdout", "ww"):
        current = {v["group"] for v in labels(split).values()}
        assert groups.isdisjoint(current), split
        groups.update(current)
    for split in ("dev", "test", "framework_holdout", "ww"):
        score(out, split, lock, ctx_lock)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    main(parser.parse_args().out)
