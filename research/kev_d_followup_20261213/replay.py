"""Historical route-D inference interventions. No training or checkpoint selection.

Three digits in a condition are the origin of the recurrent state, local
probability and pooled-candidate weights. 0 = before the first update,
1 = after that update, x = zero the indicated contribution. At no point is
the target available to the intervention forward.
"""
import argparse
from collections import Counter
import csv
import gzip
from itertools import product
import json
from pathlib import Path
import sys

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OLD = ROOT/"results"/"kev_latent_20261213"/"run01"
sys.path.insert(0, str(HERE.parent/"kev_latent_20261213"))
from data import DATA, read, save, sha, labels, load_bank
from model import gather
from metrics import _bootstrap, _contrast, REPS, SEED
from score import model_for

SPLITS = ("dev", "test", "framework_holdout", "ww")
CELLS = tuple("".join(s) for s in product("01", repeat=3)) + ("1x1", "11x", "1xx")
CONTRASTS = {"total": ("111", "000"), "state_P0": ("100", "000"),
             "state_P1": ("111", "011"), "refresh_z0": ("011", "000"),
             "refresh_z1": ("111", "100"), "scalar_at_summary0": ("110", "100"),
             "summary_at_scalar0": ("101", "100"), "scalar_at_summary1": ("111", "101"),
             "summary_at_scalar1": ("111", "110"), "feedback_vs_off": ("111", "1xx"),
             "scalar_vs_off": ("111", "1x1"), "summary_vs_off": ("111", "11x")}


@torch.inference_mode()
def intervene(net, batch):
    """Recompute only step two; use the trained first update unchanged."""
    reference, states, _ = net(batch, trace=True)
    mask = batch["valid"]
    msg = net.project(batch["steps"])
    cand = gather(net.project(batch["options"])+msg, batch["ix"])
    initial = cand + net.project(batch["decision"])[:, None, :]
    choices = {"0": initial, "1": states[0]}
    memory = torch.cat((msg, cand), 1)
    visible = torch.cat((batch["mask"], mask), 1)[:, None, :]
    probs = {str(t): z.softmax(-1)[..., None] for t, z in enumerate(reference[:2])}
    local = {k: net.prob(v) for k, v in probs.items()}
    pooled = {k: net.compare((v * cand).sum(1, keepdim=True)) for k, v in probs.items()}
    local["x"] = torch.zeros_like(local["0"])
    pooled["x"] = torch.zeros_like(pooled["0"])
    result = {}
    for key in CELLS:
        z, a, b = key
        x = choices[z] + local[a] + pooled[b]
        out = net.blocks[0](x, memory, visible)
        correction = (net.key_delta(out) * batch["pointer_q"][:, None]).sum(-1) / 16.
        result[key] = (batch["base"]+correction).masked_fill(~mask, -torch.inf)
    assert torch.equal(reference[1], result["000"])
    assert torch.equal(reference[2], result["111"])
    return {k: x.tolist() for k, x in result.items()}


def archived(split, lock):
    folder = OLD/"eval"/split
    meta = read(folder/"complete.json")
    assert meta["lock"] == sha(OLD/"lock.json")
    assert meta["zip_sha256"] == sha(DATA/f"{split}.zip")
    path = folder/"scores.jsonl.gz"
    assert sha(path) == meta["files"][path.name]
    with gzip.open(path, "rt", encoding="utf8") as f:
        items = [r for r in map(json.loads, f) if r["model"]=="D"]
    cache = {(r["seed"], r["qid"]):r for r in items}
    assert len(cache)==len(items)==meta["parity"]["n"]*len(lock["seeds"])
    with (folder/"diagnostics.csv").open(encoding="utf8", newline="") as f:
        original = {(int(r["seed"]),r["qid"]):r["after"] for r in csv.DictReader(f)
                    if r["key"]=="D_fixed_P0"}
    assert original.keys()==cache.keys()
    return cache, original


def run_split(split, lock, stream):
    cache, original = archived(split, lock)
    bank = load_bank(split, "cpu")
    seed_rows = []
    errors = []
    for seed in lock["seeds"]:
        net = model_for(OLD, lock["models"]["D"], seed)
        for ii, b in bank.batches(64):
            results = intervene(net, b)
            for j, i in enumerate(ii):
                item = bank.rows[i]
                q, ids = item["qid"], item["order"]
                ref = cache[seed,q]
                assert ref["order"] == ids
                scores = {k:z[j][:len(ids)] for k,z in results.items()}
                origin = [item["logits"]["tree"],scores["000"],scores["111"]]
                errors.append(float(np.max(np.abs(np.subtract(origin,ref["rounds"])))))
                assert np.array_equal(np.argmax(origin,axis=-1),np.argmax(ref["rounds"],axis=-1))
                assert ids[int(np.argmax(scores["100"]))]==original[seed,q]
                seed_rows.append(dict(split=split, qid=q, seed=seed, order=ids,
                                      tree=origin[0], scores=scores))
    assert len(seed_rows)==len(cache) and max(errors) < 1e-5
    ys = labels(split)
    assert len(ys) == bank.n
    scored = []
    for r in seed_rows:
        stream.write(json.dumps(r, separators=(",",":"),allow_nan=False)+"\n")
        y, ids = ys[r["qid"]], r["order"]
        gold = set(y["gold"])
        good = np.array([i in gold for i in ids])
        assert good.any() and (~good).any()
        row = dict(split=split, seed=r["seed"], qid=r["qid"], group=y["group"],
                   gold=" ".join(sorted(gold)), strict=" ".join(sorted(y["strict_gold"])),
                   tree=ids[int(np.argmax(r["tree"]))])
        for k,s in r["scores"].items():
            a = np.asarray(s)
            top = ids[int(np.argmax(a))]
            row["top_"+k] = top
            row["hit_"+k] = int(top in gold)
            row["margin_"+k] = float(a[good].max()-a[~good].max())
        row["flip"] = row["hit_111"]-row["hit_000"]
        scored.append(row)
    metadata = dict(n=bank.n, runs=len(scored), max_abs_error=max(errors),
                    archive_sha256=sha(OLD/"eval"/split/"scores.jsonl.gz"),
                    original_choices_matched=len(scored), frozen_P0_matched=len(scored))
    return scored,metadata


def tables(scored, seeds):
    nseed = len(seeds)
    n = len(scored)//nseed
    groups = [r["group"] for r in scored[:n]]
    for i in range(nseed):
        assert [r["qid"] for r in scored[i*n:(i+1)*n]]==[r["qid"] for r in scored[:n]]
    h = {k:np.array([r["hit_"+k] for r in scored]).reshape(nseed,n) for k in CELLS}
    pred = {k:np.array([r["top_"+k] for r in scored]).reshape(nseed,n) for k in CELLS}
    vals = np.stack([h[k].mean(0) for k in CELLS],axis=1)
    sampled = _bootstrap(groups,vals)
    boot = {k:sampled[:,j] for j,k in enumerate(CELLS)}
    def contrast(a,b):
        return _contrast(float((h[a]-h[b]).mean()),boot[a]-boot[b])
    effects = {key:dict(left=a,right=b,**contrast(a,b)) for key,(a,b) in CONTRASTS.items()}
    interaction = h["111"]-h["100"]-h["011"]+h["000"]
    effects["interaction"] = _contrast(float(interaction.mean()),boot["111"]-boot["100"]-boot["011"]+boot["000"])
    actual_cw = (h["111"]-h["000"])==-1
    actual_wc = (h["111"]-h["000"])==1
    stats = {}
    for k in CELLS:
        shift = h[k]-h["000"]
        stats[k] = dict(accuracy=float(h[k].mean()), seed_hits=h[k].sum(1).tolist(),
                        cw=int((shift==-1).sum()),wc=int((shift==1).sum()),net=int(shift.sum()),
                        cw_rate=float((shift==-1).sum()/h["000"].sum()),
                        wc_rate=float((shift==1).sum()/(1-h["000"]).sum()),
                        retained_repairs=int(h[k][actual_wc].sum()),
                        retained_harms=int((1-h[k][actual_cw]).sum()),
                        changed_vs_full=int((pred[k]!=pred["111"]).sum()),
                        **contrast(k,"000"))
    flips = [r for r in scored if r["flip"]]
    unique = {str(x):dict(qids=len({r["qid"] for r in flips if r["flip"]==x}),
                         groups=len({r["group"] for r in flips if r["flip"]==x})) for x in (-1,1)}
    return dict(n=n,groups=len(set(groups)),events=unique,cells=stats, contrasts=effects)


def write_csv(path, records):
    with path.open("x", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f,fieldnames=list(records[0]))
        w.writeheader()
        w.writerows(records)

def main(dest):
    torch.set_num_threads(2)
    if not __debug__:
        raise RuntimeError("verification requires assertions")
    lock = read(OLD/"lock.json")
    assert lock["seeds"]==[41,42,43]
    assert lock["config"]==sha(OLD/"config.json")
    assert all(sha(ROOT / name)==expected for name,expected in read(OLD/"config.json")["hashes"].items())
    cfg=lock["models"]["D"]
    assert cfg["source"]=="D" and cfg["cfg"]["feedback"]=="full"
    assert not cfg["adaptive"] and cfg["cfg"]["rounds"]==2
    for seed,h in lock["weights"]["D"].items():
        assert sha(OLD/"weights"/f"D_{seed}.pt")==h
    results, all_rows, verification = {}, [], {}
    dest.mkdir(parents=True,exist_ok=False)
    with gzip.open(dest/"scores.jsonl.gz","xt",encoding="utf8",compresslevel=2) as f:
        for split in SPLITS:
            scored, verification[split] = run_split(split,lock,f)
            results[split] = tables(scored, lock["seeds"])
            all_rows.extend(scored)
            print(split,verification[split],results[split]["cells"]["111"],flush=True)
    write_csv(dest/"cases.csv",all_rows)
    write_csv(dest/"flips.csv",[r for r in all_rows if r["flip"]])
    save(dest/"summary.json",results)
    save(dest/"manifest.json",dict(script=sha(Path(__file__)), D=cfg, seeds=lock["seeds"],
        lock=sha(OLD/"lock.json"), weights=lock["weights"]["D"], bootstrap_reps=REPS,
        bootstrap_seed=SEED, torch=str(torch.__version__), threads=2, verification=verification,
        keys="z / scalar probability / summary weights. 0 original, 1 first round, x zero contribution",
        hashes={p.name:sha(p) for p in dest.iterdir() if p.is_file()}))


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out",type=Path,default=ROOT/"results"/"kev_d_followup_20261213"/"replay")
    main(p.parse_args().out)
