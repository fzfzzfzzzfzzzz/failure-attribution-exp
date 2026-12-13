"""Offline scoring of experiment G after the prediction file is sealed.

Each seed makes its own choice. Average their binary hits within the trace,
and resample complete task groups with the seed and selector axes kept paired.
No averaging of logits, selection of checkpoints or refitting of the heads.
"""
import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
import os
from pathlib import Path

if __name__ == "__main__":
    for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
        os.environ[key] = "1"

import numpy as np


HERE = Path(__file__).resolve().parent
PRO, FROZEN, LEARNED = (HERE / name for name in ("pro", "frozen", "learned"))
D = HERE.parents[1] / "results/pruning_abcd_20261213/D"
SPLITS = ("ww", "dev", "test", "framework_holdout")
ARMS = ("hybrid", "masprism_top3", "triage", "dependency")
HEADS = ("pointer", "plain_shared", "plain_ind", "shared1", "shared3",
         "ind1", "ind3", "untied3", "trace3")
FROZEN_METHODS = ("tree", "anchor")
BASELINES = FROZEN_METHODS + ("position", "first", "last")
ARCHIVED = ("D_native_C", "D_tree_C", "D_tree_B")
SEEDS = (41, 42, 43)
BOOT_SEED, REPS = 20261213, 10000


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def records(path, digest):
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != digest:
        raise ValueError(f"Invalid SHA-256 for {path}")
    return [json.loads(line) for line in raw.splitlines() if line.strip()]


def tensor(z, shape):
    array = np.asarray(z)
    if array.shape != shape or array.dtype.kind not in "fiu" or not np.isfinite(array).all():
        raise ValueError(f"Expected finite numerical logits of shape {shape}")
    return array


def load_predictions(folder, packed, audit):
    manifest = json.loads((folder / "manifest.json").read_bytes())
    if "seeds" in manifest:
        assert list(map(int, manifest["seeds"])) == list(SEEDS)
    rows = records(folder / "predictions.jsonl", manifest["predictions_sha256"])
    idx = {r["qid"]: r for r in rows}
    wanted = {x["qid"] for x in packed if x["split"] in SPLITS}
    assert len(idx) == len(rows) == len(wanted) and set(idx) == wanted
    for x in packed:
        if x["qid"] not in wanted:
            continue
        r = idx[x["qid"]]
        assert r["split"] == x["split"] and r["order"] == list(x["menu"])
        assert set(r["scores"]) == set(HEADS)
        for m in HEADS:
            tensor(r["scores"][m], (len(SEEDS), len(r["order"])))
    audit.update(predictions_sha256=manifest["predictions_sha256"],
                 manifest_sha256=sha(folder / "manifest.json"), predictions=len(idx))
    return idx


def load_frozen(packed, protocol, audit):
    paths = sorted(FROZEN.glob("part??.jsonl"))
    assert paths
    idx = {}
    for i, file in enumerate(paths):
        seal = json.loads(file.with_suffix(".json").read_bytes())
        ident = seal["identity"]
        assert ident["index"] == i and ident["shards"] == len(paths)
        assert ident["protocol"] == audit["protocol_sha256"]
        assert all(ident["meta"][k] == v for k, v in protocol["checkpoint"].items())
        if not {"sha256", "rows"} <= seal.keys():
            raise ValueError(f"Frozen shard {file.name} is a partial snapshot. Supply the completed shard and its seal.")
        rows = records(file, seal["sha256"])
        assert len(rows) == seal["rows"] == ident["n"]
        audit["frozen_sha256"][file.name] = seal["sha256"]
        for r, x in zip(rows, packed[i::len(paths)], strict=True):
            assert r["qid"] == x["qid"] and r["qid"] not in idx
            assert x["split"] == r["split"] and list(x["menu"]) == r["order"]
            assert 0 < r["tokens"] <= 8192
            if r["split"] in SPLITS:
                for m in FROZEN_METHODS:
                    tensor(r["logits"][m], (len(r["order"]),))
            idx[r["qid"]] = r
    assert len(idx) == len(packed)
    return idx


def load_panel(split, pro_meta, protocol, by_id, frozen, audit):
    ww = split == "ww"
    directory = D if ww else PRO / split
    meta = json.loads((D / "freeze.json").read_bytes()) if ww else pro_meta["partitions"][split]
    inputs = records(directory / "inputs.jsonl", meta["inputs_sha256"])
    labels = records(directory / "labels.jsonl", meta["labels_sha256"])
    audit["labels_sha256"][split] = meta["labels_sha256"]
    assert len(inputs) == len(labels) == meta["n"] == protocol["counts"][split]
    assert len({x["qid"] for x in inputs}) == len(inputs)
    assert len({y["group"] for y in labels}) == meta["groups"]
    views = {}
    if ww:
        assert meta["inputs_sha256"] == protocol["D"]
        for path in sorted((D / "gpu").glob("shard??.jsonl")):
            seal = json.loads(path.with_suffix(".json").read_bytes())
            ident = seal["identity"]
            assert ident["inputs"] == protocol["D"]
            assert all(ident[k] == v for k, v in protocol["checkpoint"].items())
            rows = records(path, seal["sha256"])
            assert len(rows) == seal["rows"]
            audit["D_sha256"][path.name] = seal["sha256"]
            for row in rows:
                assert row["qid"] not in views
                views[row["qid"]] = row["views"]
        assert views.keys() == {x["qid"] for x in inputs}
    for x, y in zip(inputs, labels, strict=True):
        q, order = x["qid"], list(x["menu"])
        assert q == y["qid"] and by_id[q]["split"] == split
        assert order == list(by_id[q]["menu"]) == sorted(order)
        assert {k: v for k, v in by_id[q].items() if k != "split"} == {
            k: v for k, v in x.items() if k != "short"}
        if ww:
            assert set(x["short"]) == set(ARMS)
            y.update(framework=q[3:-5], benchmark="Who&When", truncated=False,
                     gold=[y["gold"]], strict_gold=[y["gold"]])
            f = views[q]["full"]
            assert f["input_ids_sha256"] == frozen[q]["hash"] and f["tokens"] == frozen[q]["tokens"]
            for arm, keep in {"full":order, **x["short"]}.items():
                v = views[q][arm]
                assert keep and keep == v["order"] == [k for k in order if k in keep]
                for m in ("native","tree"):
                    z = tensor(v[m]["logits"], (len(keep),))
                    assert keep[int(z.argmax())] == v[m]["choice"]
        assert y["strict_gold"] and set(y["strict_gold"]) <= set(y["gold"]) <= set(order)
    return inputs, labels, views


def position_prior(xs, ys):
    counts = defaultdict(Counter)
    for x, y in zip(xs, ys, strict=True):
        order = list(x["menu"])
        size = len(order)
        for key in ((y["framework"], size), (None,size), (None,None)):
            counts[key].update(order.index(step) for step in y["gold"])

    def choose(framework, keep):
        size = len(keep)
        for level, key in (("framework_k", (framework,size)), ("k",(None,size)), ("global",(None,None))):
            if key in counts:
                return keep[max(range(size),key=counts[key].__getitem__)], level
        raise ValueError("No position counts")
    return choose


def make_cases(split, xs, ys, views, frozen, pred, position):
    """One row per menu. Never refit a head, recalculate a shortlist or average predictions."""
    ww = split == "ww"
    for x, y in zip(xs, ys, strict=True):
        q = x["qid"]
        f, r = frozen[q], pred[q]
        order = r["order"]
        assert order == f["order"] == list(x["menu"])
        z = np.asarray([r["scores"][m] for m in HEADS])
        base = {m:dict(zip(order,f["logits"][m],strict=True)) for m in FROZEN_METHODS}
        if ww:
            dz = dict(zip(order,views[q]["full"]["tree"]["logits"],strict=True))
        for arm in (("full", *ARMS) if ww else ("full",)):
            keep = order if arm == "full" else x["short"][arm]
            positions = [order.index(k) for k in keep]
            assert positions == sorted(set(positions))
            winners = np.asarray(keep)[z[:, :, positions].argmax(axis=-1)]
            chosen = {f"{m}_{s}":str(winners[i,j]) for i,m in enumerate(HEADS) for j,s in enumerate(SEEDS)}
            chosen.update({m:max(keep,key=scores.get) for m,scores in base.items()})
            chosen["position"], level = position(y["framework"],keep)
            chosen.update(first=keep[0],last=keep[-1])
            if ww:
                sv = views[q][arm]
                chosen.update(D_native_C=sv["native"]["choice"], D_tree_C=sv["tree"]["choice"],
                              D_tree_B=max(keep,key=dz.get))
            assert all(v in keep for v in chosen.values())
            mean_hits = {
                f"{m}_{target}_mean": sum(chosen[f"{m}_{s}"] in y[target] for s in SEEDS) / len(SEEDS)
                for target in (("gold",) if ww else ("gold", "strict_gold")) for m in HEADS
            }
            yield dict(split=split,arm=arm,qid=q,group=y["group"],framework=y["framework"],
                       benchmark=y["benchmark"],truncated=int(y["truncated"]),tokens=f["tokens"],
                       k=len(keep),full_k=len(order),order=" ".join(keep),gold=" ".join(y["gold"]),
                       strict_gold=" ".join(y["strict_gold"]),position_source=level,
                       retained=int(bool(set(y["gold"]) & set(keep))), **chosen, **mean_hits)


def strata(rows, ww, arm):
    yield "all", rows
    if arm == "full":
        for key in sorted({r["framework"] for r in rows}):
            part = [r for r in rows if r["framework"] == key]
            yield f"framework={key}", part
            if not ww:
                yield f"framework={key},truncated=0", [r for r in part if not r["truncated"]]
        if not ww:
            for k in (0,1):
                yield f"truncated={k}", [r for r in rows if r["truncated"] == k]
    else:
        yield "shorter_multi", [r for r in rows if 1 < r["k"] < r["full_k"]]
        yield "gold_retained", [r for r in rows if r["retained"]]


def grouped_intervals(groups, correct, ii, jj):
    """correct is [menu, method, seed]. Last output seed slot is the per-item mean."""
    ids, cluster = np.unique(groups,return_inverse=True)
    n = len(ids)
    sizes = np.bincount(cluster,minlength=n)
    by_group = np.zeros((n,*correct.shape[1:]),dtype=np.float64)
    np.add.at(by_group,cluster,correct)
    flat = by_group.reshape(n,-1)
    rng = np.random.default_rng(BOOT_SEED)
    draws = np.empty((REPS,*correct.shape[1:]),dtype=np.float64)
    for start in range(0,REPS,1024):
        b = min(1024,REPS-start)
        selected = rng.integers(n,size=(b,n))
        weights = np.bincount((selected+n*np.arange(b)[:,None]).ravel(),
                              minlength=b*n).reshape(b,n).astype(np.float64)
        denom = weights @ sizes
        draws[start:start+b] = ((weights @ flat)/denom[:,None]).reshape(b,*correct.shape[1:])
    draws = np.concatenate([draws,draws.mean(axis=-1,keepdims=True)],axis=-1)
    ci = np.quantile(draws,[.025,.975],axis=0)
    ci_diff = np.quantile(100*(draws[:,ii,:]-draws[:,jj,:]),[.025,.975],axis=0)
    return ci,ci_diff


def summarize(split, data):
    ww = split=="ww"
    methods = HEADS+BASELINES+(ARCHIVED if ww else ())
    pairs = [("ind3",m) for m in methods if m!="ind3"]
    pairs += [("ind1","shared1"),("ind1","tree"),("plain_ind","plain_shared"),
              ("shared3","shared1"),("trace3","tree")]
    ii,jj = [np.array([methods.index(m) for m in col]) for col in zip(*pairs)]
    keys = [f"{m}_{s}" if m in HEADS else m for m in methods for s in SEEDS]
    sums,contrasts = [],[]
    for arm in (("full",*ARMS,"pooled") if ww else ("full",)):
        selected = [r for r in data if (r["arm"]!="full" if arm=="pooled" else r["arm"]==arm)]
        for scope,rows in strata(selected,ww,arm):
            if not rows:
                continue
            groups = [r["group"] for r in rows]
            n = len(rows)
            pred = np.asarray([[r[k] for k in keys] for r in rows]).reshape(n,len(methods),len(SEEDS))
            changed = pred[:,ii]!=pred[:,jj]
            for target in (("gold",) if ww else ("gold","strict_gold")):
                info = dict(split=split,arm=arm,scope=scope,target=target,n=n,groups=len(set(groups)),
                            traces=len({r["qid"] for r in rows}))
                valid = [set(r[target].split()) for r in rows]
                hits = np.array([[r[k] in g for k in keys] for r,g in zip(rows,valid,strict=True)],
                                dtype=np.int8).reshape(pred.shape)
                ci,pci = grouped_intervals(groups,hits,ii,jj)
                def totals(a):
                    t = a.sum(axis=0)
                    return np.concatenate([t,t.mean(axis=1,keepdims=True)],axis=1)
                counts = totals(hits)
                delta = hits[:,ii]-hits[:,jj]
                gain, loss, changes = totals(delta==1),totals(delta==-1),totals(changed)
                both_right = totals(changed & (hits[:,ii]==1) & (hits[:,jj]==1))
                both_wrong = totals(changed & (hits[:,ii]==0) & (hits[:,jj]==0))
                assert np.allclose(gain-loss,counts[ii]-counts[jj])
                assert np.allclose(changes,gain+loss+both_wrong+both_right)
                for j,s in ((-1,"mean"),*enumerate(SEEDS)):
                    for i,m in enumerate(methods):
                        sums.append(dict(**info,seed=s,method=m,correct=counts[i,j],
                            accuracy=counts[i,j]/n,accuracy_low=ci[0,i,j],accuracy_high=ci[1,i,j]))
                    for i,(m,b) in enumerate(pairs):
                        contrasts.append(dict(**info,seed=s,method=m,baseline=b,correct=counts[ii[i],j],
                             baseline_correct=counts[jj[i],j],delta_pp=100*(gain[i,j]-loss[i,j])/n,
                             low_pp=pci[0,i,j],high_pp=pci[1,i,j],gain=gain[i,j],loss=loss[i,j],
                             switch=changes[i,j],wrong_switch=both_wrong[i,j],right_switch=both_right[i,j]))
    return sums,contrasts


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--learned",type=Path,default=LEARNED)
    parser.add_argument("--split",choices=(*SPLITS,"all"),default="all")
    parser.add_argument("--out",type=Path)
    args=parser.parse_args()
    splits=SPLITS if args.split=="all" else (args.split,)
    dest=args.out or (args.learned/"eval" if args.split=="all" else args.learned/"eval"/args.split)
    if not __debug__:
        raise RuntimeError("Input validation requires Python assertions")
    out=dest.resolve()
    if any(out==d or d in out.parents for d in (D.resolve(),PRO.resolve(),FROZEN.resolve())):
        raise ValueError("Refusing to write into source archives")
    proto=json.loads((FROZEN/"protocol.json").read_bytes())
    assert sha(PRO/"manifest.json")==proto["pro_manifest"]
    manifest=json.loads((PRO/"manifest.json").read_bytes())
    packed=records(FROZEN/"inputs.jsonl",proto["inputs"])
    by_id={r["qid"]:r for r in packed}
    assert len(by_id)==len(packed)==proto["n"]
    assert Counter(r["split"] for r in packed)==proto["counts"]
    audit=dict(script_sha256=sha(Path(__file__)),protocol_sha256=sha(FROZEN/"protocol.json"),
               frozen_sha256={},labels_sha256={},D_sha256={},splits=splits,seeds=SEEDS,
               bootstrap_seed=BOOT_SEED,replicates=REPS,numpy=np.__version__,
               estimation="Trace-wise mean of seed hit indicators. No voting. Same trace weights across seeds.",
               ci="Original task groups sampled with replacement, all menus and seed predictions paired. "
                  "Percentile intervals are descriptive, without multiplicity adjustment.",
               units="accuracy, accuracy_low and accuracy_high are fractions. Deltas and paired limits are "
                     "percentage points. Mean counts are averages, not totals across seeds.",
               pooled="Four equally weighted selectors on the same traces, full menu excluded.",
               prediction="Full-menu logits masked to chronological shortlist with earliest tie. D_native_C "
                         "and D_tree_C are actual archive re-scores. D_tree_B masks original D tree logits.",
               position="Train gold counts at (framework, menu size), then menu size, then all. Earliest tie.")
    pred=load_predictions(args.learned,packed,audit)
    frozen=load_frozen(packed,proto,audit)
    train_x,train_y,_=load_panel("train",manifest,proto,by_id,frozen,audit)
    position=position_prior(train_x,train_y)
    all_cases,summary,contrasts=[],[],[]
    for split in splits:
        xs,ys,views=load_panel(split,manifest,proto,by_id,frozen,audit)
        rows=list(make_cases(split,xs,ys,views,frozen,pred,position))
        summ,diff=summarize(split,rows)
        all_cases.extend(rows)
        summary.extend(summ)
        contrasts.extend(diff)
        for arm in dict.fromkeys(r["arm"] for r in summ):
            hits={r["method"]:round(r["correct"],3) for r in summ if r["seed"]=="mean"
                  and r["scope"]=="all" and r["arm"]==arm and r["target"]=="gold"}
            print(split,arm,hits)
    dest.mkdir(parents=True,exist_ok=True)
    for name,rows in (("cases",all_cases),("summary",summary),("contrasts",contrasts)):
        path=dest/f"{name}.csv"
        fields=list(dict.fromkeys(k for r in rows for k in r))
        with path.open("w",encoding="utf-8-sig",newline="") as f:
            writer=csv.DictWriter(f,fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)
        audit[name+"_sha256"]=sha(path)
    (dest/"audit.json").write_bytes((json.dumps(audit,indent=2)+"\n").encode())


if __name__=="__main__":
    main()
