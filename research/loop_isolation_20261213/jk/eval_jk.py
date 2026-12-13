"""Offline evaluation of the two sealed J/K prediction streams. No model imports."""
from collections import Counter
import csv
import hashlib
import io
import json
import os
from pathlib import Path
import sys

JK = Path(__file__).resolve().parent
ROOT = JK.parent
sys.path.insert(0, str(ROOT))
if __name__ == "__main__":
    sys.dont_write_bytecode = True
    for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
        os.environ[key] = "1"
import numpy as np
import learned_eval as g


SIZES = {"ww": 134, "dev": 134, "test": 132, "framework_holdout": 279, "extra": 18}
SEEDS = (41, 42, 43)
HEADS = ("j0", "j1", "j2", "j3", "s0", "s1", "s2", "j4", "k0", "k3", "k_local", "k_shared")
SHARED = ("s0", "s1", "s2", "j4", "k_shared")
BASE = ("tree", "native", "position", "first", "last")
POSITIONS = ("early", "middle", "late")
METHODS = HEADS + BASE
PAIRS = ([("j3", b) for b in ("j0", "j1", "j2", "j4", "tree", "native")]
         + [("k3", b) for b in ("j0", "j3", "k0", "k_local", "k_shared", "tree", "native")]
         + [("j1", "j0"), ("j2", "j0"), ("j4", "s0"), ("k0", "j0")])
II, JJ = (np.array([METHODS.index(k) for k in col]) for col in zip(*PAIRS))


def checked(path, expected, audit):
    raw = path.read_bytes()
    actual = hashlib.sha256(raw).hexdigest()
    if expected is not None and actual != expected:
        raise ValueError(f"Invalid SHA-256 for {path}")
    audit["sources"][path.relative_to(ROOT).as_posix()] = actual
    return raw


def meta(path, audit):
    return json.loads(checked(path, None, audit))


def records(path, expected, audit):
    assert expected
    return [json.loads(line) for line in checked(path, expected, audit).splitlines()]


def index(rows):
    result = {r["qid"]: r for r in rows}
    assert len(result) == len(rows), "duplicate qid"
    return result


def predictions(audit):
    """Complete both integrity checks before opening any evaluation labels."""
    manifest = meta(JK / "manifest.json", audit)
    assert tuple(manifest["seeds"]) == SEEDS and tuple(manifest["heads"]) == HEADS
    full = index(records(JK / "predictions.jsonl", manifest["predictions_sha256"], audit))
    assert Counter(r["split"] for r in full.values()) == SIZES
    short = {}
    for r in records(JK / "shared_short.jsonl", manifest["shared_short_sha256"], audit):
        key = (r["qid"], r["arm"])
        assert key not in short and r.get("split", "ww") == "ww"
        short[key] = r
    assert short.keys() == {(q, a) for q, r in full.items() if r["split"] == "ww" for a in g.ARMS}
    for rows, methods in ((full.values(), HEADS), (short.values(), SHARED)):
        for r in rows:
            order = r["order"]
            assert order and order == sorted(set(order)), r["qid"]
            assert set(r["scores"]) == set(methods), r["qid"]
            for name in methods:
                r["scores"][name] = g.tensor(r["scores"][name], (len(SEEDS), len(order)))
    audit.update(predictions_sha256=manifest["predictions_sha256"],
                 shared_short_sha256=manifest["shared_short_sha256"],
                 full_rows=len(full), shared_short_rows=len(short))
    return full, short


def reference_rows(audit):
    # The sealed G cases already join the four D reruns, labels, task groups and position prior.
    folder = ROOT / "learned/eval"
    prev = meta(folder / "audit.json", audit)
    raw = checked(folder / "cases.csv", prev["cases_sha256"], audit)
    rows = list(csv.DictReader(io.StringIO(raw.decode("utf-8-sig"))))
    native = index(records(ROOT / "native_pro.jsonl",
                           meta(ROOT / "native_pro_audit.json", audit)["predictions_sha256"], audit))
    assert native.keys() == {y["qid"] for y in rows if y["split"] != "ww"}
    for y in rows:
        if y["split"] == "ww":
            # D_tree_C re-reads the supplied menu. G's plain "tree" masks a cached full-menu score.
            y.update(tree=y["D_tree_C"], native=y["D_native_C"])
        else:
            n = native[y["qid"]]
            assert n["split"] == y["split"] and n["order"] == y["order"].split()
            assert n["tokens"] == int(y["tokens"])
            y.update(native=n["choice"])
        yield y

    ex = ROOT / "extra"
    spec = meta(ex / "protocol.json", audit)
    assert spec["parent"] == prev["protocol_sha256"]
    extras = {}
    for name in ("labels", "native"):
        info = meta(ex / "local" / f"{name}_audit.json", audit)
        assert info["inputs_sha256"] == spec["inputs"]
        extras[name] = index(records(ex / "local" / f"{name}.jsonl", info[name + "_sha256"], audit))
    assert extras["native"].keys() == extras["labels"].keys() and len(extras["labels"]) == SIZES["extra"]
    # Use the very same cleaned Pro training set and ordinal prior as G for the added long traces.
    train = meta(ROOT / "pro/manifest.json", audit)["partitions"]["train"]
    tx, ty = [records(ROOT / "pro/train" / f"{key}.jsonl", train[key + "_sha256"], audit)
              for key in ("inputs", "labels")]
    assert train["labels_sha256"] == prev["labels_sha256"]["train"]
    assert [x["qid"] for x in tx] == [y["qid"] for y in ty]
    position = g.position_prior(tx, ty)
    for i in range(3):
        file = ex / f"part{i:02}.jsonl"
        seal = meta(file.with_suffix(".json"), audit)
        assert seal["identity"]["protocol"] == audit["sources"]["extra/protocol.json"]
        part = records(file, seal["sha256"], audit)
        assert len(part) == seal["rows"]
        for r in part:
            q, order = r["qid"], r["order"]
            n, y = extras["native"][q], extras["labels"][q]
            assert n["split"] == r["split"] == "extra" and order == n["order"]
            assert n["tokens"] == r["tokens"] and n["input_ids_sha256"] == r["hash"]
            z = g.tensor(r["logits"]["tree"], (len(order),))
            yield dict(qid=q, group=y["group"], split="extra", arm="full", framework=y["framework"],
                       benchmark=y["benchmark"], truncated=int(y["truncated"]), order=" ".join(order),
                       gold=" ".join(y["gold"]), strict_gold=" ".join(y["strict_gold"]),
                       tokens=r["tokens"], tree=order[int(z.argmax())], native=n["choice"],
                       position=position(y["framework"], order)[0], first=order[0], last=order[-1])


def targets(split):
    return ("gold",) if split in ("ww", "extra") else ("gold", "strict_gold")


def make_cases(full, short, refs):
    result, seen, identities = [], set(), {}
    for y in refs:
        q, arm, split = y["qid"], y["arm"], y["split"]
        r = full[q]
        key = (q, arm)
        assert key not in seen and split == r["split"] and y["group"]
        seen.add(key)
        keep, order = y["order"].split(), r["order"]
        if arm == "full":
            assert keep == order
        else:
            assert split == "ww" and keep == short[key]["order"] == [k for k in order if k in keep]
        gold = y["gold"].split()
        strict = y["strict_gold"].split()
        assert strict and set(strict) <= set(gold) <= set(order)
        identity = (split, y["group"], gold, strict)
        assert identities.setdefault(q, identity) == identity
        retained = int(bool(set(gold) & set(keep)))
        rank, where = "", ""
        if split == "ww":
            assert len(gold) == 1 and retained == int(y["retained"])
            if retained:
                rank = keep.index(gold[0]) + 1
                if len(keep) >= 2:
                    where = "early" if rank == 1 else ("late" if rank == len(keep) else "middle")
        row = dict(split=split, qid=q, group=y["group"], framework=y["framework"], benchmark=y["benchmark"],
                   truncated=int(y["truncated"]), tokens=int(y["tokens"]), arm=arm, order=y["order"],
                   k=len(keep), full_k=len(order), gold=y["gold"], strict_gold=y["strict_gold"],
                   retained=retained, gold_rank=rank, gold_position=where)
        slots = [order.index(k) for k in keep]
        for m in HEADS:
            if arm != "full" and m in SHARED:
                scores = short[key]["scores"][m]
            else:
                scores = r["scores"][m][:, slots]
            choices = [keep[int(i)] for i in scores.argmax(axis=1)]
            row.update({f"{m}_{s}": v for s, v in zip(SEEDS, choices, strict=True)})
            for t in targets(split):
                row[f"{m}_{t}_mean"] = sum(v in row[t].split() for v in choices) / len(SEEDS)
        for b in BASE:
            assert y[b] in keep
            row[b] = y[b]
        result.append(row)
    assert seen == ({(q, "full") for q in full} | set(short))
    return result


def panels(rows):
    for split in SIZES:
        part = [r for r in rows if r["split"] == split]
        arms = ("full", *g.ARMS, "pooled", "masprism_exact3") if split == "ww" else ("full",)
        for arm in arms:
            if arm == "pooled":
                block = [r for r in part if r["arm"] in g.ARMS]
            elif arm == "masprism_exact3":
                block = [r for r in part if r["arm"] == "masprism_top3" and r["k"] == 3]
            else:
                block = [r for r in part if r["arm"] == arm]
            scopes = {"all": block}
            if split == "ww":
                if arm != "full":
                    scopes["retained"] = [r for r in block if r["retained"]]
                    scopes["retained_multi"] = [r for r in block if r["gold_position"]]
                for where in POSITIONS:
                    scopes[where] = [r for r in block if r["gold_position"] == where]
                if all(scopes[w] for w in POSITIONS):
                    scopes["balanced"] = [r for r in block if r["gold_position"]]
            elif split != "extra":
                scopes["uncompressed"] = [r for r in block if not r["truncated"]]
                if split == "framework_holdout":
                    scopes["macnet"] = [r for r in block if r["framework"] == "macnet"]
            for scope, selected in scopes.items():
                if selected:
                    yield split, arm, scope, selected


def balanced_intervals(groups, slots, hit):
    """Joint cluster draws for a mean of three rates with random denominators."""
    ids, group = np.unique(groups, return_inverse=True)
    n = len(ids)
    by_group = np.zeros((n, len(POSITIONS), *hit.shape[1:]), dtype=float)
    sizes = np.zeros((n, len(POSITIONS)), dtype=float)
    np.add.at(by_group, (group, slots), hit)
    np.add.at(sizes, (group, slots), 1)
    rng = np.random.default_rng(g.BOOT_SEED)
    draws = np.empty((g.REPS, *hit.shape[1:]), dtype=float)
    start, redrawn = 0, 0
    while start < g.REPS:
        b = min(1024, g.REPS - start)
        picked = rng.integers(n, size=(b, n))
        weights = np.bincount((picked+n*np.arange(b)[:, None]).ravel(),
                              minlength=b*n).reshape(b, n).astype(float)
        denom = weights @ sizes
        # A missing class has no rate. Retain entire task draws only if all rates exist.
        valid = (denom > 0).all(axis=1)
        count = int(valid.sum())
        redrawn += b - count
        if not count:
            continue
        sums = (weights[valid] @ by_group.reshape(n, -1)).reshape(count, *by_group.shape[1:])
        draws[start:start+count] = (sums / denom[valid, :, None, None]).mean(axis=1)
        start += count
    draws = np.concatenate([draws, draws.mean(axis=2, keepdims=True)], axis=2)
    ci = np.quantile(draws, [.025, .975], axis=0)
    pc = np.quantile(100*(draws[:, II]-draws[:, JJ]), [.025, .975], axis=0)
    return ci, pc, redrawn


def evaluate(rows):
    summary, contrasts = [], []
    keys = [f"{m}_{s}" if m in HEADS else m for m in METHODS for s in SEEDS]
    for split, arm, scope, block in panels(rows):
        groups = [r["group"] for r in block]
        n = len(block)
        choices = np.array([[r[k] for k in keys] for r in block]).reshape(n, len(METHODS), len(SEEDS))
        changed = choices[:, II] != choices[:, JJ]
        for target in targets(split):
            info = dict(split=split, arm=arm, scope=scope, target=target, n=n,
                        groups=len(set(groups)), traces=len({r["qid"] for r in block}))
            allowed = [set(r[target].split()) for r in block]
            hit = np.array([[r[k] in gold for k in keys] for r, gold in zip(block, allowed, strict=True)],
                           dtype=np.int8).reshape(choices.shape)
            if scope == "balanced":
                slots = np.array([POSITIONS.index(r["gold_position"]) for r in block])
                sizes = np.bincount(slots, minlength=len(POSITIONS))
                assert (sizes > 0).all()
                weights = n / (len(POSITIONS) * sizes[slots])
                ci, pc, redrawn = balanced_intervals(groups, slots, hit)
            else:
                weights = np.ones(n)
                ci, pc = g.grouped_intervals(groups, hit, II, JJ)
                redrawn = 0
            info["redrawn"] = redrawn

            def totals(values):
                t = (values * weights[:, None, None]).sum(axis=0)
                return np.column_stack((t, t.mean(axis=1)))

            counts = totals(hit)
            raw = hit.sum(axis=0)
            raw = np.column_stack((raw, raw.mean(axis=1)))
            delta = hit[:, II] - hit[:, JJ]
            gain, loss, switch = totals(delta == 1), totals(delta == -1), totals(changed)
            both_right = totals(changed & (hit[:, II] == 1) & (hit[:, JJ] == 1))
            both_wrong = totals(changed & (hit[:, II] == 0) & (hit[:, JJ] == 0))
            assert np.allclose(gain-loss, counts[II]-counts[JJ])
            assert np.allclose(switch, gain+loss+both_right+both_wrong)
            for j, seed in ((-1, "mean"), *enumerate(SEEDS)):
                for i, m in enumerate(METHODS):
                    summary.append(dict(**info, seed=seed, method=m, correct=counts[i,j], raw_correct=raw[i,j],
                         accuracy=counts[i,j]/n, accuracy_low=ci[0,i,j], accuracy_high=ci[1,i,j]))
                for i, (m, b) in enumerate(PAIRS):
                    contrasts.append(dict(**info, seed=seed, method=m, baseline=b, correct=counts[II[i],j],
                         raw_correct=raw[II[i],j], raw_baseline_correct=raw[JJ[i],j],
                         baseline_correct=counts[JJ[i],j], delta_pp=100*(gain[i,j]-loss[i,j])/n,
                         low_pp=pc[0,i,j], high_pp=pc[1,i,j], gain=gain[i,j], loss=loss[i,j],
                         switch=switch[i,j], right_switch=both_right[i,j], wrong_switch=both_wrong[i,j]))
    return summary, contrasts


def main():
    if not __debug__:
        raise RuntimeError("Run without -O to retain archive validation")
    assert g.REPS == 10000 and g.BOOT_SEED == 20261213 and g.SEEDS == SEEDS
    audit = dict(sources={}, script_sha256=g.sha(Path(__file__)), helper_sha256=g.sha(Path(g.__file__)),
                 numpy=np.__version__, seeds=SEEDS, heads=HEADS, shared_recomputed=SHARED, pairs=PAIRS,
                 splits=SIZES, bootstrap_seed=g.BOOT_SEED, replicates=g.REPS,
                 estimation="Chronological first maximum per seed. Mean of seed hits per menu, no voting.",
                 ci="95% percentile resampling of original task groups. Seeds and all menus move together. "
                    "Conditional on the three training runs. No multiplicity adjustment.",
                 units="Accuracy and its limits are fractions. Paired deltas and limits are percentage points.",
                 baseline="WW tree/native use D_tree_C/D_native_C actual reruns. Other panels use frozen "
                          "tree and matched archived native predictions. WW and extra have step gold only.",
                 shortlist="Shared heads use the actual short-menu predictions. Independent heads including "
                           "k_local restrict their fixed full scores. Pooled includes only the four real arms.",
                 balanced="Equal mean of early, middle and late accuracy when all are represented. Joint draws "
                          "recompute each denominator. Redrawn counts rejected draws missing any position. "
                          "All counts in this scope are equivalent counts (weighted rate times n) except "
                          "raw_correct, raw_baseline_correct and sample sizes.",
                 position="WW only, gold retained and at least two choices. Early is first, late is last, "
                          "middle is any interior choice. masprism_exact3 includes only size-three menus.")
    full, short = predictions(audit)
    cases = make_cases(full, short, reference_rows(audit))
    summary, contrasts = evaluate(cases)
    out = JK / "eval"
    out.mkdir(exist_ok=True)
    for name, rows in (("cases", cases), ("summary", summary), ("contrasts", contrasts)):
        path = out / f"{name}.csv"
        with path.open("w", encoding="utf-8-sig", newline="") as f:
            fields = list(dict.fromkeys(k for r in rows for k in r))
            writer = csv.DictWriter(f, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)
        audit[name + "_sha256"] = g.sha(path)
    (out / "audit.json").write_bytes((json.dumps(audit, indent=2) + "\n").encode())
    print("Verified", len(full), "full menus and", len(short), "shared reruns.",
          len(summary), "summary rows and", len(contrasts), "paired contrasts in", out)


if __name__ == "__main__":
    main()
