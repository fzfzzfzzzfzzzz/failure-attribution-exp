"""Score frozen per-step residuals against experiment D after all inference is complete.

Each input line has qid, step and additive r, control, visible_only. Missing steps
have a zero residual for every arm. Run with Python 3.11+ and NumPy.
"""
import argparse
import csv
import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
D = HERE.parents[1] / "results/pruning_abcd_20261213/D"
ARMS = ("full", "hybrid", "masprism_top3", "triage", "dependency")
RESIDUALS = {"ours": "r", "control": "control", "visible_only": "visible_only"}
METHODS = ("native_C", "tree_C", "tree_B", *RESIDUALS, "earliest")
SEED = 20261213
REPEATS = 10_000


def read_jsonl(path, expected_hash=None):
    raw = path.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    if expected_hash is not None and digest != expected_hash:
        raise ValueError(f"Archive hash mismatch: {path}")
    return [json.loads(line) for line in raw.decode("utf-8-sig").splitlines()], digest


def load_archive():
    freeze = json.loads((D / "freeze.json").read_bytes())
    requests, _ = read_jsonl(D / "inputs.jsonl", freeze["inputs_sha256"])
    labels, _ = read_jsonl(D / "labels.jsonl", freeze["labels_sha256"])
    views, hashes = {}, {}
    parts = sorted((D / "gpu").glob("shard??.jsonl"))
    for i, path in enumerate(parts):
        meta = json.loads(path.with_suffix(".json").read_bytes())
        ident = meta["identity"]
        assert ident["inputs"] == freeze["inputs_sha256"]
        assert ident["index"] == i and ident["shards"] == len(parts)
        rows, hashes[path.name] = read_jsonl(path, meta["sha256"])
        assert len(rows) == meta["rows"] == ident["n"]
        for row in rows:
            assert row["qid"] not in views
            views[row["qid"]] = row["views"]
    assert len(views) == len(requests) == len(labels) == freeze["n"] == 134
    assert len({r["group"] for r in labels}) == freeze["groups"] == 124
    assert set(views) == {r["qid"] for r in labels}
    for x, y in zip(requests, labels, strict=True):
        assert x["qid"] == y["qid"] and y["gold"] in x["menu"]
        assert set(views[x["qid"]]) == set(ARMS)
        for arm, keep in {"full": list(x["menu"]), **x["short"]}.items():
            view = views[x["qid"]][arm]
            assert view["order"] == keep == [k for k in x["menu"] if k in keep]
            for m in ("native", "tree"):
                logits = dict(zip(keep, view[m]["logits"], strict=True))
                assert all(map(math.isfinite, logits.values()))
                assert max(keep, key=logits.get) == view[m]["choice"]
    return labels, views, dict(inputs=freeze["inputs_sha256"], labels=freeze["labels_sha256"], **hashes)


def load_residuals(path, views, expected_count):
    rows, digest = read_jsonl(path)
    if not rows or (expected_count is not None and expected_count != len(rows)):
        raise ValueError(f"{path}: got {len(rows)} residuals, expected {expected_count or 'a nonempty file'}")
    residuals = defaultdict(dict)
    for n, row in enumerate(rows, 1):
        qid, step = row["qid"], row["step"]
        if (qid not in views or step not in views[qid]["full"]["order"]
                or step in residuals[qid]):
            raise ValueError(f"Line {n}: unknown or duplicate candidate {qid}/{step}")
        if any(type(row[f]) not in (int, float) or not math.isfinite(row[f]) for f in RESIDUALS.values()):
            raise ValueError(f"Line {n}: nonnumeric or non-finite residual")
        residuals[qid][step] = row
    return residuals, digest


def score(labels, views, residuals):
    for y in labels:
        qid, gold = y["qid"], y["gold"]
        full = views[qid]["full"]
        order = full["order"]
        checked = residuals.get(qid, {})
        base = dict(zip(order, full["tree"]["logits"], strict=True))
        native = dict(zip(order, full["native"]["logits"], strict=True))
        # Compute once on the full list. Ties always resolve by original step number.
        assert order == sorted(order, key=lambda k: int(k[1:]))
        fixed = {"tree_B": base}
        for name, field in RESIDUALS.items():
            fixed[name] = {k: base[k] + checked.get(k, {}).get(field, 0.) for k in order}
        for arm in ARMS:
            view = views[qid][arm]
            keep = view["order"]
            choices = {name: max(keep, key=z.get) for name, z in fixed.items()}
            for name, z in fixed.items():
                top = max(order, key=z.get)
                if top in keep:
                    assert top == choices[name]
            native_b = max(keep, key=native.get)
            if arm != "full":
                assert y["historical"][arm] == [full["native"]["choice"], native_b, view["native"]["choice"]]
            active = [k for k in keep if k in checked]
            yield dict(arm=arm, qid=qid, group=y["group"], gold=gold,
                       order=" ".join(keep), full_k=len(order), k=len(keep),
                       opportunity=int(1 < len(keep) < len(order)), gold_retained=int(gold in keep),
                       checked_full=len(checked), checked_k=len(active), checked_steps=" ".join(active),
                       gold_checked=int(gold in active), native_B=native_b,
                       native_C=view["native"]["choice"], tree_C=view["tree"]["choice"],
                       **choices, earliest=keep[0])


def split_cases(cases, arm):
    rows = [r for r in cases if r["arm"] == arm]
    yield "all", rows
    if arm != "full":
        yield "shorter_multi", [r for r in rows if r["opportunity"]]
    yield "gold_retained", [r for r in rows if r["gold_retained"]]
    yield "any_checked", [r for r in rows if r["checked_k"]]
    yield "none_checked", [r for r in rows if not r["checked_k"]]
    yield "gold_checked", [r for r in rows if r["gold_checked"]]
    yield "gold_retained_unchecked", [r for r in rows if r["gold_retained"] and not r["gold_checked"]]


def summarize(cases):
    summaries, contrasts, coverage = [], [], []
    for arm in ARMS:
        for scope, rows in split_cases(cases, arm):
            if not rows:
                continue
            groups = defaultdict(list)
            for i, r in enumerate(rows):
                groups[r["group"]].append(i)
            key = dict(arm=arm, scope=scope, n=len(rows), groups=len(groups))
            coverage.append(dict(**key, opportunities=sum(r["opportunity"] for r in rows),
                                 kept_steps=sum(r["k"] for r in rows),
                                 checked_steps=sum(r["checked_k"] for r in rows),
                                 any_checked=sum(r["checked_k"] > 0 for r in rows),
                                 gold_retained=sum(r["gold_retained"] for r in rows),
                                 gold_checked=sum(r["gold_checked"] for r in rows)))
            # Resample task groups as blocks, then compute the paired trace accuracy difference.
            # Identical cluster draws across methods within each scope, matching D.
            sizes = np.array([len(indices) for indices in groups.values()])
            draws = np.random.default_rng(SEED).integers(len(groups), size=(REPEATS, len(groups)))
            denom = sizes[draws].sum(axis=1)
            correct = {m: np.array([int(r[m] == r["gold"]) for r in rows]) for m in METHODS}
            for m in METHODS:
                n_correct = int(correct[m].sum())
                summaries.append(dict(**key, method=m, correct=n_correct, accuracy=n_correct / len(rows)))
                if m == "ours":
                    continue
                delta = correct["ours"] - correct[m]
                gain, loss = int(sum(delta == 1)), int(sum(delta == -1))
                switch = sum(r[m] != r["ours"] for r in rows)
                totals = np.array([delta[indices].sum() for indices in groups.values()])
                ci = np.quantile(100 * totals[draws].sum(axis=1) / denom, [.025, .975])
                contrasts.append(dict(**key, baseline=m, baseline_correct=n_correct,
                                      ours_correct=int(correct["ours"].sum()), switch=switch,
                                      gain=gain, loss=loss, wrong_switch=switch-gain-loss,
                                      delta_pp=100 * (gain-loss) / len(rows), low_pp=ci[0], high_pp=ci[1]))
    return summaries, contrasts, coverage


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=HERE / "run/residuals.jsonl")
    parser.add_argument("--out", "--output", type=Path, help="Defaults to the input's directory")
    parser.add_argument("--expected-count", type=int, help="Check coverage against the frozen query plan")
    args = parser.parse_args()
    if not args.input.is_file():
        parser.error(f"Missing residuals: {args.input}")
    output = (args.out or args.input.parent).resolve()
    if output == D or D in output.parents:
        parser.error("Results cannot overwrite the D archive")
    labels, views, hashes = load_archive()
    residuals, digest = load_residuals(args.input, views, args.expected_count)
    cases = list(score(labels, views, residuals))
    assert len(cases) == 670 and sum(r["opportunity"] for r in cases) == 489
    summaries, contrasts, coverage = summarize(cases)
    output.mkdir(parents=True, exist_ok=True)
    for name, table in [("cases", cases), ("summary", summaries), ("contrasts", contrasts), ("coverage", coverage)]:
        with (output / f"{name}.csv").open("w", encoding="utf-8-sig", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(table[0]))
            writer.writeheader()
            writer.writerows(table)
    manifest = dict(residuals_sha256=digest, archive_sha256=hashes,
                    script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                    residual_count=sum(map(len, residuals.values())), checked_traces=len(residuals),
                    expected_count=args.expected_count, seed=SEED, replicates=REPEATS, numpy=np.__version__,
                    traces=len(labels), groups=len({r["group"] for r in labels}), coefficient=1,
                    contrast="ours minus baseline, paired task-cluster percentile interval in percentage points",
                    missing_step="zero residual", tie_rule="earliest original step")
    (output / "evaluation.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print("arm", *METHODS)
    for arm in ARMS:
        print(arm, *(r["correct"] for r in summaries if r["arm"] == arm and r["scope"] == "all"))


if __name__ == "__main__":
    main()
