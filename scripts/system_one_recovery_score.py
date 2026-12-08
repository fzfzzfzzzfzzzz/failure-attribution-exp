"""Score paired public predictions, route from frozen development quantiles, and audit cost."""
import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import io
import json
from pathlib import Path

import numpy as np
from scipy.stats import binomtest
from kev_menu_paired_prepare import read_rows, freeze_rows

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / "results/system_one_recovery_20261202"
SEED = 20261202


def key(row):
    return row["dataset"], row["qid"]


def rank(*items):
    return hashlib.sha256(("route-v1|" + "|".join(items)).encode()).hexdigest()


def write_csv(path, records):
    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(buffer, fieldnames=list(records[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(records)
    contents = buffer.getvalue().encode("utf8")
    if path.exists():
        if path.read_bytes() != contents:
            raise ValueError(f"Different existing file: {path}")
    else:
        with path.open("xb") as stream:
            stream.write(contents)


def stat_ci(delta, domains):
    rng = np.random.default_rng(SEED)
    draws = np.zeros(5000)
    for domain in sorted(set(domains)):
        group = np.array([v for v, d in zip(delta, domains) if d == domain])
        draws += rng.choice(group, size=(len(draws), len(group))).sum(axis=1)
    return np.quantile(draws/len(delta), [.025, .975]).tolist()


def summary(rows, name, dataset, split):
    k = np.array([r["native_correct"] for r in rows])
    b = np.array([r["base_correct"] for r in rows])
    m = np.array([r["correct"] for r in rows])
    delta = m.astype(int) - k.astype(int)
    lo, hi = stat_ci(delta, [r["dataset"] for r in rows])
    fixed, harmed = int(sum(delta == 1)), int(sum(delta == -1))
    def avg(field):
        values = [r[field] for r in rows]
        return float(np.mean(values)) if all(v is not None for v in values) else None
    return dict(split=split, dataset=dataset, method=name, n=len(rows), correct=int(sum(m)),
                accuracy=float(m.mean()), invalid=sum(r["prediction"] is None for r in rows),
                w2c=fixed, w2c_n=int(sum(~k)), c2w=harmed, c2w_n=int(sum(k)),
                rr=int(sum(~k & b & m)), rr_n=int(sum(~k & b)), net=float(delta.mean()),
                ci025=lo, ci975=hi, mcnemar_p=(binomtest(min(fixed,harmed), fixed+harmed).pvalue
                                                if fixed+harmed else 1.),
                agreement_native=float(np.mean([r["prediction"]==r["native_id"] for r in rows])),
                routed=sum(r["routed"] is True for r in rows), mean_requests=avg("requests"),
                mean_serial_steps=avg("serial_steps"), mean_output_tokens=avg("output_tokens"),
                mean_input_tokens=avg("input_tokens"), mean_seconds=avg("seconds"))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--raw", type=Path, nargs="+", required=True, help="Complete per-question result streams")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    panel = {key(r):r for r in read_rows(RUN/"panel.jsonl")}
    arms = defaultdict(dict)
    drops = defaultdict(list)
    for path in args.raw:
        for r in read_rows(path):
            k, name = key(r), r["method"]
            if "|" in k[1] and k[1].rsplit("|",1)[1].startswith("E5_"):
                qid, name = k[1].rsplit("|",1)
                k = (k[0],qid)
            assert k in panel, (path,k)
            options = {c["id"] for c in panel[k]["candidates"]}
            assert r["prediction"] is None or r["prediction"] in options
            if name.startswith("E0_drop_"):
                assert set(r["order"]) == options - {name.removeprefix("E0_drop_")}
                drops[k].append(r)
                continue
            assert k not in arms[name], (k,name)
            arms[name][k] = r
    full = set(panel)
    program = {k for k in panel if k[0]=="RegisterMod10"}
    for name, items in arms.items():
        assert set(items) == (program if name in ("E5_parent","E5_wrong") else full), (name,len(items))
    assert all(n in arms for n in ["E0","E1","E2","E2-CoT","E3","E4","E6"])

    # Routing code has no access to evaluation keys. Fit all thresholds on development features.
    margins = {}
    for k, native in arms["E0"].items():
        p = sorted(native["probabilities"].values(), reverse=True)
        assert abs(sum(p)-1) < 1e-5
        margins[k] = p[0]-p[1]
    thresholds, decisions = [], []
    groups = defaultdict(list)
    for k,v in panel.items():
        groups[k[0],v["split"]].append(k)
    for dataset in sorted({k[0] for k in panel}):
        dev = [margins[k] for k in groups[dataset,"dev"]]
        for budget in (.25,.50,.75):
            threshold = float(np.quantile(dev, budget))
            thresholds.append(dict(dataset=dataset, budget=budget, threshold=threshold, dev_n=len(dev)))
            for split in ("dev","evaluation"):
                keys = groups[dataset,split]
                selected = {k for k in keys if margins[k] <= threshold}
                control = set(sorted(keys, key=lambda k:rank(*k,split,str(budget)))[:len(selected)])
                for method, route in (("margin",selected),("random",control)):
                    name = f"C_{method}_{int(100*budget)}"
                    for k in keys:
                        native, lm = arms["E0"][k], arms["E2"][k]
                        used = k in route
                        pred = (lm["prediction"] if used else None) or native["prediction"]
                        decisions.append(dict(dataset=k[0], qid=k[1], split=split, method=name, margin=margins[k],
                                              threshold=threshold, routed=used, fallback_invalid=used and lm["prediction"] is None,
                                              prediction=pred, native=native["prediction"], fallback=lm["prediction"] if used else None))
                        arms[name][k] = dict(prediction=pred, routed=used, requests=1+int(used),
                            seconds=native["seconds"]+(lm["seconds"] if used else 0),
                            forwards=native["forwards"]+(lm["forwards"] if used else 0),
                            serial_steps=native["serial_steps"]+(lm["forwards"] if used else 0),
                            input_tokens=native["input_tokens"]+(lm["input_tokens"] if used else 0),
                            output_tokens=lm["output_tokens"] if used else 0)
    freeze_rows(args.out/"routing_thresholds.jsonl", thresholds)
    freeze_rows(args.out/"routing_decisions.jsonl", decisions)
    labels = {key(r):set(r["gold"]) for r in read_rows(RUN/"panel_labels.jsonl")}
    assert set(labels)==full
    native = {k:v["prediction"] for k,v in arms["E0"].items()}
    bare = {k:v["prediction"] for k,v in arms["E2"].items()}
    outcomes, stats, behavior, paired = [], [], [], []
    for k,q in panel.items():
        behavior.append(dict(dataset=k[0],qid=k[1],split=q["split"],E0=native[k],E2=bare[k],
            E0_correct=native[k] in labels[k],E2_correct=bare[k] in labels[k],gold=sorted(labels[k]),
            recoverable=native[k] not in labels[k] and bare[k] in labels[k]))
    for name, items in sorted(arms.items()):
        by_group = defaultdict(list)
        for k,r in items.items():
            q, prediction = panel[k],r["prediction"]
            row = dict(dataset=k[0],qid=k[1],split=q["split"],method=name,depth=q.get("depth"),
                       candidates=[c["id"] for c in q["candidates"]], gold=sorted(labels[k]),prediction=prediction,
                       native_id=native[k],native_correct=native[k] in labels[k],base_correct=bare[k] in labels[k],
                       correct=prediction in labels[k], routed=r.get("routed"),seconds=r.get("seconds"),
                       requests=r.get("requests",r.get("api_calls",1)), serial_steps=r.get("serial_steps",r.get("forwards")),
                       input_tokens=r.get("processed_tokens",r.get("input_tokens")), output_tokens=r.get("output_tokens",0))
            by_group[q["split"],k[0]].append(row)
            by_group[q["split"],"ALL"].append(row)
            if "depth" in q:
                by_group[q["split"],"RegisterMod10-depth-"+str(q["depth"])].append(row)
            outcomes.append(row)
        stats.extend(summary(rows,name,d,s) for (s,d),rows in sorted(by_group.items()))
    for left,right in [("E0","E2"),("E1","E2"),("E1","E3"),("E2","E4"),("E3","E4"),
                       ("E2","E2-CoT"),("A1_separate","A1_shared"),("A1_shared","A2_shared"),
                       ("B2_fill1","B2_h1"),("B2_fill2","B2_h2"),("A3_full","A3_early"),
                       ("E5_wrong","E5_parent")]:
        if left not in arms or right not in arms:
            continue
        for split in ("dev","evaluation"):
            keys = [k for k in arms[left] if k in arms[right] and panel[k]["split"]==split]
            delta = [int(arms[right][k]["prediction"] in labels[k])-int(arms[left][k]["prediction"] in labels[k]) for k in keys]
            lo,hi = stat_ci(delta,[k[0] for k in keys])
            paired.append(dict(split=split,left=left,right=right,n=len(keys),fixed=delta.count(1),harmed=delta.count(-1),
                          net=float(np.mean(delta)),ci025=lo,ci975=hi))
    freeze_rows(args.out/"behavior.jsonl", behavior)
    freeze_rows(args.out/"scored.jsonl", outcomes)
    write_csv(args.out/"metrics.csv", stats)
    write_csv(args.out/"paired.csv", paired)
    random_expectation, reliability, robustness = [], [], []
    for (dataset,split),keys in sorted(groups.items()):
        for pct in (25,50,75):
            count = sum(arms[f"C_margin_{pct}"][k]["routed"] for k in keys)
            gain = sum((int((bare[k] or native[k]) in labels[k])-int(native[k] in labels[k])) for k in keys)
            base = sum(native[k] in labels[k] for k in keys)
            random_expectation.append(dict(dataset=dataset,split=split,budget_pct=pct, n=len(keys),routed=count,
                     expected_correct=base+count*gain/len(keys),
                     expected_output_tokens=count*np.mean([arms["E2"][k]["output_tokens"] for k in keys]),
                     oracle_correct=sum(native[k] in labels[k] or bare[k] in labels[k] for k in keys),
                     oracle_calls=sum(native[k] not in labels[k] and bare[k] in labels[k] for k in keys)))
        ordered = sorted(keys,key=lambda k:(-margins[k],k[1]))
        for cover in (.25,.5,.75,1):
            chosen=ordered[:max(1,round(cover*len(ordered)))]
            reliability.append(dict(dataset=dataset,split=split,coverage=cover,retained=len(chosen),
                errors=sum(native[k] not in labels[k] for k in chosen),n=len(keys)))
        for k in keys:
            assert len(drops[k]) == len(panel[k]["candidates"])
            for r in drops[k]:
                removed=r["method"].removeprefix("E0_drop_")
                robustness.append(dict(dataset=dataset,split=split,qid=k[1],removed=removed,
                    removed_gold=removed in labels[k],original_survives=native[k] in r["order"],
                    native=native[k],prediction=r["prediction"],same=r["prediction"]==native[k],
                    native_correct=native[k] in labels[k],correct=r["prediction"] in labels[k]))
    write_csv(args.out/"random_expectation.csv",random_expectation)
    write_csv(args.out/"selective_risk.csv",reliability)
    freeze_rows(args.out/"deletion.jsonl",robustness)
    input_hashes={p.resolve().relative_to(ROOT).as_posix():hashlib.sha256(p.read_bytes()).hexdigest() for p in args.raw}
    freeze_rows(args.out/"score_inputs.json",[dict(raw_sha256=input_hashes, questions=len(panel),methods=len(arms),
                scoring_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())])


if __name__ == "__main__":
    main()
