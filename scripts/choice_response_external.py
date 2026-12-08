"""Paired external harm/rescue contrasts for the frozen selector and one-shot baseline."""
import argparse
from collections import defaultdict
import csv
import hashlib
import json
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
ANALYSIS = ROOT / "results/choice_response_20261201/analysis"
METHODS = ("single", "selected_real")
DELETIONS = ("drop_first", "drop_last", "drop_random", "drop_random_40pct")
CONDITIONS = DELETIONS + ("reverse",)
# Each trace contributes one (i, condition, method) outcome. Eligibility requires
# a gold-preserving deletion leaving >=2 options; the four policies have equal weight.
METRICS = ("harm", "rescue", "common_correct_harm")


def read_predictions(path):
    runs = defaultdict(dict)
    with path.open(encoding="utf-8-sig") as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            if r["split"] != "test" or r["method"] not in METHODS:
                continue
            key = (r["dataset"], r["model"])
            q = runs[key].setdefault(r["qid"], {"group":r["group"], "gold":set(r["gold"]), "conditions":{}})
            if q["group"] != r["group"] or q["gold"] != set(r["gold"]):
                raise ValueError(f"Changed source or label for {key}/{r['qid']}")
            cond = q["conditions"].setdefault(r["condition"], {"pool":tuple(r["pool"])})
            if tuple(r["pool"]) != cond["pool"] or r["prediction"] not in cond["pool"] or not q["gold"] <= set(cond["pool"]):
                raise ValueError(f"Mismatched or non-gold-preserving pool for {key}/{r['qid']}")
            if r["method"] in cond:
                raise ValueError(f"Duplicate prediction for {key}/{r['qid']}/{r['condition']}/{r['method']}")
            cond[r["method"]] = r["prediction"]
            cond[r["method"]+"_underlying"] = r["underlying"]
    if not runs:
        raise ValueError("No held-out selected_real and single predictions")
    for key, questions in runs.items():
        selected = set()
        for q in questions.values():
            full = q["conditions"]["full"]
            expected = {"full", "reverse"}
            if len(full["pool"]) > 2 and set(full["pool"]) - q["gold"]:
                expected.update(DELETIONS)
            if set(q["conditions"]) != expected:
                raise ValueError(f"Missing or unexpected conditions in {key}: {expected ^ set(q['conditions'])}")
            for name, cond in q["conditions"].items():
                if not set(METHODS) <= cond.keys() or cond["single_underlying"] != "single":
                    raise ValueError(f"Missing paired methods in {key}/{name}")
                selected.add(cond["selected_real_underlying"])
                if name == "reverse" and cond["pool"] != full["pool"][::-1]:
                    raise ValueError(f"Invalid reverse order in {key}")
                if name in DELETIONS and not set(cond["pool"]) < set(full["pool"]):
                    raise ValueError(f"Invalid deletion in {key}/{name}")
        if len(selected) != 1:
            raise ValueError(f"Selection changed across questions or conditions in {key}")
    return runs


def counters(questions, conditions):
    # Dimensions: source cluster, condition, method, metric, [numerator, denominator].
    data = {}
    n = 0
    for q in questions.values():
        if conditions[0] not in q["conditions"]:
            continue
        n += 1
        g = q["group"]
        if g not in data:
            data[g] = np.zeros((len(conditions), 2, len(METRICS), 2), dtype=np.int64)
        a = data[g]
        full = q["conditions"]["full"]
        was_right = [full[m] in q["gold"] for m in METHODS]
        both = all(was_right)
        for i, condition in enumerate(conditions):
            cond = q["conditions"][condition]
            for j, method in enumerate(METHODS):
                now = cond[method] in q["gold"]
                pre = was_right[j]
                a[i, j] += [(pre and not now, pre), (not pre and now, not pre), (both and not now, both)]
    return n, np.stack([data[g] for g in sorted(data)])


def average_rates(totals):
    """Equal condition-weighted conditional rates; retain undefined denominators."""
    num = totals[..., 0]
    den = totals[..., 1]
    rates = np.divide(num, den, out=np.full(num.shape, np.nan), where=den>0)
    return rates.mean(axis=-3)


def finite_float(x):
    return float(x) if np.isfinite(x) else None


def compare(questions, conditions, seed, draws):
    n, grouped = counters(questions, conditions)
    cells = grouped.sum(axis=0)
    rates = average_rates(cells)
    contrasts = []
    clusters = len(grouped)
    if clusters >= 2:
        rng = np.random.default_rng(seed)
        for start in range(0, draws, 200):
            # Multiplicities of the same resampled source groups apply to all four
            # conditions and both methods. Relative sample sizes remain question-weighted.
            counts = rng.multinomial(clusters, np.full(clusters, 1/clusters), size=min(200,draws-start))
            sampled = np.tensordot(counts, grouped, axes=(1,0))
            rr = average_rates(sampled)
            contrasts.extend(rr[:,1] - rr[:,0])
    result = dict(questions=n, source_groups=clusters, variants_per_question=len(conditions),
                  question_variant_pairs=n*len(conditions),
                  common_correct_questions=int(cells[0,0,2,1]))
    allcounts = cells.sum(axis=0)
    for i, metric in enumerate(METRICS):
        for j, m in enumerate(METHODS):
            result.update({m+"_"+metric+"_events":int(allcounts[j,i,0]),
                           m+"_"+metric+"_eligible_pairs":int(allcounts[j,i,1]),
                           m+"_"+metric+"_rate":finite_float(rates[j,i])})
        estimate = finite_float(rates[1,i] - rates[0,i])
        dist = np.asarray(contrasts)[:,i] if contrasts else np.array([])
        valid = dist[np.isfinite(dist)]
        lo, hi = np.quantile(valid, [.025,.975]) if len(valid) and estimate is not None else (None,None)
        result.update({metric+"_rate_delta":estimate, metric+"_delta_ci_low":lo,
                       metric+"_delta_ci_high":hi, metric+"_valid_draws":len(valid),
                       metric+"_degenerate_bootstrap":bool(len(valid) and valid.min()==valid.max())})
    return result


def main(args):
    runs = read_predictions(args.predictions)
    if args.bootstrap < 1:
        raise ValueError("At least one bootstrap draw required")
    output = []
    for (ds, model), questions in sorted(runs.items()):
        m = next(iter(questions.values()))["conditions"]["full"]["selected_real_underlying"]
        for label, conditions in [(c,(c,)) for c in CONDITIONS]+[("deletions_equal_weight",DELETIONS)]:
            if not any(conditions[0] in q["conditions"] for q in questions.values()):
                continue
            row = compare(questions, conditions, args.seed, args.bootstrap)
            output.append(dict(dataset=ds, model=model, selected_real=m, condition=label, **row))
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out/"external_paired.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(output[0]))
        writer.writeheader()
        writer.writerows(output)
    with args.predictions.open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    info = dict(predictions_sha256=digest, conditions=CONDITIONS, deletion_weights={k:.25 for k in DELETIONS},
                methods=METHODS, contrast="selected_real minus single, rates in [0,1], differences in [-1,1]",
                denominators="each method's intact correct for harm, intact wrong for rescue; common_correct_harm restricts both to jointly intact-correct questions",
                scope="step gold set on Who&When; test only; order and all gold preserved in source IDs",
                ci="paired percentile 95% cluster bootstrap within dataset/model. Keep all questions, variants and methods of a sampled source together. Exclude draws with undefined conditional denominators and report the number of valid draws. Degenerate empirical intervals do not bound underlying risk.",
                counts="integer events/eligible pairs across variants; aggregate common_correct_questions counts distinct questions",
                bootstrap=args.bootstrap, seed=args.seed)
    (args.out/"external_paired_protocol.json").write_text(json.dumps(info, indent=2)+"\n", encoding="utf8")
    print(f"Wrote {len(output)} condition-level contrasts")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--predictions", type=Path, default=ANALYSIS/"predictions.jsonl")
    p.add_argument("--out", type=Path, default=ANALYSIS)
    p.add_argument("--seed", type=int, default=20261201)
    p.add_argument("--bootstrap", type=int, default=2000)
    main(p.parse_args())
