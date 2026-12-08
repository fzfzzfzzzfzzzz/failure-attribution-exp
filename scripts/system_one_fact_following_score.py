"""Score frozen, paired single-fact edits using the same seven blind outputs at both endpoints."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

import numpy as np

from system_one_partial_prefix_score import ROOT, csv_bytes, frozen, json_bytes, rows, sha


BASE = ROOT / "results/system_one_fact_following_20261203"
SEEDS = (101, 211, 307)
ARMS = ("native", "decision", "candidate")
MATCHUPS = (("candidate", "native"), ("candidate", "decision"), ("decision", "native"))
SLOTS = [("native", None)] + [(m, s) for m in ARMS[1:] for s in SEEDS]
N_BOOT = 10000
BOOT_SEED = 20261203
METRICS = (
    "joint_logp", "new_logp_rises", "old_logp_falls",
    "joint_logit", "new_logit_rises", "old_logit_falls",
    "margin_rises", "margin_tied", "margin_change",
    "original_correct", "edited_correct", "correct_switch", "answer_changed",
    "shift_toward_new", "shift_away_from_old",
    "new_logp_change", "old_logp_change", "new_logit_change", "old_logit_change",
)
STABILITY_METRICS = ("joint_logp", "joint_logit", "margin_rises", "correct_switch", "answer_changed")


def option_id(x):
    if isinstance(x, list):
        if len(x) != 1:
            raise ValueError(f"Expected a unique gold option, got {x!r}")
        return x[0]
    return x


def checked_vector(row, order):
    if row["candidate_ids"] != order:
        raise ValueError(f"Candidate menu changed for {row['opaque_id']}")
    source = row["logits"]
    if isinstance(source, dict):
        if set(source) != set(order):
            raise ValueError("Candidate key mismatch")
        source = [source[k] for k in order]
    z = np.asarray(source, dtype=np.float64)
    if z.shape != (len(order),) or not np.isfinite(z).all():
        raise ValueError("Nonfinite or malformed logits")
    if row["prediction"] != order[int(z.argmax())]:
        raise ValueError("Recorded top choice does not match logits in menu order")
    return z


def pair_score(p, before, after):
    order = [c["id"] for c in p["candidates"]]
    old, new = option_id(p["gold_original"]), option_id(p["gold_edited"])
    if len(set(order)) != len(order) or old == new or p["expected_up"] != [new] or p["expected_down"] != [old]:
        raise ValueError("Invalid directional precommitment")
    z0, z1 = (checked_vector(r, order) for r in (before, after))
    lp0, lp1 = (z - np.logaddexp.reduce(z) for z in (z0, z1))
    dz, dl = z1 - z0, lp1 - lp0
    i, j = (order.index(c) for c in (old, new))
    margin0, margin1 = float(z0[j] - z0[i]), float(z1[j] - z1[i])
    margin_change = margin1 - margin0
    if not np.isclose(margin_change, dl[j] - dl[i], rtol=1e-12, atol=1e-12):
        raise ArithmeticError("Log-odds and logit margin changes do not agree")
    pred0, pred1 = before["prediction"], after["prediction"]
    orig_correct, edit_correct = pred0 == old, pred1 == new
    metrics = dict(
        joint_logp=bool(dl[j] > 0 and dl[i] < 0),
        new_logp_rises=bool(dl[j] > 0), old_logp_falls=bool(dl[i] < 0),
        joint_logit=bool(dz[j] > 0 and dz[i] < 0),
        new_logit_rises=bool(dz[j] > 0), old_logit_falls=bool(dz[i] < 0),
        margin_rises=margin_change > 0, margin_tied=margin_change == 0, margin_change=margin_change,
        original_correct=orig_correct, edited_correct=edit_correct,
        correct_switch=orig_correct and edit_correct, answer_changed=pred1 != pred0,
        shift_toward_new=pred0 != new and pred1 == new, shift_away_from_old=pred0 == old and pred1 != old,
        new_logp_change=float(dl[j]), old_logp_change=float(dl[i]),
        new_logit_change=float(dz[j]), old_logit_change=float(dz[i]),
    )
    candidates = [dict(
        id=c["id"], text=c["text"], expected="up" if k == j else "down" if k == i else "unspecified",
        original_logit=float(z0[k]), edited_logit=float(z1[k]), delta_logit=float(dz[k]),
        original_logp=float(lp0[k]), edited_logp=float(lp1[k]), delta_logp=float(dl[k]),
    ) for k,c in enumerate(p["candidates"])]
    return dict(prediction_original=pred0, prediction_edited=pred1, margin_original=margin0, margin_edited=margin1,
                **metrics, candidates=candidates)


def collect(pairs, preds):
    index = defaultdict(dict)
    for r in preds:
        k = r["opaque_id"]
        method = "decision" if r["method"] == "shared" else r["method"]
        slot = method, r["seed"]
        if slot not in SLOTS or slot in index[k]:
            raise ValueError(f"Unexpected or duplicate prediction {k}, {slot}")
        index[k][slot] = r
    endpoints = {p[f] for p in pairs for f in ("original_id", "edited_id")}
    if set(index) != endpoints or any(set(arms) != set(SLOTS) for arms in index.values()):
        raise ValueError("Incomplete blind predictions or extra endpoints")
    results = []
    seen_pairs = set()
    for p in pairs:
        pair_id = p["original_id"], p["edited_id"]
        unordered = (p["family"], frozenset(pair_id))
        if unordered in seen_pairs or len(unordered[1]) != 2:
            raise ValueError("Repeated / reversed / identical pair")
        seen_pairs.add(unordered)
        group = dict(family=p["family"], panel=p["panel"], dataset=p["dataset"], base_id=p["base_id"], qid=p["qid"],
                     question_id=p["question_id"], original_id=pair_id[0], edited_id=pair_id[1],
                     original_fact=p["original_fact"], replacement_fact=p["replacement_fact"],
                     gold_original=option_id(p["gold_original"]), gold_edited=option_id(p["gold_edited"]),
                     expected_up=p["expected_up"], expected_down=p["expected_down"])
        arms = {}
        for method, seed in SLOTS:
            slot = method, seed
            arms[slot] = pair_score(p, index[pair_id[0]][slot], index[pair_id[1]][slot])
        for (method, seed), a in arms.items():
            native = arms["native", None]
            for c, n in zip(a["candidates"], native["candidates"], strict=True):
                c["excess_delta_logit_vs_native"] = c["delta_logit"] - n["delta_logit"]
                c["excess_delta_logp_vs_native"] = c["delta_logp"] - n["delta_logp"]
            a["excess_margin_change_vs_native"] = a["margin_change"] - native["margin_change"]
            results.append(dict(**group, method=method, seed=seed, **a))
    return results


def group_key(r):
    return r["panel"], r["dataset"], r["base_id"]


def draw_questions(keys):
    # Preserve panel/domain composition even when reporting the combined panel.
    strata = defaultdict(list)
    for i, k in enumerate(keys):
        strata[k[:2]].append(i)
    rng = np.random.default_rng(BOOT_SEED)
    return np.concatenate([rng.choice(ids, size=(N_BOOT, len(ids))) for _,ids in sorted(strata.items())], axis=1)


def interval(estimates):
    finite = estimates[np.isfinite(estimates)]
    if not len(finite):
        return None, None
    return tuple(map(float, np.quantile(finite, [.025, .975])))


def scope_reports(items, family, scope):
    by_question = defaultdict(lambda: defaultdict(list))
    for r in items:
        by_question[group_key(r)][r["method"], r["seed"]].append(r)
    keys = sorted(by_question)
    draws = draw_questions(keys)
    overview, paired, conditional, stable = [], [], [], []
    pair_count = len([r for r in items if r["method"] == "native"])
    meta = dict(family=family, panel=scope, n_base_questions=len(keys), n_edits=pair_count)
    item_matrices = {}
    for method in ARMS:
        seeds = (None,) if method == "native" else SEEDS
        vals = {}
        for seed in seeds:
            vals[seed] = np.array([
                np.mean([[row[f] for f in METRICS] for row in by_question[k][method,seed]], axis=0)
                for k in keys], dtype=np.float64)
            item_matrices[method, seed] = vals[seed]
        avg = np.mean(list(vals.values()), axis=0)
        item_matrices[method, "mean"] = avg
        views = {"within_question_seed_mean": avg}
        if method != "native":
            views.update({str(k): v for k,v in vals.items()})
        for tag, v in views.items():
            base = dict(**meta, method=method, seed=tag)
            sim = v[draws].mean(axis=1)
            for m, field in enumerate(METRICS):
                lo, hi = interval(sim[:,m])
                overview.append(dict(**base, metric=field, mean=float(v[:,m].mean()), ci_low=lo, ci_high=hi))
            eligible = v[:,METRICS.index("original_correct")]
            switch = v[:,METRICS.index("correct_switch")]
            numerator, denominator = switch[draws].sum(axis=1), eligible[draws].sum(axis=1)
            ratio_draws = np.divide(numerator, denominator, out=np.full_like(numerator,np.nan), where=denominator>0)
            lo,hi = interval(ratio_draws)
            conditional.append(dict(**base, weighted_switch_count=float(switch.sum()), weighted_eligible_count=float(eligible.sum()),
                                    conditional_switch_rate=float(switch.sum()/eligible.sum()) if eligible.sum() else None,
                                    ci_low=lo, ci_high=hi, resamples_with_eligible=int((denominator>0).sum())))
        for field in STABILITY_METRICS:
            m = METRICS.index(field)
            cnt = Counter(sum(v[i,m] == 1 for v in vals.values()) for i in range(len(keys)))
            # With multiple edits on one base question a seed passes only if it passes every edit.
            stable.append(dict(**meta, method=method, metric=field, total_seeds=len(seeds),
                               passed_all_seeds=cnt[len(seeds)], passed_no_seeds=cnt[0],
                               passed_majority= sum(n for n_pass,n in cnt.items() if 2*n_pass>len(seeds))))
    for left, right in MATCHUPS:
        for seed in (*SEEDS, "mean"):
            a = item_matrices[left, seed]
            b = item_matrices[right, None if right == "native" else seed]
            delta = a - b
            sim = delta[draws].mean(axis=1)
            tag = "within_question_seed_mean" if seed == "mean" else str(seed)
            for m, field in enumerate(METRICS):
                lo,hi = interval(sim[:,m])
                paired.append(dict(**meta, left=left, right=right, seed=tag, metric=field,
                                    paired_mean_delta=float(delta[:,m].mean()), ci_low=lo, ci_high=hi,
                                    n_positive=int((delta[:,m]>0).sum()), n_zero=int((delta[:,m]==0).sum()),
                                    n_negative=int((delta[:,m]<0).sum())))
    return overview, paired, conditional, stable


def case_table(items):
    grouped = defaultdict(dict)
    for r in items:
        grouped[r["family"], r["original_id"], r["edited_id"]][r["method"], r["seed"]] = r
    cases = []
    for arms in grouped.values():
        n = arms["native",None]
        base = {k:n[k] for k in ("family","panel","dataset","qid","base_id","question_id","original_fact","replacement_fact","gold_original","gold_edited")}
        for method in ARMS:
            seeds = (None,) if method == "native" else SEEDS
            obs = [arms[method,s] for s in seeds]
            base[method+"_original_predictions"] = "/".join(r["prediction_original"] for r in obs)
            base[method+"_edited_predictions"] = "/".join(r["prediction_edited"] for r in obs)
            for field in STABILITY_METRICS:
                base[method+"_"+field+"_seeds"] = sum(r[field] for r in obs)
            base[method+"_mean_margin_change"] = float(np.mean([r["margin_change"] for r in obs]))
        cases.append(base)
    return cases


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pairs",type=Path,default=BASE/"design/pairs.jsonl")
    parser.add_argument("--predictions",type=Path,default=BASE/"online/predictions.jsonl")
    parser.add_argument("--pairs-sha256",required=True)
    parser.add_argument("--predictions-sha256",required=True)
    parser.add_argument("--out",type=Path,default=BASE/"analysis")
    args=parser.parse_args()
    if sha(args.pairs)!=args.pairs_sha256 or sha(args.predictions)!=args.predictions_sha256:
        raise ValueError("Input differs from declared freeze hashes")
    items = collect(rows(args.pairs), rows(args.predictions))
    panels = sorted({r["panel"] for r in items})
    if not items or set(panels)-{"primary","archive"}:
        raise ValueError("Expected development panels")
    counts = defaultdict(set)
    for r in items:
        counts[r["dataset"],r["base_id"]].add(r["panel"])
    if any(len(p)>1 for p in counts.values()):
        raise ValueError("Base question overlaps across panels")
    tables = [[],[],[],[]]
    families = sorted({r["family"] for r in items})
    if set(families)-{"source_fact","explicit_intermediate"}:
        raise ValueError("Unknown fact-edit family")
    for family in families:
        subset = [r for r in items if r["family"]==family]
        scopes = [(p, [r for r in subset if r["panel"]==p]) for p in sorted({r["panel"] for r in subset})]
        scopes.append(("combined",subset))
        for tag, data in scopes:
            for table, extra in zip(tables, scope_reports(data, family, tag), strict=True):
                table.extend(extra)
    args.out.mkdir(exist_ok=True, parents=True)
    outputs = {"scored.jsonl": b"".join(map(json_bytes, items)),
               "cases.csv": csv_bytes(case_table(items))}
    for name, table in zip(("metrics","paired","conditional","stability"), tables, strict=True):
        outputs[name+".csv"] = csv_bytes(table)
    for filename, contents in outputs.items():
        frozen(args.out/filename, contents)
    metadata=dict(pairs_sha256=args.pairs_sha256, predictions_sha256=args.predictions_sha256, scorer_sha256=sha(Path(__file__)),
                  scored_rows=len(items), paired_edits=sum(r["method"]=="native" for r in items), unique_questions=len(counts),
                  seeds=SEEDS, bootstrap_seed=BOOT_SEED, bootstrap_repeats=N_BOOT, resampling="within panel and dataset, base question paired, equal weight per base; average edits and seeds within base",
                  primary_metric="joint_logp: both new gold logP rises and old gold logP falls, strict zero threshold",
                  conditional_estimand="weighted correct switches divided by weighted original-correct; intervals use only replicates with eligible denominator",
                  output_sha256={name:sha(args.out/name) for name in outputs})
    frozen(args.out/"complete.json",json_bytes(metadata))
    print(json.dumps(metadata))


if __name__ == "__main__":
    main()
