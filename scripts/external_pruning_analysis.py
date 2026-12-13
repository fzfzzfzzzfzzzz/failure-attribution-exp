"""Paired step-attribution results for frozen literature-derived and matched-K menus."""
import argparse
import csv
from collections import defaultdict
import hashlib
import json
from pathlib import Path

from kev_pruning_score_20261210 import (STAGES, add_interval, bootstrap, index_predictions, require,
                                        rows, score_items, summarize, trace_key, write_csv)


ROOT = Path(__file__).resolve().parents[1]
EXP = ROOT / "results/external_pruning_20261211"
OLD = ROOT / "results/kev_pruning_20261210"
SAMPLE = ROOT / "results/kev_original_8k_deletion/sample.jsonl"
ARMS = {
    "masprism": ("masprism_top3", "masprism_top3_kev_topk", "masprism_top3_random"),
    "triage": ("triage", "triage_kev_topk", "triage_random"),
    "dependency": ("dependency", "topk", "random"),
    "hybrid": ("hybrid", "hybrid_kev_topk", "hybrid_random"),
}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def family_files(family):
    if family == "hybrid":
        folder = ROOT / "results/hybrid_pruning_20261211/hybrid"
        return folder/"panels.jsonl", folder/"kev4/predictions.jsonl"
    if family == "dependency":
        return OLD/"panels.jsonl", OLD/"final-out/predictions.jsonl"
    return EXP/family/"panels.jsonl", EXP/family/"kev4/predictions.jsonl"


def metadata():
    sample = {r["id"]: r for r in rows(SAMPLE)}
    traces = {r["trace_id"]: r for r in rows(ROOT/"data/processed/traces.jsonl") if r["trace_id"] in sample}
    labels = {r["trace_id"]: r["gold_step_ids"] for r in rows(ROOT/"data/private_labels/labels.jsonl")
              if r["trace_id"] in sample}
    require(len(sample) == 134 and set(sample) == set(traces) == set(labels), "Incomplete 8K sample")
    return sample, traces, labels


def load_panels(path, family, sample):
    arms = ARMS[family]
    panels = defaultdict(dict)
    needed = set()
    for r in rows(path):
        if family == "dependency" and r["arm"] == "drop_lowest":
            continue
        key, arm = trace_key(r), r["arm"]
        dataset, qid, model = key
        require(dataset == "Who&When" and model == "Kev-4B", f"Unexpected dataset or model {key}")
        require(arm in arms and arm not in panels[key], f"Unknown or duplicate arm: {key} {arm}")
        anchor = sample[qid]
        full, order = r["original_order"], r["order"]
        require(full == anchor["candidate_ids"] and r["group"] == anchor["group_id"], f"Trace mismatch: {key}")
        require(order == [s for s in full if s in order] and (order or family in {"hybrid", "triage"}),
                f"Invalid shortlist: {key} {arm}")
        panels[key][arm] = r
        needed.add((*key, tuple(full)))
        if len(order) > 1:
            needed.add((*key, tuple(order)))
    require({k[1] for k in panels} == set(sample), f"Incomplete trace set for {family}")
    for key, per_arm in panels.items():
        require(set(per_arm) == set(arms) and len({len(r["order"]) for r in per_arm.values()}) == 1,
                f"Unpaired or unequal K: {family} {key}")
    return panels, needed


def transition(r, before, after):
    x, y = r[before], r[after]
    if x is None and y is None:
        return "无候选"
    if y is None:
        return "对→无候选" if r[before+"_correct"] else "错→无候选"
    a, b = r[before+"_correct"], r[after+"_correct"]
    if a != b:
        return "对→错" if a else "错→对"
    if x != y:
        return "对→另一可接受步骤" if a else "错→另一错项"
    return "维持正确" if a else "维持错误"


def enrich(r, q):
    full = json.loads(r["original_order"])
    order = json.loads(r["order"])
    gold = json.loads(r["gold"])
    actors = {s["step_id"]: s["agent_id"] for s in q["steps"]}
    r.update(subset=q["subset"], question=q["task_query"], excluded=json.dumps([s for s in full if s not in order]),
             all_gold_retained=all(s in order for s in gold), gold_actors=json.dumps([actors[s] for s in gold]),
             a_actor=actors[r["a"]], b_actor=actors.get(r["b"]), c_actor=actors.get(r["c"]))
    for x, y in STAGES:
        r[x+y+"_transition"] = transition(r, x, y)
    if r["a_correct"] and not r["c_correct"]:
        r["ac_reason"] = ("标注仍在，重判改错" if r["gold_retained"] else
                          ("空名单" if not order else "标注已删"))
    elif not r["a_correct"] and r["c_correct"]:
        r["ac_reason"] = "原错答仍可选，主动改对" if r["a_retained"] else "原错答已删，改对"
    else:
        r["ac_reason"] = r["ac_transition"]
    return r


def summarize_subset(data, stratum):
    result = summarize(data)
    result.update(stratum=stratum, empty=sum(r["retained_k"] == 0 for r in data))
    estimate = bootstrap(data)
    for stage in "abc":
        hits = [r[stage+"_correct"] for r in data]
        result[stage+"_incorrect"] = len(data) - sum(hits)
        add_interval(result, stage+"_accuracy", estimate(hits))
    # For original Who&When each trajectory has one accepted step. Restrict the
    # risk denominator to examples on which the event is actually possible.
    def rate(name, eligible, event):
        subset = [r for r in data if eligible(r)]
        values = [event(r) for r in subset]
        result[name+"_n"] = len(values)
        result[name+"_events"] = sum(values)
        result[name+"_groups"] = len({r["group"] for r in subset})
        if not subset:
            interval = (None, None, None)
            method = "no_eligible_traces"
        elif len(set(values)) == 1:
            estimate_pct = float(values[0]) * 100
            if len(values) == result[name+"_groups"]:
                tail = 0.025 ** (1 / len(values))
                interval = (100, 100 * tail, 100) if values[0] else (0, 0, 100 * (1-tail))
                method = "exact_binomial_assuming_independent_tasks"
            else:
                interval = (estimate_pct, None, None)
                method = "boundary_events_interval_omitted_with_repeated_groups"
        else:
            interval = bootstrap(subset)(values)
            method = "paired_task_group_bootstrap"
        add_interval(result, name, interval)
        result[name+"_ci_method"] = method
    rate("retained_gold_harm", lambda r: r["a_correct"] and r["gold_retained"], lambda r: not r["c_correct"])
    rate("voluntary_rescue", lambda r: not r["a_correct"] and r["a_retained"] and r["gold_retained"],
         lambda r: r["c_correct"])
    rate("forced_rescue", lambda r: not r["a_correct"] and not r["a_retained"] and r["gold_retained"],
         lambda r: r["c_correct"])
    rate("mask_correct_rescoring_harm", lambda r: r["b_correct"], lambda r: not r["c_correct"])
    rate("recoverable_mask_error_rescued", lambda r: not r["b_correct"] and r["gold_retained"],
         lambda r: r["c_correct"])
    rate("c_hit_given_gold_retained", lambda r: r["gold_retained"], lambda r: r["c_correct"])
    return result


def matched_contrasts(family, by_arm):
    left = by_arm[ARMS[family][0]]
    output = []
    for control in ARMS[family][1:]:
        right = by_arm[control]
        require([(r["qid"], r["retained_k"]) for r in left] == [(r["qid"], r["retained_k"]) for r in right],
                "Mismatched control case or K")
        result = dict(family=family, rule=left[0]["arm"], control=control, traces=len(left))
        stats = bootstrap(left)
        for field in ("gold_retained", "b_correct", "c_correct"):
            deltas = [int(x[field])-int(y[field]) for x, y in zip(left, right)]
            result[field+"_rule_only"] = deltas.count(1)
            result[field+"_control_only"] = deltas.count(-1)
            add_interval(result, field+"_difference", stats(deltas))
        rerank = [int(x["c_correct"])-int(x["b_correct"])-int(y["c_correct"])+int(y["b_correct"])
                  for x, y in zip(left, right)]
        add_interval(result, "rescoring_difference", stats(rerank))
        output.append(result)
    return output


def audit(family, path, paired, predictions, sample):
    """Check conclusions afresh using source benchmark labels and unmodified native winners."""
    from itertools import groupby
    panel = {(r["qid"], r["arm"]): r for r in rows(path) if r["arm"] in ARMS[family]}
    available = {}
    for r in rows(predictions):
        if r["dataset"] == "Who&When" and r["model"] == "Kev-4B":
            available[r["qid"], tuple(r["order"])] = r
    checked = 0
    for qid, items in groupby(sorted(paired, key=lambda r: r["qid"]), key=lambda r: r["qid"]):
        subset = "Algorithm-Generated" if sample[qid]["subset"] == "algorithm_generated" else "Hand-Crafted"
        original = json.loads((ROOT/"vendor/who_when/Who&When"/subset/(str(int(qid.split("-")[-1]))+".json")).read_bytes())
        gold = f"s{int(original['mistake_step'])+1:04}"
        items = list(items)
        assert len(items) == 3
        for r in items:
            p = panel[qid, r["arm"]]
            full, order = tuple(p["original_order"]), tuple(p["order"])
            base = available[qid, full]
            ranking = sorted(range(len(full)), key=lambda i: -base["logits"][i])
            b = next((full[i] for i in ranking if full[i] in order), None)
            c = available[qid, order]["prediction"] if len(order) > 1 else next(iter(order), None)
            a = base["prediction"]
            assert [a, b, c] == [r["a"], r["b"], r["c"]]
            assert [a == gold, b == gold, c == gold] == [r[k+"_correct"] for k in "abc"]
            assert (gold in order) == r["gold_retained"] and (a in order) == r["a_retained"]
            assert r["question"] == original["question"] and [gold] == json.loads(r["gold"])
            checked += 1
    return dict(rows=checked, all_frozen_traces=len(sample), panels_sha256=sha(path),
                native_predictions_sha256=sha(predictions))


def analyze(family, sample, traces, labels):
    panel_file, pred_file = family_files(family)
    panels, needed = load_panels(panel_file, family, sample)
    preds = index_predictions([pred_file], needed)
    arms = ARMS[family]
    paired = score_items(panels, preds, {("Who&When", k): v for k, v in labels.items()}, arms, (arms[1],))
    by_arm = defaultdict(list)
    for r in paired:
        enrich(r, traces[r["qid"]])
        by_arm[r["arm"]].append(r)
    summaries = []
    for arm in arms:
        data = by_arm[arm]
        strata = dict(all=data, nonempty=[r for r in data if r["retained_k"] > 0],
                      k0=[r for r in data if r["retained_k"] == 0], k1=[r for r in data if r["retained_k"] == 1],
                      k2plus=[r for r in data if r["retained_k"] >= 2],
                      algorithm_generated=[r for r in data if r["subset"] == "algorithm_generated"],
                      handcrafted=[r for r in data if r["subset"] == "handcrafted"])
        if family == "masprism":
            source_info = json.loads((ROOT / "results/pruning_literature_20261211/masprism/summary.json").read_bytes())
            different = {v["qid"] for v in source_info["label_differences"] if v["on_panel"]}
            strata["consistent_source_gold"] = [r for r in data if r["qid"] not in different]
        summaries.extend(summarize_subset(s, name) for name, s in strata.items() if s)
    checked = audit(family, panel_file, paired, pred_file, sample)
    checked["request_keys_needed"] = len(needed)
    return paired, summaries, matched_contrasts(family, by_arm), checked


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--families", choices=list(ARMS), nargs="+", default=["masprism", "triage", "dependency"])
    cli.add_argument("--out", type=Path, default=EXP/"analysis")
    args = cli.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    sample, traces, labels = metadata()
    paired, summary, comparisons, audits = [], [], [], {}
    for f in args.families:
        items, counts, contrasts, audit_result = analyze(f, sample, traces, labels)
        paired.extend(items)
        summary.extend(counts)
        comparisons.extend(contrasts)
        audits[f] = audit_result
    write_csv(args.out/"paired.csv", paired)
    write_csv(args.out/"summary.csv", [r for r in summary if r["stratum"] == "all"])
    write_csv(args.out/"stratified.csv", [r for r in summary if r["stratum"] != "all"])
    write_csv(args.out/"matched_comparisons.csv", comparisons)
    with (args.out/"changed_cases.csv").open("w", encoding="utf-8-sig", newline="") as f:
        fields = ["dataset", "arm", "subset", "qid", "question", "original_k", "retained_k", "order", "excluded",
                  "gold", "gold_retained", "a_retained", "a", "b", "c", "a_actor", "b_actor", "c_actor",
                  "ab_transition", "bc_transition", "ac_transition", "ac_reason"]
        writer = csv.DictWriter(f, fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(r for r in paired if len({r[k+"_correct"] for k in "abc"}) > 1)
    checks = dict(families=audits, scoring="First chronological maximum; empty B/C abstain and count as misses.",
                  draws=10_000, seed=20261210, bootstrap="paired, cluster by original task; conditional "
                  "risk intervals resample groups among eligible traces; pointwise percentile 95%. "
                  "When zero or every eligible trace is an event, the nonparametric bootstrap degenerates. "
                  "Conditional rate intervals then use two-sided exact binomial limits assuming independent "
                  "Bernoulli trials only when every eligible trace belongs to a different group. With repeated "
                  "groups in such a boundary sample the interval is omitted. Degenerate intervals for other "
                  "statistics describe this observed sample and cannot bound population risk.")
    (args.out/"audit.json").write_text(json.dumps(checks, ensure_ascii=False, indent=2)+"\n", encoding="utf8")
    print(json.dumps(audits))


if __name__ == "__main__":
    main()
