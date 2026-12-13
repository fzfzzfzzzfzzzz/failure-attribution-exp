"""Reproduce the frozen Who&When Hybrid comparison from paired KEV scores."""
from collections import Counter
import csv
import hashlib
from itertools import combinations
import json
from pathlib import Path

from external_pruning_analysis import ARMS, EXP, ROOT, SAMPLE, analyze, family_files, metadata, sha
from kev_pruning_panels_20261210 import RANDOM_SEED
from kev_pruning_score_20261210 import bootstrap, require, rows, write_csv


STUDY = ROOT / "results/hybrid_pruning_20261211"
OUT = STUDY / "analysis"
PREVIOUS = ("masprism_top3", "triage", "dependency")
PROTOCOL_HASH = "8a160a0bd25e3014e9121155d7f4807fb3eba48838b4972692385453823f9a4f"


def save_json(path, data):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf8")


def previous_records():
    path = EXP / "analysis/paired.csv"
    with path.open(encoding="utf-8-sig", newline="") as stream:
        for entry in csv.DictReader(stream):
            if entry["arm"] not in PREVIOUS:
                continue
            for key in ("a_correct", "b_correct", "c_correct", "gold_retained"):
                require(entry[key] in {"True", "False"}, "Invalid historical Boolean")
                entry[key] = entry[key] == "True"
            for key in ("original_k", "retained_k"):
                entry[key] = int(entry[key])
            yield entry


def selector_contrasts(records):
    """Compare terminal correctness at each selector's own native menu size."""
    arms = ("hybrid", *PREVIOUS)
    by_arm = {arm: {r["qid"]: r for r in records if r["arm"] == arm} for arm in arms}
    output = []
    for left, right in combinations(arms, 2):
        left_rows, right_rows = by_arm[left], by_arm[right]
        require(len(left_rows) == 134 and left_rows.keys() == right_rows.keys(), "Incomplete selector pair")
        left_items = [left_rows[qid] for qid in sorted(left_rows)]
        right_items = [right_rows[r["qid"]] for r in left_items]
        pairs = list(zip(left_items, right_items, strict=True))
        require(all(x["group"] == y["group"] and x["a"] == y["a"] and x["gold"] == y["gold"]
                    for x, y in pairs), f"Unaligned original trajectories for {left}/{right}")
        hits = Counter((x["c_correct"], y["c_correct"]) for x, y in pairs)
        gains, losses = hits[True, False], hits[False, True]
        delta = [int(x["c_correct"]) - int(y["c_correct"]) for x, y in pairs]
        pct, low, high = bootstrap(left_items)(delta)
        output.append(dict(left=left, right=right, traces=len(pairs),
                           task_groups=len({r["group"] for r in left_items}),
                           same_k_traces=sum(x["retained_k"] == y["retained_k"] for x, y in pairs),
                           left_correct=hits[True, True]+gains, right_correct=hits[True, True]+losses,
                           both_correct=hits[True, True], left_only_correct=gains, right_only_correct=losses,
                           neither_correct=hits[False, False], left_minus_right_pp=pct,
                           ci_low_pp=low, ci_high_pp=high))
    return output


def risks(records):
    result = []
    for arm in dict.fromkeys(r["arm"] for r in records):
        arm_records = [r for r in records if r["arm"] == arm]
        eligible = [r for r in arm_records if r["a_correct"] and r["gold_retained"]]
        for name, sub in (
            ("primary_k2plus", [r for r in eligible if r["retained_k"] >= 2]),
            ("including_singletons", eligible),
            ("strictly_reduced_k2plus", [r for r in eligible if 2 <= r["retained_k"] < r["original_k"]]),
        ):
            require(all(r["a"] == r["b"] and r["b_correct"] for r in sub), "Eligible B disagrees with A")
            harm_ids = [r["qid"] for r in sub if not r["c_correct"]]
            n, events = len(sub), len(harm_ids)
            groups = len({r["group"] for r in sub})
            pct = 100 * events/n if n else None
            low, high = None, None
            if not n:
                method = "no_eligible_traces"
            elif 0 < events < n:
                _, low, high = bootstrap(sub)([int(not r["c_correct"]) for r in sub])
                method = "eligible_task_group_bootstrap"
            elif n == groups:
                tail = .025 ** (1/n)
                low, high = (100*tail, 100) if events else (0, 100*(1-tail))
                method = "exact_binomial_assuming_independent_tasks"
            else:
                method = "boundary_with_repeated_groups_interval_omitted"
            result.append(dict(arm=arm, condition=name, harm_count=events, eligible_traces=n,
                               eligible_groups=groups, rate_pct=pct, ci_low_pct=low, ci_high_pct=high,
                               ci_method=method, harm_ids=json.dumps(harm_ids)))
    return result


def verify_menus(paired, sample):
    panel_path, pred_path = family_files("hybrid")
    raw_preds = list(rows(pred_path))
    preds = {(r["qid"], tuple(r["order"])): r for r in raw_preds}
    require(len(raw_preds) == len(preds), "Duplicate native predictions")
    anchor_seen = set()
    previous = EXP / "triage/kev4/predictions.jsonl"
    for old in rows(previous):
        qid = old["qid"]
        if old["order"] == sample[qid]["candidate_ids"]:
            new = preds[qid, tuple(old["order"])]
            require(all(new[k] == old[k] for k in ("logits", "input_ids_sha256", "prediction")),
                    f"Historical anchor disagreement: {qid}")
            anchor_seen.add(qid)
    require(anchor_seen == set(sample), "Missing historical full-list anchors")
    for row in paired:
        qid, arm = row["qid"], row["arm"]
        full, menu = json.loads(row["original_order"]), json.loads(row["order"])
        k = len(menu)
        salt = f"{RANDOM_SEED}|{qid}|"
        if arm.endswith("_random"):
            expected = sorted(full, key=lambda s: hashlib.sha256((salt+s).encode()).digest())[:k]
            require(set(menu) == set(expected), f"Unmatched random control: {qid}")
        if arm.endswith("_kev_topk"):
            scores = dict(zip(full, preds[qid, tuple(full)]["logits"], strict=True))
            require(set(menu) == set(sorted(full, key=scores.get, reverse=True)[:k]), f"Invalid Top-K: {qid}")
        if k == len(full):
            require(row["a"] == row["b"] == row["c"], f"Full menu changed: {qid}")
        if k < 2:
            require(row["b"] == row["c"] == next(iter(menu), None), f"Forced choice changed: {qid}")
        for stage in "bc":
            require(row[stage] in menu if menu else row[stage] is None, f"Invalid selection: {qid}")
    return dict(identical_historical_anchors=len(anchor_seen), historical_anchor_sha256=sha(previous),
                random_seed=RANDOM_SEED, audited_panel_sha256=sha(panel_path))


def menu_counts(paired):
    output = []
    for arm in ARMS["hybrid"]:
        items = [r for r in paired if r["arm"] == arm]
        counts = Counter(r["retained_k"] for r in items)
        full = sum(r["retained_k"] == r["original_k"] for r in items)
        multiple_reduced = sum(2 <= r["retained_k"] < r["original_k"] for r in items)
        result = dict(arm=arm, traces=len(items), empty=counts[0], singleton=counts[1],
                      full=full, strictly_reduced_multiple=multiple_reduced,
                      k_counts=json.dumps(dict(sorted(counts.items()))))
        require(counts[0]+counts[1]+full+multiple_reduced == len(items), "Menu-size strata do not partition traces")
        output.append(result)
    return output


def verify_selector(paired, sample):
    source = STUDY / "hybrid"
    def records(name):
        path = source / name
        entries = list(rows(path))
        require(len(entries) == len(sample) and {r["qid"] for r in entries} == set(sample),
                f"Missing or duplicate selector rows: {name}")
        return {r["qid"]: r for r in entries}

    inputs = records("selector_inputs.jsonl")
    outputs = records("responses.jsonl")
    menus = records("menus.jsonl")
    all_rows = []
    for row in paired:
        if row["arm"] != "hybrid":
            continue
        qid = row["qid"]
        hand = sample[qid]["subset"] == "handcrafted"
        subset = "Hand-Crafted" if hand else "Algorithm-Generated"
        path = ROOT/"vendor/who_when/Who&When"/subset/(str(int(qid.split("-")[-1]))+".json")
        history = json.loads(path.read_bytes())["history"]
        full = json.loads(row["original_order"])
        owners = {sid: history[int(sid[1:])-1]["role" if hand else "name"] for sid in full}
        agents = list(dict.fromkeys(owners.values()))
        require(owners == inputs[qid]["owners"] and agents == inputs[qid]["eligible_agents"],
                f"Role extraction disagrees for {qid}")
        choice = outputs[qid]["response"]["choices"][0]
        name = (choice["message"]["content"] or "").strip()
        selected = name if choice["finish_reason"] == "stop" and name in agents else None
        expected = [s for s in full if owners[s] == selected]
        require(expected == json.loads(row["order"]) == menus[qid]["order"] and
                selected == menus[qid]["selected_agent"], f"First-stage shortlist disagrees for {qid}")
        gold_agent = owners[json.loads(row["gold"])[0]]
        require((selected == gold_agent) == row["gold_retained"], f"Agent and step coverage disagree for {qid}")
        all_rows.append(dict(qid=qid, selected_agent=selected, gold_agent=gold_agent,
                             selected_agent_matches_gold=selected == gold_agent, reason=menus[qid]["reason"],
                             finish_reason=choice["finish_reason"], eligible_agents=len(agents),
                             gold_agent_candidate_steps=sum(actor == gold_agent for actor in owners.values()),
                             full_menu_correct=row["a_correct"]))
    return all_rows, {name: sha(source/name) for name in
                      ("selector_inputs.jsonl", "responses.jsonl", "menus.jsonl", "protocol.json")}


def cases(paired, traces):
    output = []
    hybrid = [r for r in paired if r["arm"] == "hybrid"]
    used_kinds = set()
    for r in hybrid:
        if r["a_correct"] != r["c_correct"]:
            kind = r["ac_reason"]
        elif r["b_correct"] != r["c_correct"]:
            kind = "终判抵消了筛选的准确性变化"
        else:
            continue
        primary_harm = r["a_correct"] and r["gold_retained"] and r["retained_k"] >= 2 and not r["c_correct"]
        if kind in used_kinds and not primary_harm:
            continue
        used_kinds.add(kind)
        qid = r["qid"]
        chosen = {*json.loads(r["gold"]), r["a"], r["b"], r["c"]} - {None}
        trace = traces[qid]
        steps = [dict(step_id=s["step_id"], agent_id=s["agent_id"], excerpt=s["content"][:650],
                      excerpt_truncated=len(s["content"]) > 650) for s in trace["steps"] if s["step_id"] in chosen]
        subset = "Hand-Crafted" if r["subset"] == "handcrafted" else "Algorithm-Generated"
        original = Path("vendor/who_when/Who&When") / subset / (str(int(qid.split("-")[-1]))+".json")
        output.append(dict(qid=qid, kind=kind, primary_harm=primary_harm, question=r["question"],
                           selected_agent=r["selector_agent"], gold_agent=r["benchmark_gold_agent"],
                           original_k=r["original_k"], retained=json.loads(r["order"]), gold=json.loads(r["gold"]),
                           a=r["a"], b=r["b"], c=r["c"], steps=steps, source=original.as_posix()))
    return output


def main():
    protocol = STUDY / "evaluation_protocol.json"
    require(sha(protocol) == PROTOCOL_HASH, "The frozen analysis protocol changed")
    prespecified = json.loads(protocol.read_bytes())
    require(sha(SAMPLE) == prespecified["sample"]["sha256"], "Changed sample")
    sample, traces, labels = metadata()
    paired, summaries, contrasts, checked = analyze("hybrid", sample, traces, labels)
    require(len(paired) == 402 and len({r["group"] for r in paired}) == 124, "Incorrect data panel")
    checked.update(verify_menus(paired, sample))
    selector, selector_files = verify_selector(paired, sample)
    selector_by_id = {r["qid"]: r for r in selector}
    for r in paired:
        native = selector_by_id[r["qid"]]
        r["selector_agent"] = native["selected_agent"] if r["arm"] == "hybrid" else None
        r["benchmark_gold_agent"] = native["gold_agent"]
        r["removed_k"] = r["original_k"] - r["retained_k"]
        r["candidate_set"] = ("empty" if r["retained_k"] == 0 else "singleton" if r["retained_k"] == 1
                              else "full" if r["retained_k"] == r["original_k"] else "reduced_multiple")
        r["primary_eligible"] = r["a_correct"] and r["gold_retained"] and r["retained_k"] >= 2
        r["primary_harm"] = r["primary_eligible"] and not r["c_correct"]
    prior = list(previous_records())
    for arm in PREVIOUS:
        require({r["qid"] for r in prior if r["arm"] == arm} == set(sample), f"Historical coverage: {arm}")
    rates = risks(paired+prior)
    for r in rates:
        if r["arm"] in ARMS["hybrid"] and r["condition"] == "primary_k2plus":
            subgroup = [x for x in summaries if x["arm"] == r["arm"] and x["stratum"] == "k2plus"]
            require(r["eligible_traces"] == sum(x["retained_gold_harm_n"] for x in subgroup) and
                    r["harm_count"] == sum(x["retained_gold_harm_events"] for x in subgroup), "Primary count mismatch")
    examples = cases(paired, traces)
    checked.update(protocol_sha256=sha(protocol), historical_pairs_sha256=sha(EXP / "analysis/paired.csv"),
                   selector_sha256=selector_files, raw_trace_actor_menus_verified=len(selector),
                   oracle_agent_primary_eligibility_ceiling=sum(r["full_menu_correct"] and
                                                               r["gold_agent_candidate_steps"] >= 2 for r in selector),
                   draws=10000, seed=20261210, same_k_pairs=len(contrasts)*len(sample))
    OUT.mkdir(exist_ok=True, parents=True)
    write_csv(OUT/"paired.csv", paired)
    write_csv(OUT/"summary.csv", [r for r in summaries if r["stratum"] == "all"])
    write_csv(OUT/"stratified.csv", [r for r in summaries if r["stratum"] != "all"])
    write_csv(OUT/"matched_comparisons.csv", contrasts)
    write_csv(OUT/"selector_contrasts.csv", selector_contrasts(paired+prior))
    write_csv(OUT/"primary_and_sensitivity.csv", rates)
    write_csv(OUT/"menu_sizes.csv", menu_counts(paired))
    write_csv(OUT/"selector_audit.csv", selector)
    changed = [r for r in paired if len({r[s+"_correct"] for s in "abc"}) > 1]
    with (OUT/"changed_cases.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(paired[0]))
        writer.writeheader()
        writer.writerows(changed)
    save_json(OUT/"examples.json", examples)
    save_json(OUT/"audit.json", checked)
    print(json.dumps(checked))


if __name__ == "__main__":
    main()
