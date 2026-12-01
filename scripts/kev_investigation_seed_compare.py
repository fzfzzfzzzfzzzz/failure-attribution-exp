"""Compare native actions on identical seed neighborhoods and locate first access to outside-Top3 gold steps."""
from collections import Counter
from itertools import combinations
import json
from pathlib import Path
import sqlite3
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from fa_exp.io import read_jsonl, write_json

FULL = ROOT / "results/kev_recursive_full_context_20261128/native"
RUN = ROOT / "results/kev_investigation_walk_20261128"
PUBLIC = ROOT / "results/kev_recursive_train_20261127"
ARMS = ("dependency", "investigate", "joint")


def indexed(path):
    values = list(read_jsonl(path))
    result = {r["trace_id"]: r for r in values}
    if len(result) != len(values):
        raise ValueError(f"Duplicate trajectory in {path}")
    return result


def native_cache(folder):
    path = (folder / "decisions.sqlite3").resolve()
    with sqlite3.connect(path.as_uri() + "?mode=ro", uri=True) as db:
        return {key: json.loads(value) for key, value in db.execute("SELECT key,response FROM decisions")}


def outside_group(branches, pred, gold):
    offered_at_seed = any(b["rounds"] and set(b["rounds"][0]["candidates"]) & gold for b in branches)
    offered_anywhere = any(set(t["candidates"]) & gold for b in branches for t in b["rounds"])
    arrival = [i for b in branches for i, sid in enumerate(b["path"]) if sid in gold]
    if 0 in arrival:
        raise ValueError("An outside-Top3 trajectory has a gold seed")
    pred_arrival = [i for b in branches for i, sid in enumerate(b["path"]) if sid == pred]
    if not pred_arrival:
        raise ValueError("Final answer was absent from all paths")
    return dict(
        first_offer="first_round" if offered_at_seed else "later_only" if offered_anywhere else "never",
        first_arrival="never" if not arrival else "one_move" if min(arrival) == 1 else "two_or_more_moves",
        correct_final_arrival="final_wrong" if pred not in gold else
                            "one_move" if min(pred_arrival) == 1 else "two_or_more_moves",
    )


def analyze(cases, original, new, golds, caches):
    counts = Counter()
    steps = {arm: Counter() for arm in ARMS}
    pairs = {p: Counter() for p in combinations(ARMS, 2)}
    outside = {arm: {k: Counter() for k in ("first_offer", "first_arrival", "correct_final_arrival")}
               for arm in ARMS}
    for tid, revised in new.items():
        old = original[tid]
        seeds = old["top3"]
        if revised["top3"] != seeds or cases[tid]["baseline_ranked"][:3] != seeds:
            raise ValueError(f"Seed mismatch at {tid}")
        branches = {"dependency": old["branches"]["dependency"], **revised["branches"]}
        predictions = {"dependency": old["predictions"]["dependency"], **revised["predictions"]}
        for arm in ARMS:
            if [b["seed"] for b in branches[arm]] != seeds:
                raise ValueError(f"Branch order mismatch at {tid}/{arm}")
        gold = set(golds[tid]["gold_steps"])
        if not gold.intersection(seeds):
            counts["outside_top3_traces"] += 1
            for arm in ARMS:
                result = outside_group(branches[arm], predictions[arm], gold)
                for metric, outcome in result.items():
                    outside[arm][metric][outcome] += 1
        included = False
        changed_raw, changed_exec, takes_step = set(), set(), set()
        for index, seed in enumerate(seeds):
            counts["all_frozen_seeds"] += 1
            choices, executed = {}, {}
            candidate_set = {seed, *cases[tid]["dependency_parents"][seed], *cases[tid]["dependency_children"][seed]}
            eligible = [s["step_id"] for s in cases[tid]["steps"]
                        if s["step_id"] in candidate_set and s["step_id"] in cases[tid]["criteria"]]
            for arm in ARMS:
                b = branches[arm][index]
                if not b["rounds"]:
                    if len(eligible) != 1:
                        raise ValueError(f"Missing native comparison at {tid}/{arm}/{seed}")
                    continue
                t = b["rounds"][0]
                if t["pivot"] != seed or t["candidates"] != eligible or len(eligible) < 2:
                    raise ValueError(f"Different initial action menu at {tid}/{arm}/{seed}")
                native = caches[arm][t["judgment"]]
                choice = native["choice"]
                if choice not in eligible or set(native["probabilities"]) != set(eligible):
                    raise ValueError(f"Native options mismatch at {tid}/{arm}/{seed}")
                if arm != "dependency" and t["choice"] != choice:
                    raise ValueError(f"Logged action differs from native choice at {tid}/{arm}/{seed}")
                next_step = b["path"][1] if len(b["path"]) > 1 else seed
                expected_action = choice
                if arm == "dependency" and native["probabilities"][choice] <= native["probabilities"][seed]:
                    expected_action = seed
                if next_step != expected_action:
                    raise ValueError(f"Logged first hop differs from policy at {tid}/{arm}/{seed}")
                choices[arm] = choice
                executed[arm] = next_step
                steps[arm]["native_stop" if choice == seed else "native_move"] += 1
                steps[arm]["executed_stop" if next_step == seed else "executed_move"] += 1
                if next_step != seed:
                    takes_step.add(arm)
            if len(eligible) == 1:
                counts["isolated_seeds"] += 1
                continue
            if len(choices) != len(ARMS):
                raise ValueError(f"Arms covered different queried seeds at {tid}/{seed}")
            included = True
            counts["queried_seeds"] += 1
            if len(set(choices.values())) == 1:
                counts["all_three_native_choices_agree"] += 1
            for (left, right), p in pairs.items():
                a, b = choices[left], choices[right]
                p["native_same" if a == b else "native_different"] += 1
                if a != b:
                    changed_raw.add((left, right))
                if a == seed:
                    p["both_stop" if b == seed else "left_stop_right_move"] += 1
                elif b == seed:
                    p["left_move_right_stop"] += 1
                else:
                    p["both_move_same_target" if a == b else "both_move_different_targets"] += 1
                if executed[left] != executed[right]:
                    p["executed_first_hop_different"] += 1
                    changed_exec.add((left, right))
        counts["total_traces"] += 1
        counts["traces_with_comparable_seeds"] += int(included)
        for arm in takes_step:
            steps[arm]["traces_moving_from_at_least_one_seed"] += 1
        for p in changed_raw:
            pairs[p]["traces_with_any_native_difference"] += 1
        for p in changed_exec:
            pairs[p]["traces_with_any_first_hop_difference"] += 1
    return dict(population=dict(counts), per_arm=steps,
                pairwise={"_vs_".join(p): v for p, v in pairs.items()},
                outside_top3_breakdown=outside)


def main():
    original = indexed(FULL / "results.jsonl")
    new = indexed(RUN / "native/results.jsonl")
    cases = indexed(PUBLIC / "public_inputs.jsonl")
    golds = indexed(PUBLIC / "evaluation/train_labels.jsonl")
    if len(cases) != 1181 or not new.keys() == original.keys() == cases.keys() == golds.keys():
        raise ValueError("Incomplete corpus")
    old_cache = native_cache(FULL)
    new_cache = native_cache(RUN / "native")
    result = analyze(cases, original, new, golds,
                     {"dependency": old_cache, "investigate": new_cache, "joint": new_cache})
    write_json(RUN / "evaluation/seed_comparison.json", result)
    print(json.dumps(result))


if __name__ == "__main__":
    main()
