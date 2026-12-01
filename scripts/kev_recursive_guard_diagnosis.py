"""Diagnose the all-stationary guard using completed, read-only training predictions."""

import argparse
from collections import Counter
import json
from pathlib import Path
import sqlite3
from statistics import mean, median

from kev_recursive_train_score import ROOT, METHODS, index_rows, load_reference
from fa_exp.io import read_json, sha256_file, write_json


def require(ok, description):
    if not ok:
        raise ValueError(description)


def numeric_summary(values):
    if not values:
        return {"n": 0}
    return dict(n=len(values), minimum=min(values), median=round(median(values), 5),
                mean=round(mean(values), 5), maximum=max(values))


def local_decisions(branch, decisions, gold):
    """Reconstruct each accepted movement and record whether a rejected revisit would return to gold."""
    path = [branch["seed"]]
    moves = []
    cycle_target = None
    stop = "no_eligible_neighbor"
    for index, turn in enumerate(branch["rounds"]):
        pivot = path[-1]
        decision = decisions[turn["judgment"]]
        probs, winner = decision["probabilities"], decision["choice"]
        require(turn["pivot"] == pivot and set(turn["candidates"]) == set(probs)
                and probs[winner] == max(probs.values()), "Local comparison mismatch")
        gap = round(probs[winner] - probs[pivot], 6)
        if gap <= 0 or winner in path:
            stop = "no_strict_improvement" if gap <= 0 else "cycle"
            if stop == "cycle":
                cycle_target = winner
            require(index + 1 == len(branch["rounds"]), "Additional rounds after stop")
            break
        moves.append(dict(pivot=pivot, winner=winner, pivot_gold=pivot in gold, winner_gold=winner in gold,
                          gap=gap, pivot_probability=probs[pivot], winner_probability=probs[winner],
                          candidates=turn["candidates"], evidence=turn["evidence"], key=turn["judgment"]))
        path.append(winner)
    require(path == branch["path"] and stop == branch["stop"], "Path or stop mismatch")
    return dict(seed=path[0], endpoint=path[-1], path=path, moves=moves, stop=stop,
                rejected_revisit=cycle_target, rejected_revisit_was_gold=cycle_target in gold)


def assess(case, record, reference, arm, cache):
    gold = reference["gold"]
    base = record["baseline"]
    require(record["top3"] == case["baseline_ranked"][:3] and base == case["baseline_choice"] == record["top3"][0],
            "Global ranking mismatch")
    branches = [local_decisions(b, cache, gold) for b in record["branches"][arm]]
    require([b["seed"] for b in branches] == record["top3"], "Seeds mismatch")
    endpoints = {b["endpoint"] for b in branches}
    stationary = all(len(b["path"]) == 1 for b in branches)
    key = record["final_judgments"][arm]
    raw = record["predictions"][arm]
    if key is None:
        require(endpoints == {raw}, "Missing endpoint judgment")
        probs = {}
    else:
        judgment = cache[key]
        probs = judgment["probabilities"]
        require(set(probs) == endpoints and raw == judgment["choice"] and probs[raw] == max(probs.values()),
                "Endpoint ranking mismatch")
    pred = base if stationary else raw
    initial = case["baseline_probs"]
    runnerup = max((p for node, p in initial.items() if node != base), default=0)
    good, ok = base in gold, pred in gold
    item = dict(trace_id=case["trace_id"], benchmark=case["benchmark"], framework=case["framework"],
                base_ok=good, final_ok=ok, raw_ok=raw in gold, stationary=stationary,
                pool_hit=bool(set(record["top3"]) & gold), base_p=initial[base],
                base_margin=round(initial[base] - runnerup, 6))
    if not (good and not ok):
        return item
    require(not stationary, "Stationary guard harmed baseline")
    position = {s["step_id"]:i for i, s in enumerate(case["steps"])}
    correct_endpoints = endpoints & gold
    loc = position[pred]
    gold_positions = [position[s] for s in gold]
    row = dict(trace_id=case["trace_id"], benchmark=case["benchmark"], framework=case["framework"],
               top3=record["top3"], baseline=base, final_prediction=pred, gold=sorted(gold),
               raw_choice=raw, endpoint_ids=sorted(endpoints), correct_endpoints=sorted(correct_endpoints),
               direction_from_correct_baseline="earlier" if loc < position[base] else "later",
               direction_relative_to_all_gold=("before_all" if loc < min(gold_positions) else
                                               "after_all" if loc > max(gold_positions) else "between"),
               signed_step_distance_from_baseline=loc - position[base], base_p=item["base_p"], base_margin=item["base_margin"],
               final_request=key, endpoint_probs=probs, branches=branches)
    if correct_endpoints:
        best_correct = max(probs[s] for s in correct_endpoints)
        row.update(endpoint_error="correct_endpoint_available", best_correct_endpoint_p=best_correct,
                   wrong_p=probs[pred], wrong_minus_correct=round(probs[pred] - best_correct, 6))
    else:
        primary = next(b for b in branches if b["seed"] == base)
        exits = [m for m in primary["moves"] if m["pivot_gold"] and not m["winner_gold"]]
        require(exits, "Gold baseline disappeared without an accepted move out of gold")
        row.update(endpoint_error="no_correct_endpoint", baseline_first_gold_exit=exits[0],
                   baseline_final_gold_exit=exits[-1], primary_stop=primary["stop"],
                   primary_would_revisit_gold=primary["rejected_revisit_was_gold"],
                   any_branch_would_revisit_gold=any(b["rejected_revisit_was_gold"] for b in branches))
    item["error"] = row
    return item


def summarize(items):
    errors = [v["error"] for v in items if "error" in v]
    present = [e for e in errors if e["correct_endpoints"]]
    absent = [e for e in errors if not e["correct_endpoints"]]
    correct = [i for i in items if i["base_ok"]]
    kept = [i for i in correct if i["final_ok"]]
    losses = [i for i in correct if not i["final_ok"]]
    def directions(rows, field):
        return dict(Counter(e[field] for e in rows))
    rescued = sum(not i["base_ok"] and i["final_ok"] for i in items)
    return dict(n=len(items), baseline_correct=len(correct), baseline_top3_hit=sum(i["pool_hit"] for i in items),
                guarded_correct=sum(i["final_ok"] for i in items), old_final_correct=sum(i["raw_ok"] for i in items),
                fixed_baseline_errors=rescued, recovered_outside_initial_top3=sum(i["final_ok"] and not i["pool_hit"] for i in items),
                harmed=len(errors), net_change=rescued - len(errors), all_stationary=sum(i["stationary"] for i in items),
                all_stationary_old_was_wrong_base_correct=sum(i["stationary"] and i["base_ok"] and not i["raw_ok"] for i in items),
                all_stationary_old_was_right_base_wrong=sum(i["stationary"] and not i["base_ok"] and i["raw_ok"] for i in items),
                baseline_probabilities={k:numeric_summary([i["base_p"] for i in rows]) for k, rows in
                    [("all_correct_initially",correct),("correct_and_retained",kept),("correct_then_lost",losses)]},
                harmed_baseline_margin=numeric_summary([i["base_margin"] for i in losses]),
                harmed_baseline_p_ge_080=sum(i["base_p"] >= .8 for i in losses),
                harmed_direction=directions(errors,"direction_from_correct_baseline"),
                harmed_position_relative_to_all_gold=directions(errors,"direction_relative_to_all_gold"),
                endpoint_present=dict(n=len(present), median_and_range_gap=numeric_summary([e["wrong_minus_correct"] for e in present]),
                    wrong_winner_probabilities=numeric_summary([e["wrong_p"] for e in present]),
                    gap_eq_zero=sum(e["wrong_minus_correct"] == 0 for e in present),
                    gap_le_005=sum(e["wrong_minus_correct"] <= .05 for e in present),
                    gap_ge_050=sum(e["wrong_minus_correct"] >= .5 for e in present),
                    wrong_probability_ge_080=sum(e["wrong_p"] >= .8 for e in present),
                    direction=directions(present,"direction_from_correct_baseline")),
                endpoint_absent=dict(n=len(absent), baseline_branch_accepted_gold_exit=len(absent),
                    baseline_first_move_exited_gold=sum(e["baseline_first_gold_exit"]["pivot"] == e["baseline"] for e in absent),
                    baseline_first_exit_margin=numeric_summary([e["baseline_first_gold_exit"]["gap"] for e in absent]),
                    baseline_branch_stop=directions(absent,"primary_stop"),
                    baseline_would_revisit_gold=sum(e["primary_would_revisit_gold"] for e in absent),
                    any_branch_would_revisit_gold=sum(e["any_branch_would_revisit_gold"] for e in absent),
                    direction=directions(absent,"direction_from_correct_baseline")))


def diagnose(source):
    run = source / "native"
    replay = read_json(source/"evaluation/replay_audit.json")
    cases = index_rows(source/"public_inputs.jsonl")
    records = index_rows(run/"results.jsonl")
    gold = load_reference(source/"evaluation/train_labels.jsonl")
    require(len(cases) == replay["traces"] == 1181 and set(cases) == records.keys() == gold.keys(), "Incomplete IDs")
    for fname, key in [(source/"public_inputs.jsonl","inputs"),(run/"results.jsonl","predictions"),
                       (source/"evaluation/train_labels.jsonl","gold_manifest")]:
        require(sha256_file(fname) == replay["sha256"][key], f"Source mismatch with verified replay: {fname}")
    db = (run/"decisions.sqlite3").resolve().as_uri() + "?mode=ro"
    with sqlite3.connect(db, uri=True) as conn:
        cache = {k:json.loads(v) for k, v in conn.execute("SELECT key,response FROM decisions")}
    require(len(cache) == replay["unique_cached_successes"], "Incomplete cache")
    out = {"source_hashes":replay["sha256"], "strict_gold":"all positive-weight P3 training targets",
           "rule":"Keep baseline exactly when every branch has no accepted move; otherwise use the previous same-model decision "
                  "among every distinct endpoint, or the sole endpoint. A cycle that attempted a return still counts prior accepted moves.",
           "diagnostic_conventions":"A close result has wrong-winner probability minus the highest correct endpoint probability <=0.05. "
                  "A large margin is >=0.50; a high wrong-winner probability is >=0.80. Values are within one request, not calibrated error risks. "
                  "Direction compares the wrong prediction to the original correct baseline position; the all-gold measure handles multiple accepted labels. "
                  "A rejected revisit that would go back to gold is recorded separately from the accepted movement out of gold.",
           "arms":{}, "errors":{}}
    for arm in METHODS:
        items = [assess(case,records[tid],gold[tid],arm,cache) for tid, case in cases.items()]
        out["arms"][arm] = summarize(items)
        out["errors"][arm] = [i["error"] for i in items if "error" in i]
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", type=Path, default=ROOT/"results/kev_recursive_train_20261127")
    p.add_argument("--output", type=Path, default=ROOT/"results/kev_recursive_train_guard_20261128/evaluation/error_diagnosis.json")
    args = p.parse_args()
    out = diagnose(args.source)
    write_json(args.output,out)
    print(json.dumps(out["arms"],ensure_ascii=False))
