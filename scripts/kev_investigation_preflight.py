"""Replay the old responsibility prompt with direct choices, and verify the two new policies' action menus."""
from collections import Counter
import json
import sqlite3

from kev_investigation_policy import ARMS, final_request, route_request, run_arm
from kev_recursive_full_run import INPUT, OUT as ARCHIVE, ROOT, complete_state
from kev_recursive_train_run import request_key
from fa_exp.io import read_jsonl, sha256_file, write_json


def main():
    original = {r["trace_id"]: r for r in read_jsonl(ARCHIVE / "results.jsonl")}
    counters = Counter()
    path_changes, prediction_changes = [], []
    store = ARCHIVE / "decisions.sqlite3"
    with sqlite3.connect(store.resolve().as_uri() + "?mode=ro", uri=True) as db:
        cache = {k: json.loads(raw) for k, raw in db.execute("SELECT key, response FROM decisions")}
    for case in read_jsonl(INPUT):
        tid = case["trace_id"]
        state = complete_state(case)
        ref = original[tid]

        def archived_responsibility(req):
            q = req["questions"]["decisive_step"]
            options = list(q["criteria"])
            if req["state"] != state or q["criteria"] != {sid: case["criteria"][sid] for sid in options}:
                raise ValueError(f"Changed full state or option descriptions at {tid}")
            key = request_key(final_request(case, state, options))
            decision = cache[key]
            counters["replay_questions"] += 1
            return dict(choice=decision["choice"], key=key)

        branches, answer, route, _ = run_arm(case, state, "investigate", archived_responsibility)
        paths = [b["path"] for b in branches]
        old = ref["branches"]["dependency"]
        if paths != [b["path"] for b in old]:
            path_changes.append(dict(trace_id=tid, original=[b["path"] for b in old], direct=paths,
                                     old_route=ref["final_routes"]["dependency"], direct_route=route))
        if answer != ref["predictions"]["dependency"]:
            prediction_changes.append(dict(trace_id=tid, original=ref["predictions"]["dependency"], direct=answer))
        for branch in old:
            for turn in branch["rounds"]:
                pivot, options = turn["pivot"], turn["candidates"]
                archived = cache[turn["judgment"]]
                winner = archived["choice"]
                counters["original_routing_comparisons"] += 1
                if winner == pivot:
                    counters["original_selected_current"] += 1
                elif archived["probabilities"][winner] == archived["probabilities"][pivot]:
                    counters["original_selected_equal_scored_neighbor"] += 1
                else:
                    counters["original_strictly_preferred_neighbor"] += 1
                for arm in ARMS:
                    req = route_request(case, state, arm, pivot, options)
                    if req["state"] != state or list(req["questions"]["decisive_step"]["criteria"]) != options:
                        raise ValueError(f"New route changed options or state for {tid}/{arm}/{pivot}")
        counters["cases"] += 1
    if counters["cases"] != len(original) or counters["cases"] != 1181:
        raise ValueError("Preflight did not cover the frozen cohort")
    result = dict(counts=dict(counters), new_native_questions=0, path_changes=path_changes,
                  prediction_changes=prediction_changes, public_sha256=sha256_file(INPUT),
                  archived_results_sha256=sha256_file(ARCHIVE / "results.jsonl"))
    destination = ROOT / "results/kev_investigation_walk_20261128/evaluation/old_v3_direct_control.json"
    write_json(destination, result)
    print(json.dumps(result))


if __name__ == "__main__":
    main()
