"""Replay the frozen recursive experiment from SQLite, without connecting to a model."""

import argparse
from collections import Counter, defaultdict, deque
import hashlib
import json
import math
from pathlib import Path
import sqlite3

import kev_recursive_train_run as runner
from kev_recursive_train_score import METHODS, ROOT, TRACES, index_rows, load_reference
from fa_exp.io import read_json, read_jsonl, sha256_file, write_json
from fa_exp.prompts.build import Encoder


def require(condition, message):
    if not condition:
        raise ValueError(message)


def logged_calls(case, record, policy):
    position = {s["step_id"]: i for i, s in enumerate(case["steps"])}
    for arm in METHODS:
        branches = record["branches"][arm]
        for branch in branches:
            for step in branch["rounds"]:
                yield arm, "round", step["judgment"], step["evidence"], step["candidates"]
        endpoints = sorted({b["path"][-1] for b in branches}, key=position.__getitem__)
        moved = any(b["seed"] != b["path"][-1] for b in branches)
        key = record["final_judgments"][arm]
        if policy == "keep_initial_if_no_move" and not moved:
            require(key is None and record["predictions"][arm] == case["baseline_ranked"][0],
                    f"No-movement rule violated on {record['id']}/{arm}")
            route = "baseline_no_movement"
        elif len(endpoints) == 1:
            require(key is None and record["predictions"][arm] == endpoints[0],
                    f"Single endpoint mismatch on {record['id']}/{arm}")
            route = "single_endpoint"
        else:
            require(key is not None, f"Missing native endpoint vote on {record['id']}/{arm}")
            yield arm, "final", record["final_judgments"][arm], endpoints, endpoints
            route = "compare_endpoints"
        if policy == "keep_initial_if_no_move":
            require(record["final_routes"][arm] == route, f"Wrong terminal route on {record['id']}/{arm}")


def validate_decision(key, decision, options, count, revision):
    probs = decision["probabilities"]
    require(decision["key"] == key and set(probs) == set(options), f"Cached key/options mismatch {key}")
    require(all(isinstance(p, (float, int)) and math.isfinite(p) and 0 <= p <= 1 for p in probs.values()),
            f"Invalid probability at {key}")
    require(abs(sum(probs.values()) - 1) <= len(options) * 0.000051 + 0.00001, f"Unnormalized probabilities at {key}")
    winner = decision["choice"]
    require(winner in probs and probs[winner] == max(probs.values()), f"Selected class is not a maximum at {key}")
    require(count == decision["tokens"] and decision["model_revision"] == revision,
            f"Token count or model revision mismatch at {key}")


def replay_case(case, record, canonical, decisions, encoder, revision, checked, costs, arm_keys, policy):
    trace_id = case["trace_id"]
    by_id = {s["step_id"]: s for s in canonical["steps"]}
    require(case["task_query"] == canonical["task_query"] and len(case["steps"]) == len(by_id),
            f"Public trace mismatch {trace_id}")
    for packed, original in zip(case["steps"], canonical["steps"], strict=True):
        require(all(packed[k] == original[k] for k in ("step_id", "kind", "agent_id", "content", "candidate")),
                f"Canonical source mismatch {trace_id}/{packed['step_id']}")
    calls = iter(logged_calls(case, record, policy))

    def cached(request):
        slot = next(calls, None)
        require(slot is not None, f"Extra generated request on {trace_id}")
        arm, phase, expected_key, evidence, options = slot
        key = hashlib.sha256(json.dumps(request, ensure_ascii=False, separators=(",", ":")).encode()).hexdigest()
        require(key == expected_key and key in decisions, f"Missing or altered cache key {trace_id}/{key}")
        originals = [by_id[sid] for sid in evidence]
        blocks = [f"{s['step_id']} | Agent {s['agent_id'] or 'environment'} | {s['kind']}\n{s['content']}"
                  for s in originals]
        full_state = "Task:\n" + canonical["task_query"] + "\n\nFailed execution, in chronological order:\n" + "\n\n".join(blocks)
        require(request["state"] == full_state, f"Missing or truncated task/step content in {trace_id}/{key}")
        q = request["questions"]["decisive_step"]
        require(list(q["criteria"]) == options == [s["step_id"] for s in originals if s["candidate"]],
                f"Candidate/order mismatch {trace_id}/{key}")
        decision = decisions[key]
        if phase == "final":
            require(record["predictions"][arm] == decision["choice"], f"Wrong endpoint winner on {trace_id}/{arm}")
        if key not in checked:
            validate_decision(key, decision, options, encoder.count_request(request), revision)
            checked.add(key)
        c = costs[arm]
        c[phase + "_calls"] += 1
        c[phase + "_tokens"] += decision["tokens"]
        c["logical_calls"] += 1
        c["logical_tokens"] += decision["tokens"]
        arm_keys[arm].add(key)
        return decision

    replayed = runner.trace_result(case, cached, policy)
    require(next(calls, None) is None and replayed == record, f"Saved paths/final prediction do not replay for {trace_id}")


def make_example(case, record, ref, arm):
    steps = {s["step_id"]: s for s in case["steps"]}
    relevant = [record["baseline"], *sorted(ref["gold"]), record["predictions"][arm]]
    return dict(trace_id=case["trace_id"], framework=case["framework"], arm=arm, task=case["task_query"][:480],
                initial_top3=record["top3"], accepted_strict_labels=sorted(ref["gold"]), baseline=record["baseline"],
                predicted=record["predictions"][arm], paths=[b["path"] for b in record["branches"][arm]],
                source_previews={sid: {"agent":steps[sid]["agent_id"], "excerpt":steps[sid]["content"][:400]}
                                 for sid in dict.fromkeys(relevant)})


def recovery_distance(case, record, gold, arm):
    """Minimum hops across all seeds, with movement restricted to eligible steps."""
    seeds = record["top3"]
    queue = deque(seeds)
    distance = dict.fromkeys(seeds, 0)
    while queue:
        s = queue.popleft()
        nbrs = (case["dependency_parents"][s] + case["dependency_children"][s]
                if arm == "dependency" else case["temporal_neighbors"][s])
        for target in nbrs:
            if target in case["criteria"] and target not in distance:
                distance[target] = distance[s] + 1
                queue.append(target)
    pred = record["predictions"][arm]
    branches = record["branches"][arm]
    gold_paths = [(i, node) for b in branches for i, node in enumerate(b["path"]) if node in gold]
    first_compared = min(i for b in branches for i, r in enumerate(b["rounds"], 1) if gold.intersection(r["candidates"]))
    return dict(static_min_to_any_gold=min(distance[s] for s in gold if s in distance),
                static_min_to_selected_gold=distance[pred], observed_min_moves_to_any_gold=min(i for i, _ in gold_paths),
                observed_min_moves_to_selected_gold=min(i for i, node in gold_paths if node == pred),
                observed_first_comparison_hop_to_any_gold=first_compared)


def audit(folder):
    run = folder / "native"
    seal = read_json(run / "manifest.json")
    input_path = (run / seal.get("public_input", "../public_inputs.jsonl")).resolve()
    results_path = run / "results.jsonl"
    policy = seal.get("endpoint_policy", "always_compare_endpoints")
    require(policy in runner.POLICIES, f"Unknown endpoint policy: {policy}")
    freeze = read_json(ROOT / "data/splits/p3_formal_v1_freeze.json")
    identity = read_json(ROOT / "results/paper_evidence_ceiling_20261127/run/identity.json")
    require(seal["input_sha256"] == sha256_file(input_path) == read_json(input_path.parent / "public_manifest.json")["public_inputs_sha256"],
            "Public input seal mismatch")
    historical = ("endpoint_policy" not in seal and seal["runner_sha256"] == runner.LEGACY_RUNNER_SHA
                  and seal["rules"] == runner.LEGACY_RULES)
    require((historical or seal["runner_sha256"] == sha256_file(runner.__file__)) and seal["checkpoint"] == identity["checkpoint_identity"],
            "Runner or checkpoint identity mismatch")
    progress = read_json(run / "progress.json")
    cases, records = index_rows(input_path), index_rows(results_path)
    require(set(cases) == set(freeze["splits"]["train"]) == set(records) and len(cases) == 1181,
            f"Incomplete run: {len(records)} saved records for {len(cases)} public cases")
    require(progress["completed"] == progress["total"] == len(cases) and progress["failed"] == 0,
            "Last progress does not confirm completion")
    source = seal.get("cache_source")
    database = (run / source["path"]).resolve() if source else run / "decisions.sqlite3"
    comparison = None
    if source:
        require(source["sha256"] == sha256_file(database) and source["manifest_sha256"] == sha256_file(database.parent / "manifest.json"),
                "Historical decision archive seal mismatch")
        parent_seal = read_json(database.parent / "manifest.json")
        require(parent_seal["input_sha256"] == seal["input_sha256"] and parent_seal["checkpoint"] == seal["checkpoint"],
                "Historical checkpoint or public input mismatch")
        if parent_seal.get("endpoint_policy", "always_compare_endpoints") == "always_compare_endpoints":
            comparison = index_rows(database.parent / "results.jsonl")
            require(comparison.keys() == cases.keys(), "Historical predictions do not cover this run")
    with sqlite3.connect(database.resolve().as_uri() + "?mode=ro", uri=True) as connection:
        decisions = {key:json.loads(blob) for key, blob in connection.execute("SELECT key, response FROM decisions")}
    encoder = Encoder(ROOT / freeze["prompt_config"]["tokenizer_json"])
    checked, seen = set(), set()
    costs, arm_keys = defaultdict(Counter), defaultdict(set)
    for trace in read_jsonl(TRACES):
        tid = trace["trace_id"]
        if tid in cases:
            require(tid not in seen, f"Duplicate canonical source {tid}")
            replay_case(cases[tid], records[tid], trace, decisions, encoder, identity["model_revision"],
                        checked, costs, arm_keys, policy)
            if comparison is not None:
                record, previous = records[tid], comparison[tid]
                require(all(record[k] == previous[k] for k in ("top3", "baseline", "branches")),
                        f"Historical search paths changed for {tid}")
                for arm in METHODS:
                    if any(len(b["path"]) > 1 for b in record["branches"][arm]):
                        require(record["predictions"][arm] == previous["predictions"][arm] and
                                record["final_judgments"][arm] == previous["final_judgments"][arm],
                                f"Changed native endpoint decision despite movement: {tid}/{arm}")
            seen.add(tid)
    require(seen == set(cases), "Missing canonical source")
    if source:
        reuse = read_json(run / "reuse_audit.json")
        require(reuse["status"] == "complete" and reuse["new_model_calls"] == 0 and
                reuse["distinct_verified_requests"] == len(checked) and
                reuse["logical_cache_lookups"] == sum(c["logical_calls"] for c in costs.values()) and
                reuse["results_sha256"] == sha256_file(results_path), "Cache-only replay receipt mismatch")
    else:
        require(checked == decisions.keys(), "Unused or missing cache entries; cannot reconcile all stored requests")
    label_path = input_path.parent / "evaluation/train_labels.jsonl"
    references = load_reference(label_path)
    require(set(references) == seen, "Scoring labels do not cover exactly the reproduced predictions")
    examples = {}
    distances = {}
    for arm in METHODS:
        c = costs[arm]
        distances[arm] = []
        c.update({"unique_keys_if_run_alone":len(arm_keys[arm]),
                  "unique_tokens_if_run_alone":sum(decisions[k]["tokens"] for k in arm_keys[arm])})
        c.update(dict.fromkeys(("two_plus_move_branches", "two_plus_move_traces", "baseline_correct_lost",
                                "lost_with_gold_endpoint", "lost_without_gold_endpoint", "outside_recovered"), 0))
        for tid in sorted(cases):
            ref, record = references[tid], records[tid]
            if "final_routes" in record:
                c["route_" + record["final_routes"][arm]] += 1
            gold = ref["gold"]
            branches = record["branches"][arm]
            n = sum(len(b["path"]) >= 3 for b in branches)
            c["two_plus_move_branches"] += n
            c["two_plus_move_traces"] += bool(n)
            lost = record["baseline"] in gold and record["predictions"][arm] not in gold
            rescued = gold.isdisjoint(record["top3"]) and record["predictions"][arm] in gold
            if lost:
                endpoints = {b["path"][-1] for b in branches}
                c["baseline_correct_lost"] += 1
                c["lost_without_gold_endpoint" if endpoints.isdisjoint(gold) else "lost_with_gold_endpoint"] += 1
            c["outside_recovered"] += rescued
            if rescued:
                distances[arm].append({"trace_id":tid, "selected":record["predictions"][arm],
                                       **recovery_distance(cases[tid], record, gold, arm)})
            kind = "outside_recovery" if rescued else "lost_baseline" if lost else None
            if kind and kind not in examples:
                examples[kind] = make_example(cases[tid], record, ref, arm)
    snapshots = {}
    for name in ("progress_first_two.json", "progress_eight.json"):
        if (run / name).exists():
            snapshot = read_json(run / name)
            snapshots[name] = {k:snapshot[k] for k in ("completed", "calls", "cache_hits", "tokens", "updated")}
    return dict(traces=len(seen), endpoint_policy=policy, historical_search_paths_checked=comparison is not None,
                cached_revisions=sorted({decisions[k]["model_revision"] for k in checked}),
                full_unabridged_local_states_verified=True, endpoint_decisions_replayed=True,
                server_truncation_check="The sealed runner rejects responses with a true truncation flag or mismatching token count. "
                    "Flags and raw HTTP bodies are not stored in SQLite. Each regenerated full request was tokenized and its length matched the cache.",
                unique_cached_successes=len(checked), unique_cached_input_tokens=sum(decisions[k]["tokens"] for k in checked),
                archived_requests_unused=len(decisions)-len(checked), largest_request_tokens=max(decisions[k]["tokens"] for k in checked),
                shared_keys=len(arm_keys["temporal"] & arm_keys["dependency"]),
                last_runner_process={k:progress[k] for k in ("calls","cache_hits","tokens","failed")},
                prior_process_snapshots=snapshots,
                counting="Counts start after the archived global Kev call. A logical call is counted every time a branch or final vote asks for it, "
                         "even if the same request was cached. SQLite counts each successful distinct request once. The progress file counts successful "
                         "uncached calls in its last process; it cannot establish the number of transport retries.",
                arms=dict(costs), examples=examples, sample_selection="First qualifying trace by dependency then temporal arm and sorted ID.",
                recovery_distance_by_arm={arm: {
                    "outside_recovered":len(a),
                    "at_least_two":{k:sum(item[k] >= 2 for item in a) for k in (
                        "static_min_to_any_gold", "static_min_to_selected_gold", "observed_min_moves_to_any_gold",
                        "observed_min_moves_to_selected_gold", "observed_first_comparison_hop_to_any_gold")},
                    "by_trace":a} for arm, a in distances.items()},
                distance_convention="All initial seeds are sources at distance zero. Only eligible candidate nodes can be traversed. "
                    "A neighbor considered at the initial pivot counts as comparison hop 1; a node actually chosen in that round is one move away. "
                    "Observed depth is the minimum over all three branches, independent of their serial scheduling.",
                sha256={"inputs":seal["input_sha256"], "predictions":sha256_file(results_path),
                        "runner":seal["runner_sha256"], "auditing_runner":sha256_file(runner.__file__),
                        "gold_manifest":sha256_file(label_path)})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, default=ROOT / "results/kev_recursive_train_20261127")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    out = args.output or args.folder / "evaluation/replay_audit.json"
    summary = audit(args.folder)
    write_json(out, summary)
    print(json.dumps({k:summary[k] for k in ("traces","unique_cached_successes","arms")}, ensure_ascii=False))
