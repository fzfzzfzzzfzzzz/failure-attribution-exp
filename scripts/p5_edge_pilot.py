"""Prepare public inputs, run matched native Kev choices, and score offline."""

import argparse
from collections import Counter, defaultdict
from dataclasses import asdict
import json
import math
from pathlib import Path
import time

from p3f_common import OUT, PUBLIC, ROOT, frozen
from fa_exp.eval.score import score_pair
from fa_exp.io import digest, read_json, read_jsonl, sha256_file, write_json
from fa_exp.models.kev import KevSystemOne
from fa_exp.prompts.build import Encoder
from fa_exp.security import install_audit_guard, landlock_read_allowlist, system_read_paths
from p2_common import body_hash, public_actor
from p5_edge import (EDGE_TOKEN_BUDGET, EDGE_WEIGHTS, MAX_EDGE_QUESTIONS, MIN_MARGIN,
                     MIN_PROBABILITY, Link, disputed_edges, enriched_edges, make_edge_request,
                     read_judgments, semantic_scores)
from p5_graph import (STATE_BOUNDARY, Step, dependency_edges, propagation_scores, rank_candidates,
                      symptom_anchor, visible_steps)


TAG = "lr2e-5_s42"
METHODS = ("stock_kev", "p3_kev", "weighted_v1", "enriched_only", "edge_judgment")
DEV_PER_FRAMEWORK = 6
HELDOUT = ("framework_holdout", "ww_locked")
ROOT_FILES = ("p5_edge.py", "p5_edge_pilot.py", "p5_edge_run.py", "p5_graph.py")
GATE_RULE = "strictly higher Step and no lower Joint than P3 Kev and weighted v1 on fixed dev sample"


def sample_dev(audits, triggered):
    frameworks = defaultdict(lambda: defaultdict(list))
    for row in audits:
        frameworks[row["subset"]][row["group_id"]].append(row["trace_id"])
    sample = []
    for subset, groups in sorted(frameworks.items()):
        group_order = sorted(groups, key=lambda group: digest(["p5-edge-v1", subset, group]))
        rows = [sorted(groups[group], key=lambda key: digest(["p5-edge-v1", key])) for group in group_order]
        interleaved = [group[index] for index in range(max(map(len, rows))) for group in rows if index < len(group)]
        if len(interleaved) < DEV_PER_FRAMEWORK:
            raise ValueError(f"insufficient development rows for {subset}")
        # Preserve group-balanced order within each trigger stratum.
        sample.extend(sorted(interleaved, key=lambda trace_id: trace_id not in triggered)[:DEV_PER_FRAMEWORK])
    return sample


def source_hashes():
    return {name: sha256_file(ROOT / "scripts" / name) for name in ROOT_FILES}


def prepare(dest, split, dev_metrics):
    protocol = frozen()
    p3_selection = read_json(OUT / "selection.json")
    v1 = read_json(ROOT / "results/p5_graph_v1/selection.json")
    if digest(protocol) != p3_selection["protocol_hash"] or v1["strength"] != 1.0:
        raise ValueError("unexpected baseline selection")
    if v1["identity"]["source"]["p5_graph.py"] != source_hashes()["p5_graph.py"]:
        raise ValueError("v1 graph source changed")
    if split != "dev":
        if dev_metrics is None:
            raise ValueError("held-out execution requires the development score")
        gate = read_json(dev_metrics)
        if (not gate["heldout_allowed"] or gate["split"] != "dev" or gate["gate_rule"] != GATE_RULE
                or gate["source"] != source_hashes() or gate["p3_protocol_hash"] != digest(protocol)):
            raise ValueError("development score does not authorize this held-out variant")
    audit = list(read_jsonl(OUT / "input_audit.jsonl"))
    if digest(audit) != protocol["input_audit_hash"]:
        raise ValueError("P3 public input audit changed")
    audit = {row["trace_id"]: row for row in audit if row["split"] == split}
    wanted = set(protocol["splits"][split])
    traces = {row["trace_id"]: row["steps"] for row in read_jsonl(ROOT / "data/processed/traces.jsonl")
              if row["trace_id"] in wanted}
    cached = {}
    if split == "dev":
        baseline_path = OUT / "evaluation" / TAG / "dev/predictions.jsonl"
        delivery = read_json(ROOT / read_json(OUT / "local_delivery_receipt.json")["manifest"])
        expected_hash = next(row["sha256"] for row in delivery["files"]
                             if row["path"].replace("\\", "/") == baseline_path.relative_to(ROOT).as_posix())
        if expected_hash != sha256_file(baseline_path):
            raise ValueError("P3 candidate scores differ from the delivered predictions")
        cached = {row["trace_id"]: row for row in read_jsonl(baseline_path)}
    cases, triggered = {}, set()
    for trace_id in protocol["splits"][split]:
        expected = audit[trace_id]
        request = read_json(PUBLIC / split / f"{trace_id}.json")
        if body_hash(request) != expected["request_sha256"] or expected["input_tokens"] > 8192:
            raise ValueError(f"P3 public request changed: {trace_id}")
        headers = [{key: step[key] for key in ("step_id", "agent_id", "kind")} for step in traces[trace_id]]
        steps = visible_steps(request, headers)
        cases[trace_id] = dict(trace_id=trace_id, subset=expected["subset"], group_id=expected["group_id"],
                               request=request, headers=headers, sha256=expected["request_sha256"],
                               input_tokens=expected["input_tokens"], truncated=expected["truncated"])
        if cached:
            raw = cached[trace_id]
            if raw["public_request_sha256"] != expected["request_sha256"]:
                raise ValueError("cached sampling score does not match the audited input")
            links = enriched_edges(steps, dependency_edges(steps))
            scores, paths = propagation_scores(steps, links, symptom_anchor(steps), weighted=True)
            probabilities = raw["response"]["answers"]["decisive_step"]["probabilities"]
            if disputed_edges(expected["candidate_order"], probabilities, scores, paths, links):
                triggered.add(trace_id)
    ids = sample_dev(audit.values(), triggered) if split == "dev" else protocol["splits"][split]
    selected_cases = [cases[trace_id] for trace_id in ids]
    dest.mkdir(parents=True, exist_ok=False)
    plan = dict(split=split, tag=TAG, source=source_hashes(), p3_protocol_hash=digest(protocol),
                checkpoint=p3_selection["checkpoints"][TAG], graph_strength=v1["strength"],
                maximum_edge_questions=MAX_EDGE_QUESTIONS, edge_token_budget=EDGE_TOKEN_BUDGET,
                edge_weights=EDGE_WEIGHTS, min_probability=MIN_PROBABILITY, min_margin=MIN_MARGIN,
                dev_metrics_sha256=sha256_file(dev_metrics) if dev_metrics else None,
                heldout_allowed=split != "dev", gate_rule=GATE_RULE, cases=selected_cases,
                dev_sampling=dict(rule="six per framework, prioritize public edge triggers then hashed task groups",
                                  available_triggers=len(triggered), chosen_triggers=len(triggered.intersection(ids)))
                if split == "dev" else None)
    write_json(dest / "plan.json", plan)
    print(json.dumps(dict(split=split, cases=len(selected_cases),
                          frameworks=dict(Counter(c["subset"] for c in selected_cases)), dev_sampling=plan["dev_sampling"],
                          public_plan_sha256=sha256_file(dest / "plan.json"))))


def verify_response(response, plan, arm):
    identity = response["provenance"]["checkpoint_identity"]
    expected_tag = "zs_unmerged" if arm == "stock" else plan["tag"]
    if identity["tag"] != expected_tag or identity["protocol_hash"] != plan["p3_protocol_hash"]:
        raise ValueError("unexpected native checkpoint")
    if arm != "stock" and any(identity[key] != value for key, value in plan["checkpoint"].items()):
        raise ValueError("P3 checkpoint weights differ from the selected checkpoint")


def smoke_cases(client, encoder, plan):
    fixtures = (
        ("introduced", "Count all three records, including the archived one.",
         "All three records are present. The instructions say to count them all.",
         "I will exclude the archived record from the count."),
        ("propagated", "Count all three records, including the archived one.",
         "Exclude the archived record and report two.", "Following that instruction, I counted two."),
        ("corrected", "Count all three records, including the archived one.",
         "Exclude the archived record and report two.",
         "The task includes archived records. I restored that record and counted three."),
        ("unclear", "Count all three records, including the archived one.",
         "The table is in inventory.csv.", "I opened inventory.csv. The log shows no subsequent action."),
    )
    results = []
    for fixture_id, (_, task, source, target) in enumerate(fixtures, 1):
        steps = [Step("s0001", "Planner", "message", source), Step("s0002", "Worker", "message", target)]
        link = Link("s0001", "s0002", 1.0, ("synthetic",))
        request = make_edge_request(task, steps, [link], encoder)
        start = time.perf_counter_ns()
        response = client.predict(request)
        verify_response(response, plan, "p3")
        decision = read_judgments(request, response, [link])[link.source, link.target]
        results.append(dict(fixture_id=fixture_id, request=request, decision=decision, response=response,
                            latency_ms=(time.perf_counter_ns() - start) / 1e6))
    # Fixture targets are attached only after all four model calls.
    for result, fixture in zip(results, fixtures, strict=True):
        result["expected"] = fixture[0]
    return results


def predict_case(case, client, encoder, plan, arm):
    start = time.perf_counter_ns()
    response = client.predict(case["request"])
    base_ms = (time.perf_counter_ns() - start) / 1e6
    verify_response(response, plan, arm)
    if response["usage"]["input_tokens"] != case["input_tokens"] or body_hash(case["request"]) != case["sha256"]:
        raise ValueError("base model did not receive the audited P3 request")
    answer = response["answers"]["decisive_step"]
    base_step = answer["choice"]
    actors = {step["step_id"]: public_actor(step["agent_id"]) for step in case["headers"]}

    def prediction(step, ms):
        return dict(pred_step_id=step, pred_agent_id=actors[step], valid_output=True, latency_ms=ms)

    raw = dict(trace_id=case["trace_id"], subset=case["subset"], group_id=case["group_id"],
               request_sha256=case["sha256"], response=response)
    if arm == "stock":
        return {**raw, "methods": {"stock_kev": prediction(base_step, base_ms)}}

    start = time.perf_counter_ns()
    steps = visible_steps(case["request"], case["headers"])
    original = dependency_edges(steps)
    anchor = symptom_anchor(steps)
    common_ms = (time.perf_counter_ns() - start) / 1e6
    candidates = sorted(case["request"]["questions"]["decisive_step"]["criteria"], key=lambda s: s != base_step)
    probabilities = answer["probabilities"]
    strength = plan["graph_strength"]
    start = time.perf_counter_ns()
    scores, _ = propagation_scores(steps, original, anchor, weighted=True)
    v1, _ = rank_candidates(candidates, probabilities, scores, strength)
    v1_ms = common_ms + (time.perf_counter_ns() - start) / 1e6

    start = time.perf_counter_ns()
    links = enriched_edges(steps, original)
    scores, paths = propagation_scores(steps, links, anchor, weighted=True)
    enriched, _ = rank_candidates(candidates, probabilities, scores, strength)
    enriched_ms = common_ms + (time.perf_counter_ns() - start) / 1e6
    start = time.perf_counter_ns()
    selected = disputed_edges(candidates, probabilities, scores, paths, links)
    task = case["request"]["state"].split(STATE_BOUNDARY, 1)[0].removeprefix("Task:\n")
    request = make_edge_request(task, steps, selected, encoder)
    edge_response, judgments, edge_call_ms = None, {}, 0.0
    if request:
        call_start = time.perf_counter_ns()
        edge_response = client.predict(request)
        edge_call_ms = (time.perf_counter_ns() - call_start) / 1e6
        verify_response(edge_response, plan, arm)
        judgments = read_judgments(request, edge_response, selected)
    scores, final_paths = semantic_scores(steps, links, anchor, judgments)
    final, _ = rank_candidates(candidates, probabilities, scores, strength)
    final_ms = enriched_ms + (time.perf_counter_ns() - start) / 1e6
    return dict(**raw, methods=dict(p3_kev=prediction(base_step, base_ms), weighted_v1=prediction(v1[0], base_ms + v1_ms),
                                   enriched_only=prediction(enriched[0], base_ms + enriched_ms),
                                   edge_judgment=prediction(final[0], base_ms + final_ms)),
                anchor=anchor, original_edges=len(original), links=[asdict(link) for link in links],
                edges_added=len(links) - len(original), selected_links=[asdict(link) for link in selected],
                edge_request=request, edge_response=edge_response, edge_call_ms=edge_call_ms,
                judgments=[dict(source=key[0], target=key[1], **value) for key, value in judgments.items()],
                final_paths=final_paths)


def run_worker(plan_path, output, arm, port):
    protocol = frozen()
    plan = read_json(plan_path)
    if plan["source"] != source_hashes() or plan["p3_protocol_hash"] != digest(protocol):
        raise ValueError("public plan and running code differ")
    if plan["split"] != "dev" and not plan["heldout_allowed"]:
        raise ValueError("held-out inputs are gated")
    cache = ROOT / ".cache/huggingface"
    encoder = Encoder(ROOT / protocol["prompt_config"]["tokenizer_json"])
    install_audit_guard(ROOT)
    isolation = landlock_read_allowlist(system_read_paths() + [ROOT / "src", ROOT / "scripts", cache,
                                         plan_path, output], required=True)
    client = KevSystemOne(f"http://127.0.0.1:{port}", timeout=90)
    warmup = dict(model="kev-4b", state="The requested total is 3. The worker reported 2.", questions={
        "decisive_step": dict(type="choice", instructions="Select the step that made the mistake.",
                              criteria={"s0001": "Planner asks for 3", "s0002": "Worker reports 2"})})
    warmed = client.predict(warmup)
    verify_response(warmed, plan, arm)
    write_json(output / f"{arm}_warmup.json", dict(response=warmed, isolation=isolation))
    if arm == "p3" and plan["split"] == "dev":
        write_json(output / "edge_smoke.json", smoke_cases(client, encoder, plan))
    with (output / f"{arm}_predictions.jsonl").open("x", encoding="utf-8") as file:
        for index, case in enumerate(plan["cases"], 1):
            row = predict_case(case, client, encoder, plan, arm)
            file.write(json.dumps(row, ensure_ascii=False) + "\n")
            file.flush()
            print(f"{arm} {index}/{len(plan['cases'])} {case['trace_id']}", flush=True)


def percentile(values, frac):
    return sorted(values)[math.ceil(len(values) * frac) - 1]


def score(plan_path, output):
    plan = read_json(plan_path)
    status = read_json(output / "status.json")
    if (status["status"] != "completed_model_calls" or status["own_live_children"]
            or status["plan_sha256"] != sha256_file(plan_path)):
        raise ValueError("score only after both model services have exited and outputs are sealed")
    split = plan["split"]
    ids = [case["trace_id"] for case in plan["cases"]]
    predictions = {arm: list(read_jsonl(output / f"{arm}_predictions.jsonl")) for arm in ("stock", "p3")}
    for arm, rows in predictions.items():
        if ([r["trace_id"] for r in rows] != ids or
                sha256_file(output / f"{arm}_predictions.jsonl") != status["prediction_sha256"][arm]):
            raise ValueError("missing, reordered or altered predictions")
    # Isolated offline process. The only private fields read are the P3 scoring axes.
    labels = {row["trace_id"]: {key: row[key] for key in ("gold_agent_ids", "gold_step_ids")}
              for row in read_jsonl(OUT / "evaluation" / TAG / split / "scored_predictions.jsonl")
              if row["trace_id"] in set(ids)}
    results = {method: [] for method in METHODS}
    with (output / "scored_predictions.jsonl").open("x", encoding="utf-8") as file:
        for stock, p3 in zip(predictions["stock"], predictions["p3"], strict=True):
            trace_id = p3["trace_id"]
            for method, result in {**stock["methods"], **p3["methods"]}.items():
                row = dict(trace_id=trace_id, subset=p3["subset"], method=method, **result, **labels[trace_id],
                           **score_pair(result, labels[trace_id]))
                results[method].append(row)
                file.write(json.dumps(row, ensure_ascii=False) + "\n")
    metrics = {}
    for method, rows in results.items():
        timings = [row["latency_ms"] for row in rows]
        metrics[method] = dict(n=len(rows), **{axis: sum(row[axis + "_correct"] for row in rows) / len(rows)
                                             for axis in ("agent", "step", "joint")},
                               p50_ms=percentile(timings, .50), p95_ms=percentile(timings, .95))
    final = metrics["edge_judgment"]
    comparisons = [metrics["p3_kev"], metrics["weighted_v1"]]
    allowed = split == "dev" and all(final["step"] > row["step"] and final["joint"] >= row["joint"]
                                    for row in comparisons)
    comparisons = {}
    for method in ("p3_kev", "weighted_v1", "enriched_only"):
        comparisons[method] = {axis: dict(
            improved=sum(new[axis + "_correct"] and not old[axis + "_correct"] for old, new in
                         zip(results[method], results["edge_judgment"], strict=True)),
            regressed=sum(old[axis + "_correct"] and not new[axis + "_correct"] for old, new in
                          zip(results[method], results["edge_judgment"], strict=True))) for axis in ("step", "joint")}
    edge_rows = predictions["p3"]
    smoke = read_json(output / "edge_smoke.json") if split == "dev" else []
    summary = dict(split=split, source=plan["source"], p3_protocol_hash=plan["p3_protocol_hash"],
                   traces=len(ids), metrics=metrics, paired=comparisons, gate_rule=GATE_RULE,
                   heldout_allowed=allowed, added_edges=sum(r["edges_added"] for r in edge_rows),
                   edge_requests=sum(bool(r["edge_request"]) for r in edge_rows),
                   edge_questions=sum(len(r["judgments"]) for r in edge_rows),
                   accepted_edges=sum(j["accepted"] for r in edge_rows for j in r["judgments"]),
                   smoke_correct=sum(r["expected"] == r["decision"]["choice"] for r in smoke), smoke_cases=len(smoke))
    write_json(output / "metrics.json", summary)
    print(json.dumps(summary, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("prepare", "worker", "score"))
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--split", choices=("dev", *HELDOUT), default="dev")
    parser.add_argument("--dev-metrics", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--arm", choices=("stock", "p3"))
    parser.add_argument("--port", type=int)
    args = parser.parse_args()
    if args.phase == "prepare":
        prepare(args.bundle, args.split, args.dev_metrics)
    elif args.phase == "worker":
        run_worker(args.bundle / "plan.json", args.output, args.arm, args.port)
    else:
        score(args.bundle / "plan.json", args.output)


if __name__ == "__main__":
    main()
