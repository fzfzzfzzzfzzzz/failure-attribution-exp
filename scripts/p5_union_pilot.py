"""Test graph candidate coverage and confidence-gated Kev review."""

import argparse
from collections import Counter
import csv
import json
from pathlib import Path
import time

from p3f_common import OUT, PUBLIC, ROOT, frozen
from fa_exp.eval.score import score_pair
from fa_exp.io import digest, read_json, read_jsonl, sha256_file, write_json, write_jsonl
from fa_exp.models.kev import KevSystemOne
from fa_exp.prompts.build import Encoder
from fa_exp.security import install_audit_guard, landlock_read_allowlist, system_read_paths
from p2_common import body_hash, public_actor
from p5_edge_pilot import TAG, percentile, verify_response
from p5_graph import STATE_BOUNDARY, dependency_edges, propagation_scores, rank_candidates, symptom_anchor, visible_steps
from p5_raw_edges import load_public_logs, raw_graph


PRIOR = ROOT / "results/p5_pair_v1"
HELDOUT = ("framework_holdout", "ww_locked")
METHODS = ("p3_kev", "weighted_v1", "raw_graph", "topk_review", "union_review")
TOP_K, GRAPH_K, BUDGET = 3, 2, 4096
PROTECT, SWITCH, MARGIN = .70, .55, .15
GATE = "union review Step strictly higher and Joint not lower than P3 Kev and both graph baselines"
CONCRETE = frozenset({"recorded_call_reply", "recorded_message_reply", "routing_reply", "round_dispatch",
                      "stage_handoff", "explicit_step_reply", "addressed_reply", "exact_code_reuse",
                      "artifact_write_read", "observed_artifact_reference"})


def source_hashes():
    names = ("p5_union_pilot.py", "p5_raw_edges.py", "p5_edge.py", "p5_edge_pilot.py", "p5_graph.py")
    return {name: sha256_file(ROOT / "scripts" / name) for name in names}


def prepare(output, split, dev_metrics):
    protocol = frozen()
    protocol_hash = digest(protocol)
    previous_path = PRIOR / "dev_inputs/plan.json"
    previous = read_json(previous_path)
    status = read_json(PRIOR / "dev_run/status.json")
    if (status["status"] != "completed_model_calls" or status["plan_sha256"] != sha256_file(previous_path)
            or previous["p3_protocol_hash"] != protocol_hash or previous["tag"] != TAG):
        raise ValueError("previous development inputs or checkpoint differ")
    if any(previous["source"].get(name) != sha for name, sha in source_hashes().items() if name != "p5_union_pilot.py"):
        raise ValueError("previous graph implementation differs")
    if split == "dev":
        cases = previous["cases"]
    else:
        if dev_metrics is None:
            raise ValueError("held-out preparation needs development results")
        gate = read_json(dev_metrics)
        if (not gate["heldout_allowed"] or gate["split"] != "dev" or gate["gate_rule"] != GATE
                or gate["p3_protocol_hash"] != protocol_hash or gate["source"] != source_hashes()):
            raise ValueError("development results did not authorize held-out execution")
        audit = list(read_jsonl(OUT / "input_audit.jsonl"))
        if digest(audit) != protocol["input_audit_hash"]:
            raise ValueError("P3 public input audit changed")
        audits = {row["trace_id"]: row for row in audit if row["split"] == split}
        wanted = set(protocol["splits"][split])
        canonical = {row["trace_id"]: row["steps"] for row in read_jsonl(ROOT / "data/processed/traces.jsonl")
                     if row["trace_id"] in wanted}
        cases = []
        for trace_id in protocol["splits"][split]:
            row = audits[trace_id]
            req = read_json(PUBLIC / split / f"{trace_id}.json")
            if body_hash(req) != row["request_sha256"] or row["input_tokens"] > 8192:
                raise ValueError(f"P3 request changed: {trace_id}")
            headers = [{key: step[key] for key in ("step_id", "agent_id", "kind")} for step in canonical[trace_id]]
            cases.append(dict(trace_id=trace_id, subset=row["subset"], group_id=row["group_id"], request=req,
                              headers=headers, sha256=row["request_sha256"], input_tokens=row["input_tokens"],
                              truncated=row["truncated"]))
        load_public_logs(ROOT, cases, canonical)
    output.mkdir(parents=True, exist_ok=False)
    plan = dict(split=split, tag=TAG, p3_protocol_hash=protocol_hash, checkpoint=previous["checkpoint"],
                source=source_hashes(), graph_strength=previous["graph_strength"], gate_rule=GATE,
                top_k=TOP_K, graph_k=GRAPH_K, protect_probability=PROTECT, switch_probability=SWITCH,
                switch_margin=MARGIN, budget=BUDGET, concrete_evidence=sorted(CONCRETE),
                heldout_allowed=split != "dev", dev_metrics_sha256=sha256_file(dev_metrics) if dev_metrics else None,
                cases=cases)
    write_json(output / "plan.json", plan)
    print(json.dumps(dict(n=len(cases), split=split, plan_sha256=sha256_file(output / "plan.json"))))


def supported_paths(candidates, links, paths, anchor):
    edge_map = {(edge.source, edge.target): edge for edge in links}
    supported = {}
    for candidate in candidates:
        current = candidate
        path = []
        while current in paths:
            successor = paths[current]
            edge = edge_map[current, successor]
            path.append(edge)
            current = successor
        if current == anchor and any(CONCRETE.intersection(edge.evidence) for edge in path):
            supported[candidate] = path
    return supported


def candidate_pools(candidates, probabilities, scores, supported, base):
    kev_order, _ = rank_candidates(candidates, probabilities, {}, 0)
    topk = kev_order[:TOP_K]
    graph_order = sorted((step for step in supported if step not in topk),
                         key=lambda step: (-scores[step], -probabilities[step], step))
    union = topk + graph_order[:GRAPH_K]
    if probabilities[base] >= PROTECT:
        route = "protected"
    elif not any(step in supported for step in union if step != base):
        route = "no_concrete_challenger"
    else:
        route = "review"
    pools = dict(kev_top1=[base], kev_top3=topk, graph_additions=graph_order[:GRAPH_K], union=union,
                 kev_same_size=kev_order[:len(union)], effective_union=union if route == "review" else [base])
    return pools, route


def review_context(task, steps, anchor, union, supported, encoder):
    selected = set(union) | {anchor}
    evidence = []
    intermediate = []
    for step in union:
        path = supported.get(step, [])
        if not path:
            continue
        # Show the strongest concrete link even when it lies beyond the first hop.
        concrete = next(edge for edge in path if CONCRETE.intersection(edge.evidence))
        for node in (concrete.source, concrete.target):
            if node not in selected and node not in intermediate:
                intermediate.append(node)
        for edge in (path[0], concrete):
            line = f"{edge.source} -> {edge.target}: {', '.join(kind.replace('_', ' ') for kind in edge.evidence)}"
            if line not in evidence:
                evidence.append(line)
    excerpt_nodes = selected | set(intermediate[:2])
    def clip(text, cap):
        ids = encoder.ids(text)
        if len(ids) <= cap:
            return text
        return encoder.text(ids[:cap//2]) + "\n[excerpt]\n" + encoder.text(ids[-cap//2:])

    state = ["Task:\n" + clip(task, 384), "Observed excerpts in execution order:"]
    state.extend(f"{step.id} | Agent {step.actor}\n{clip(step.text, 420 if step.id in selected else 180)}"
                 for step in steps if step.id in excerpt_nodes)
    state.append("Inferred producer-to-consumer dependencies. These indicate evidence flow, not which step made an error.\n"
                 + "\n".join(evidence))
    return "\n\n".join(state)


def review_request(state, pool, steps, encoder):
    criteria = {step.id: f"Step by {step.actor}" for step in steps if step.id in pool}
    req = dict(model="kev-4b", state=state, questions={"decisive_step": dict(type="choice", criteria=criteria,
        instructions="Select the earliest decisive error among the listed candidates. Choose the step whose correction "
                     "would most likely recover the failed task. Distinguish introducing an error from following a prior "
                     "mistake. Use only the observed task and evidence.")})
    if len(criteria) != len(pool) or len(criteria) < 2 or encoder.count_request(req) > BUDGET:
        raise ValueError("review candidate set or budget changed")
    return req


def choose_review(base, verdict):
    ordered = sorted(verdict["probabilities"].values(), reverse=True)
    if (verdict["choice"] != base and ordered[0] >= SWITCH and ordered[0] - ordered[1] >= MARGIN):
        return verdict["choice"]
    return base


def infer(case, client, encoder, plan, index):
    start = time.perf_counter_ns()
    response = client.predict(case["request"])
    base_ms = (time.perf_counter_ns() - start) / 1e6
    verify_response(response, plan, "p3")
    if response["usage"]["input_tokens"] != case["input_tokens"] or body_hash(case["request"]) != case["sha256"]:
        raise ValueError("base response did not use the frozen request")
    answer = response["answers"]["decisive_step"]
    base, probabilities = answer["choice"], answer["probabilities"]
    candidates = sorted(case["request"]["questions"]["decisive_step"]["criteria"], key=lambda s: s != base)
    actors = {s["step_id"]: public_actor(s["agent_id"]) for s in case["headers"]}

    def prediction(step, ms):
        return dict(pred_step_id=step, pred_agent_id=actors[step], valid_output=True, latency_ms=ms)

    start = time.perf_counter_ns()
    visible = visible_steps(case["request"], case["headers"])
    old_edges = dependency_edges(visible)
    anchor = symptom_anchor(visible)
    common_ms = (time.perf_counter_ns() - start) / 1e6
    start = time.perf_counter_ns()
    scores, _ = propagation_scores(visible, old_edges, anchor, weighted=True)
    ranking, _ = rank_candidates(candidates, probabilities, scores, plan["graph_strength"])
    v1_ms = common_ms + (time.perf_counter_ns() - start) / 1e6
    methods = dict(p3_kev=prediction(base, base_ms), weighted_v1=prediction(ranking[0], base_ms+v1_ms))
    start = time.perf_counter_ns()
    task = case["request"]["state"].split(STATE_BOUNDARY, 1)[0].removeprefix("Task:\n")
    steps, links = raw_graph(case, visible, old_edges, task)
    scores, paths = propagation_scores(steps, links, anchor, weighted=True)
    raw_rank, _ = rank_candidates(candidates, probabilities, scores, plan["graph_strength"])
    raw_ms = common_ms + (time.perf_counter_ns() - start) / 1e6
    methods["raw_graph"] = prediction(raw_rank[0], base_ms+raw_ms)

    start = time.perf_counter_ns()
    concrete = supported_paths(candidates, links, paths, anchor)
    pools, route = candidate_pools(candidates, probabilities, scores, concrete, base)
    shared = pools["kev_top3"] == pools["union"]
    calls = {}
    if route == "review":
        state = review_context(task, steps, anchor, pools["union"], concrete, encoder)
        shared_ms = raw_ms + (time.perf_counter_ns() - start) / 1e6
        order = ("topk_review", "union_review") if index % 2 == 0 else ("union_review", "topk_review")
        actual_calls = order[:1] if shared else order
        for method in actual_calls:
            start = time.perf_counter_ns()
            pool = pools["union" if method == "union_review" else "kev_top3"]
            req = review_request(state, pool, steps, encoder)
            call_start = time.perf_counter_ns()
            result = client.predict(req)
            call_ms = (time.perf_counter_ns() - call_start) / 1e6
            verify_response(result, plan, "p3")
            if result["usage"]["input_tokens"] > BUDGET:
                raise ValueError("review input exceeded its budget")
            step = choose_review(base, result["answers"]["decisive_step"])
            methods[method] = prediction(step, base_ms+shared_ms+(time.perf_counter_ns()-start)/1e6)
            calls[method] = dict(request=req, response=result, call_ms=call_ms)
        if shared:
            methods[order[1]] = methods[order[0]].copy()
    else:
        # Both graph arms computed coverage, so include that CPU work for skipped rows.
        skipped_ms = raw_ms + (time.perf_counter_ns() - start) / 1e6
        methods.update(topk_review=prediction(base, base_ms+skipped_ms), union_review=prediction(base, base_ms+skipped_ms))
    return dict(trace_id=case["trace_id"], subset=case["subset"], group_id=case["group_id"],
                request_sha256=case["sha256"], response=response, methods=methods,
                candidate_pools=pools, route=route, base_probability=probabilities[base],
                concrete_paths={key: [(edge.source, edge.target, edge.evidence) for edge in path]
                                for key, path in concrete.items() if key in pools["union"]},
                shared_review=route == "review" and shared, review_calls=calls)


def worker(plan_path, output, port):
    plan = read_json(plan_path)
    protocol = frozen()
    if (plan["source"] != source_hashes() or plan["p3_protocol_hash"] != digest(protocol)
            or (plan["split"] != "dev" and not plan["heldout_allowed"])):
        raise ValueError("unapproved input bundle")
    encoder = Encoder(ROOT / protocol["prompt_config"]["tokenizer_json"])
    install_audit_guard(ROOT)
    isolation = landlock_read_allowlist(system_read_paths() + [ROOT / "src", ROOT / "scripts",
        ROOT / ".cache/huggingface", plan_path, output], required=True)
    client = KevSystemOne(f"http://127.0.0.1:{port}", timeout=90)
    warm = client.predict(dict(model="kev-4b", state="The task asks for 3 records; the worker reports 2.", questions={
        "decisive_step": dict(type="choice", instructions="Select the decisive error step.",
                              criteria={"s0001": "Planner requests 3", "s0002": "Worker reports 2"})}))
    verify_response(warm, plan, "p3")
    write_json(output / "warmup.json", dict(response=warm, isolation=isolation))
    with (output / "predictions.jsonl").open("x", encoding="utf-8") as stream:
        for index, case in enumerate(plan["cases"]):
            row = infer(case, client, encoder, plan, index)
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
            stream.flush()
            print(f"{index+1}/{len(plan['cases'])} {case['trace_id']} {row['route']}", flush=True)


def supervise(plan_path, output, expected_sha):
    import fcntl
    import os
    import signal
    import socket
    import subprocess
    import sys
    from p3f_run import utc, foreign_gpu_pids
    from run_p2 import children, gpu_rows, spawn, terminate_own_children

    plan = read_json(plan_path)
    if (sha256_file(plan_path) != expected_sha or plan["source"] != source_hashes()
            or (plan["split"] != "dev" and not plan["heldout_allowed"])):
        raise ValueError("unapproved plan or source")
    output.mkdir(parents=True, exist_ok=False)
    port = frozen()["config"]["service_port"]
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": "0", "OMP_NUM_THREADS": "8", "PYTHONUNBUFFERED": "1"}
    status = dict(status="stopped_with_error", plan_sha256=expected_sha, split=plan["split"])

    def stop(sig, _frame):
        raise SystemExit(f"supervisor received signal {sig}")

    for sig in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP, signal.SIGALRM):
        signal.signal(sig, stop)
    signal.alarm(7200 if plan["split"] != "dev" else 1800)
    uuid = next(row[1] for row in gpu_rows() if row[0] == "0")
    try:
        with (ROOT / ".cache/p2_gpu0.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            for index in range(2):
                running = subprocess.check_output(["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"],
                                                  text=True, timeout=10).strip()
                gpus = gpu_rows()
                if running or not all(int(row[2]) >= 21000 and int(row[3]) <= 5 for row in gpus):
                    raise RuntimeError("host has active GPU work")
                if index == 0:
                    time.sleep(4)
            with socket.socket() as check:
                check.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
                check.bind(("127.0.0.1", port))
            write_json(output / "gpu_before.json", dict(utc=utc(), gpus=gpus))
            try:
                with (output / "server.log").open("x") as server_log, (output / "worker.log").open("x") as worker_log:
                    service = spawn([sys.executable, "scripts/p3f_serve.py", "--tag", plan["tag"], "--split", "dev"],
                                    env=env, stdout=server_log, stderr=subprocess.STDOUT)
                    client = KevSystemOne(f"http://127.0.0.1:{port}")
                    deadline = time.monotonic() + 400
                    while True:
                        if foreign_gpu_pids(uuid) or service.poll() is not None or time.monotonic() > deadline:
                            raise RuntimeError("model failed to start or GPU 0 was acquired by another process")
                        try:
                            client.metadata()
                            break
                        except OSError:
                            time.sleep(2)
                    child = spawn([sys.executable, "scripts/p5_union_pilot.py", "worker", "--plan", str(plan_path),
                                   "--output", str(output), "--port", str(port)], env=env,
                                  stdout=worker_log, stderr=subprocess.STDOUT)
                    while child.poll() is None:
                        if foreign_gpu_pids(uuid) or service.poll() is not None:
                            raise RuntimeError("model stopped or GPU 0 was acquired by another process")
                        time.sleep(2)
                    if child.returncode:
                        raise RuntimeError("worker failed; see worker.log")
            finally:
                terminate_own_children()
        status.update(status="completed_model_calls", prediction_sha256=sha256_file(output / "predictions.jsonl"))
    except BaseException as exc:
        status["error"] = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        signal.alarm(0)
        status.update(utc=utc(), own_live_children=[p.pid for p in children if p.poll() is None])
        write_json(output / "status.json", status)
        write_json(output / "gpu_after.json", dict(utc=utc(), gpus=gpu_rows(), own_live_children=status["own_live_children"]))


def pool_metrics(rows, labels):
    n = len(rows)
    if not n:
        return dict(n=0, pools={})
    result = {}
    for pool in rows[0]["candidate_pools"]:
        hits = sum(bool(set(row["candidate_pools"][pool]).intersection(labels[row["trace_id"]]["gold_step_ids"]))
                   for row in rows)
        result[pool] = dict(hits=hits, recall=hits/n, mean_size=sum(len(row["candidate_pools"][pool]) for row in rows)/n)
    return dict(n=n, pools=result)


def score(plan_path, output):
    plan, status = read_json(plan_path), read_json(output / "status.json")
    path = output / "predictions.jsonl"
    if (status["status"] != "completed_model_calls" or status["own_live_children"]
            or status["plan_sha256"] != sha256_file(plan_path) or status["prediction_sha256"] != sha256_file(path)):
        raise ValueError("predictions are missing, changed, or still running")
    preds = list(read_jsonl(path))
    ids = [case["trace_id"] for case in plan["cases"]]
    if [row["trace_id"] for row in preds] != ids:
        raise ValueError("prediction set or order changed")
    wanted = set(ids)
    labels = {row["trace_id"]: {k: row[k] for k in ("gold_agent_ids", "gold_step_ids")}
              for row in read_jsonl(OUT / "evaluation" / TAG / plan["split"] / "scored_predictions.jsonl")
              if row["trace_id"] in wanted}
    scored = {method: [dict(trace_id=row["trace_id"], subset=row["subset"], method=method, **row["methods"][method],
                           **labels[row["trace_id"]], **score_pair(row["methods"][method], labels[row["trace_id"]]))
                       for row in preds] for method in METHODS}
    metrics = {}
    for method, rows in scored.items():
        times = [row["latency_ms"] for row in rows]
        metrics[method] = dict(n=len(rows), **{axis: sum(row[axis+"_correct"] for row in rows)/len(rows)
                                             for axis in ("agent", "step", "joint")},
                               p50_ms=percentile(times, .50), p95_ms=percentile(times, .95))
    final = metrics["union_review"]
    allowed = plan["split"] == "dev" and all(final["step"] > metrics[k]["step"] and final["joint"] >= metrics[k]["joint"]
                                           for k in ("p3_kev", "weighted_v1", "raw_graph"))
    changes = {name: {axis: dict(
        improved=sum(new[axis+"_correct"] and not old[axis+"_correct"] for old, new in
                     zip(scored[name], scored["union_review"], strict=True)),
        regressed=sum(old[axis+"_correct"] and not new[axis+"_correct"] for old, new in
                      zip(scored[name], scored["union_review"], strict=True))) for axis in ("step", "joint")}
        for name in ("p3_kev", "weighted_v1", "raw_graph", "topk_review")}
    routed = [row for row in preds if row["route"] == "review"]
    summary = dict(split=plan["split"], source=plan["source"], p3_protocol_hash=plan["p3_protocol_hash"],
                   gate_rule=GATE, heldout_allowed=allowed, n=len(ids), metrics=metrics, changes=changes,
                   recall=dict(all=pool_metrics(preds, labels), routed=pool_metrics(routed, labels)),
                   routes=dict(Counter(row["route"] for row in preds)), shared_reviews=sum(r["shared_review"] for r in preds),
                   review_calls=sum(len(row["review_calls"]) for row in preds))
    write_json(output / "metrics.json", summary)
    write_jsonl(output / "scored_predictions.jsonl", (row for rows in scored.values() for row in rows))
    write_jsonl(output / "errors.jsonl", (row for rows in scored.values() for row in rows if not row["joint_correct"]))
    with (output / "metrics.csv").open("x", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["method", "n", "agent", "step", "joint", "p50_ms", "p95_ms"])
        writer.writeheader()
        writer.writerows(dict(method=k, **row) for k, row in metrics.items())
    print(json.dumps(summary, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("prepare", "run", "worker", "score"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--plan", type=Path)
    parser.add_argument("--plan-sha256")
    parser.add_argument("--split", choices=("dev", *HELDOUT), default="dev")
    parser.add_argument("--dev-metrics", type=Path)
    parser.add_argument("--port", type=int)
    args = parser.parse_args()
    output = args.output.resolve()
    if args.phase == "prepare":
        prepare(output, args.split, args.dev_metrics)
    elif args.phase == "run":
        supervise(args.plan.resolve(), output, args.plan_sha256)
    elif args.phase == "worker":
        worker(args.plan.resolve(), output, args.port)
    else:
        score(args.plan.resolve(), output)


if __name__ == "__main__":
    main()
