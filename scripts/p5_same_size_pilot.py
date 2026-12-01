"""Match Kev review prompts and routing while varying only the candidate set."""

import argparse
from collections import Counter
import csv
import json
from pathlib import Path
import time

from p3f_common import OUT, ROOT, frozen
from fa_exp.eval.score import score_pair
from fa_exp.io import digest, read_json, read_jsonl, sha256_file, write_json, write_jsonl
from fa_exp.models.kev import KevSystemOne
from fa_exp.prompts.build import Encoder
from fa_exp.security import install_audit_guard, landlock_read_allowlist, system_read_paths
from p2_common import body_hash, public_actor
from p5_edge_pilot import TAG, percentile, verify_response
from p5_graph import STATE_BOUNDARY, Step, dependency_edges, propagation_scores, symptom_anchor, visible_steps
from p5_raw_edges import raw_graph
from p5_union_pilot import (BUDGET, candidate_pools, choose_review, pool_metrics, review_context,
                            review_request, source_hashes as previous_hashes, supported_paths)


PRIOR = ROOT / "results/p5_union_v1"
SPLITS = {"dev": "dev", "framework_holdout": "holdout", "ww_locked": "ww"}
REVIEW_POOLS = {"top3_review": "kev_top3", "union_review": "union", "same_size_review": "kev_same_size"}
METHODS = ("p3_kev", *REVIEW_POOLS)
GATE = "same-size Kev review Step strictly higher and Joint not lower than P3, Top-3 review and union review"


def source_hashes():
    return {**previous_hashes(), Path(__file__).name: sha256_file(__file__)}


def prepare(output, split, dev_metrics):
    protocol_hash = digest(frozen())
    if split != "dev":
        if dev_metrics is None:
            raise ValueError("held-out preparation requires the development result")
        gate = read_json(dev_metrics)
        if (not gate["heldout_allowed"] or gate["split"] != "dev" or gate["gate_rule"] != GATE
                or gate["p3_protocol_hash"] != protocol_hash or gate["source"] != source_hashes()):
            raise ValueError("development result did not authorize the held-out run")
    prefix = SPLITS[split]
    prior_path = PRIOR / f"{prefix}_inputs/plan.json"
    plan = read_json(prior_path)
    prior_status = read_json(PRIOR / f"{prefix}_run/status.json")
    if (plan["split"] != split or plan["source"] != previous_hashes() or plan["p3_protocol_hash"] != protocol_hash
            or prior_status["plan_sha256"] != sha256_file(prior_path)
            or prior_status["status"] != "completed_model_calls" or prior_status["own_live_children"]):
        raise ValueError("previous public plan identity differs")
    plan.update(source=source_hashes(), gate_rule=GATE, heldout_allowed=split != "dev",
                prior_public_plan_sha256=sha256_file(prior_path),
                dev_metrics_sha256=sha256_file(dev_metrics) if dev_metrics else None)
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / "plan.json", plan)
    print(json.dumps(dict(split=split, n=len(plan["cases"]), plan_sha256=sha256_file(output / "plan.json"))))


def matched_requests(task, steps, anchor, pools, concrete, encoder):
    # Include all candidate excerpts in the common context, including candidates
    # unique to the same-size Kev arm. Only the choice set changes across arms.
    common = list(dict.fromkeys(pools["union"] + pools["kev_same_size"]))
    for cap in (None, 300, 220):
        context_steps = steps
        if cap is not None:
            context_steps = []
            for step in steps:
                text = step.text
                tokens = encoder.ids(text)
                if len(tokens) > cap:
                    text = encoder.text(tokens[:cap//2]) + "\n[excerpt]\n" + encoder.text(tokens[-cap//2:])
                context_steps.append(Step(step.id, step.actor, step.kind, text))
        state = review_context(task, context_steps, anchor, common, concrete, encoder)
        try:
            requests = {method: review_request(state, pools[pool], steps, encoder)
                        for method, pool in REVIEW_POOLS.items()}
        except ValueError:
            if cap == 220:
                raise
        else:
            return requests, cap
    raise AssertionError("review input was not built")


def infer(case, client, encoder, plan, index):
    start = time.perf_counter_ns()
    response = client.predict(case["request"])
    base_ms = (time.perf_counter_ns() - start) / 1e6
    verify_response(response, plan, "p3")
    if response["usage"]["input_tokens"] != case["input_tokens"] or body_hash(case["request"]) != case["sha256"]:
        raise ValueError("P3 did not use the frozen request")
    answer = response["answers"]["decisive_step"]
    base, probabilities = answer["choice"], answer["probabilities"]
    candidates = sorted(case["request"]["questions"]["decisive_step"]["criteria"], key=lambda key: key != base)
    actors = {step["step_id"]: public_actor(step["agent_id"]) for step in case["headers"]}

    def prediction(step, latency):
        return dict(pred_step_id=step, pred_agent_id=actors[step], valid_output=True, latency_ms=latency)

    start = time.perf_counter_ns()
    visible = visible_steps(case["request"], case["headers"])
    anchor = symptom_anchor(visible)
    task = case["request"]["state"].split(STATE_BOUNDARY, 1)[0].removeprefix("Task:\n")
    steps, links = raw_graph(case, visible, dependency_edges(visible), task)
    scores, paths = propagation_scores(steps, links, anchor, weighted=True)
    concrete = supported_paths(candidates, links, paths, anchor)
    pools, route = candidate_pools(candidates, probabilities, scores, concrete, base)
    if route == "review":
        requests, cap = matched_requests(task, steps, anchor, pools, concrete, encoder)
    else:
        requests, cap = {}, None
    setup_ms = (time.perf_counter_ns() - start) / 1e6
    methods = {"p3_kev": prediction(base, base_ms)}
    calls, sources, completed = {}, {}, {}
    keys = list(REVIEW_POOLS)
    offset = index % len(keys)
    for method in keys[offset:] + keys[:offset]:
        if not requests:
            methods[method] = prediction(base, base_ms+setup_ms)
            continue
        request = requests[method]
        request_sha = body_hash(request)
        if request_sha in completed:
            original = completed[request_sha]
            sources[method] = original
            methods[method] = methods[original].copy()
            continue
        start = time.perf_counter_ns()
        result = client.predict(request)
        call_ms = (time.perf_counter_ns() - start) / 1e6
        verify_response(result, plan, "p3")
        if result["usage"]["input_tokens"] > BUDGET:
            raise ValueError("review context exceeded budget")
        step = choose_review(base, result["answers"]["decisive_step"])
        calls[method] = dict(request=request, response=result, call_ms=call_ms)
        methods[method] = prediction(step, base_ms+setup_ms+(time.perf_counter_ns()-start)/1e6)
        completed[request_sha] = method
        sources[method] = method
    return dict(trace_id=case["trace_id"], subset=case["subset"], group_id=case["group_id"],
                request_sha256=case["sha256"], response=response, methods=methods, candidate_pools=pools,
                route=route, base_probability=probabilities[base], review_calls=calls, review_call_source=sources,
                context_cap=cap)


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
    warm = client.predict(dict(model="kev-4b", state="The worker reports two records when asked for three.", questions={
        "decisive_step": dict(type="choice", instructions="Select the decisive error step.",
                              criteria={"s0001": "Planner requests three", "s0002": "Worker reports two"})}))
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
                            raise RuntimeError("model failed to start or GPU 0 became occupied")
                        try:
                            client.metadata()
                            break
                        except OSError:
                            time.sleep(2)
                    child = spawn([sys.executable, "scripts/p5_same_size_pilot.py", "worker", "--plan", str(plan_path),
                                   "--output", str(output), "--port", str(port)], env=env,
                                  stdout=worker_log, stderr=subprocess.STDOUT)
                    while child.poll() is None:
                        if foreign_gpu_pids(uuid) or service.poll() is not None:
                            raise RuntimeError("model stopped or GPU 0 became occupied")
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
    labels = {row["trace_id"]: {key: row[key] for key in ("gold_agent_ids", "gold_step_ids")}
              for row in read_jsonl(OUT / "evaluation" / TAG / plan["split"] / "scored_predictions.jsonl")
              if row["trace_id"] in wanted}
    scored = {method: [dict(trace_id=r["trace_id"], subset=r["subset"], method=method, **r["methods"][method],
                           **labels[r["trace_id"]], **score_pair(r["methods"][method], labels[r["trace_id"]]))
                       for r in preds] for method in METHODS}
    metrics = {}
    for method, rows in scored.items():
        times = [r["latency_ms"] for r in rows]
        metrics[method] = dict(n=len(rows), **{axis: sum(r[axis+"_correct"] for r in rows)/len(rows)
                                             for axis in ("agent", "step", "joint")},
                               p50_ms=percentile(times, .50), p95_ms=percentile(times, .95))
    final = metrics["same_size_review"]
    allowed = plan["split"] == "dev" and all(final["step"] > metrics[m]["step"] and final["joint"] >= metrics[m]["joint"]
                                            for m in ("p3_kev", "top3_review", "union_review"))
    routed = [row for row in preds if row["route"] == "review"]
    summary = dict(split=plan["split"], source=plan["source"], p3_protocol_hash=plan["p3_protocol_hash"], gate_rule=GATE,
                   heldout_allowed=allowed, n=len(ids), metrics=metrics, routes=dict(Counter(r["route"] for r in preds)),
                   recall=dict(all=pool_metrics(preds, labels), routed=pool_metrics(routed, labels)),
                   actual_review_calls=sum(len(r["review_calls"]) for r in preds))
    write_json(output / "metrics.json", summary)
    write_jsonl(output / "scored_predictions.jsonl", (r for rows in scored.values() for r in rows))
    write_jsonl(output / "errors.jsonl", (r for rows in scored.values() for r in rows if not r["joint_correct"]))
    with (output / "metrics.csv").open("x", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["method", "n", "agent", "step", "joint", "p50_ms", "p95_ms"])
        writer.writeheader()
        writer.writerows(dict(method=m, **row) for m, row in metrics.items())
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("prepare", "run", "worker", "score"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--plan", type=Path)
    parser.add_argument("--plan-sha256")
    parser.add_argument("--split", choices=SPLITS, default="dev")
    parser.add_argument("--dev-metrics", type=Path)
    parser.add_argument("--port", type=int)
    args = parser.parse_args()
    if args.phase == "prepare":
        prepare(args.output.resolve(), args.split, args.dev_metrics)
    elif args.phase == "run":
        supervise(args.plan.resolve(), args.output.resolve(), args.plan_sha256)
    elif args.phase == "worker":
        worker(args.plan.resolve(), args.output.resolve(), args.port)
    else:
        score(args.plan.resolve(), args.output.resolve())
