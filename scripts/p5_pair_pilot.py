"""Compare candidate pairs with and without the graph paths that proposed them."""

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


PREVIOUS = ROOT / "results/p5_raw_v2"
METHODS = ("p3_kev", "weighted_v1", "raw_graph", "plain_pair", "path_pair")
HELDOUT = ("framework_holdout", "ww_locked")
BUDGET = 4096
MARGIN = .20
SWITCH = .575
GATE = "path pair has strictly higher Step and no lower Joint than P3, weighted v1, and raw graph"


def source_hashes():
    names = ("p5_pair_pilot.py", "p5_raw_edges.py", "p5_edge.py", "p5_edge_pilot.py", "p5_graph.py")
    return {name: sha256_file(ROOT / "scripts" / name) for name in names}


def prepare(output, split, dev_metrics):
    protocol = frozen()
    identity = digest(protocol)
    prior_path = PREVIOUS / "dev_inputs/plan.json"
    prior = read_json(prior_path)
    previous_run = read_json(PREVIOUS / "dev_run/status.json")
    if (previous_run["status"] != "completed_model_calls" or previous_run["plan_sha256"] != sha256_file(prior_path)
            or prior["p3_protocol_hash"] != identity or prior["tag"] != TAG):
        raise ValueError("previous development run identity differs")
    if any(prior["source"].get(k) != h for k, h in source_hashes().items() if k != "p5_pair_pilot.py"):
        raise ValueError("previous graph or prompt implementation differs")
    if split == "dev":
        cases = prior["cases"]
    else:
        if dev_metrics is None:
            raise ValueError("held-out preparation requires completed development scoring")
        gate = read_json(dev_metrics)
        if (not gate["heldout_allowed"] or gate["split"] != "dev" or gate["gate_rule"] != GATE
                or gate["p3_protocol_hash"] != identity or gate["source"] != source_hashes()):
            raise ValueError("development result did not open the held-out gate")
        audit = list(read_jsonl(OUT / "input_audit.jsonl"))
        if digest(audit) != protocol["input_audit_hash"]:
            raise ValueError("P3 public audit changed")
        ids = protocol["splits"][split]
        wanted = set(ids)
        audits = {r["trace_id"]: r for r in audit if r["split"] == split}
        canonical = {r["trace_id"]: r["steps"] for r in read_jsonl(ROOT / "data/processed/traces.jsonl")
                     if r["trace_id"] in wanted}
        cases = []
        for trace_id in ids:
            r = audits[trace_id]
            req = read_json(PUBLIC / split / f"{trace_id}.json")
            if body_hash(req) != r["request_sha256"] or r["input_tokens"] > 8192:
                raise ValueError(f"P3 request changed: {trace_id}")
            headers = [{k: step[k] for k in ("step_id", "agent_id", "kind")} for step in canonical[trace_id]]
            cases.append(dict(trace_id=trace_id, subset=r["subset"], group_id=r["group_id"], request=req,
                              headers=headers, sha256=r["request_sha256"], input_tokens=r["input_tokens"],
                              truncated=r["truncated"]))
        load_public_logs(ROOT, cases, canonical)
    output.mkdir(parents=True, exist_ok=False)
    plan = dict(split=split, tag=TAG, p3_protocol_hash=identity, checkpoint=prior["checkpoint"],
                source=source_hashes(), graph_strength=prior["graph_strength"], gate_rule=GATE,
                base_margin=MARGIN, switch_probability=SWITCH, budget=BUDGET, heldout_allowed=split != "dev",
                dev_metrics_sha256=sha256_file(dev_metrics) if dev_metrics else None, cases=cases)
    write_json(output / "plan.json", plan)
    print(json.dumps(dict(split=split, n=len(cases), plan_sha256=sha256_file(output / "plan.json"))))


def candidate_pair(base, ranked, probabilities, paths):
    """A challenger must have a path and either win the graph ranking or be close to base."""
    challenger = next((step for step in ranked if step != base and step in paths), None)
    if challenger and (ranked[0] == challenger or probabilities[base] - probabilities[challenger] <= MARGIN):
        return base, challenger
    return None


def pair_request(task, steps, links, paths, anchor, pair, encoder, with_paths):
    by_edge = {(link.source, link.target): link for link in links}
    selected = set(pair) | {anchor}
    evidence = []
    for candidate in pair:
        current = candidate
        for _ in range(2):
            if current not in paths:
                break
            successor = paths[current]
            selected.add(successor)
            kinds = ", ".join(s.replace("_", " ") for s in by_edge[current, successor].evidence)
            line = f"{current} -> {successor}: {kinds}"
            if line not in evidence:
                evidence.append(line)
            current = successor

    def clip(text, cap):
        tokens = encoder.ids(text)
        return (text if len(tokens) <= cap else
                encoder.text(tokens[:cap//2]) + "\n[excerpt]\n" + encoder.text(tokens[-cap//2:]))

    # Both arms receive the same nodes, order and excerpts. Only path markings differ.
    state = ["Task:\n" + clip(task, 384), "Observed log excerpts in execution order:"]
    state.extend(f"{step.id} | Agent {step.actor}\n{clip(step.text, 350)}" for step in steps if step.id in selected)
    if with_paths:
        state.append("Inferred dependencies from the log, in producer-to-consumer direction. "
                     "A dependency alone does not establish an error.\n" + "\n".join(evidence))
    criteria = {step.id: f"Step by {step.actor}" for step in steps if step.id in pair}
    req = dict(model="kev-4b", state="\n\n".join(state), questions={"decisive_step": dict(
        type="choice", instructions="Of these two steps, select the earliest decisive error: the one whose "
                                    "correction would most likely recover the failed task. Distinguish introducing "
                                    "an error from following a prior mistake. Use only the observed task and evidence.",
        criteria=criteria)})
    if len(criteria) != 2 or encoder.count_request(req) > BUDGET:
        raise ValueError("invalid candidate pair or input budget")
    return req


def infer(case, client, encoder, plan, index):
    start = time.perf_counter_ns()
    response = client.predict(case["request"])
    base_ms = (time.perf_counter_ns() - start) / 1e6
    verify_response(response, plan, "p3")
    if response["usage"]["input_tokens"] != case["input_tokens"] or body_hash(case["request"]) != case["sha256"]:
        raise ValueError("P3 attribution request no longer matches the audit")
    answer = response["answers"]["decisive_step"]
    base = answer["choice"]
    probabilities = answer["probabilities"]
    candidates = sorted(case["request"]["questions"]["decisive_step"]["criteria"], key=lambda step: step != base)
    actors = {s["step_id"]: public_actor(s["agent_id"]) for s in case["headers"]}

    def prediction(step, latency):
        return dict(pred_step_id=step, pred_agent_id=actors[step], valid_output=True, latency_ms=latency)

    start = time.perf_counter_ns()
    visible = visible_steps(case["request"], case["headers"])
    v1 = dependency_edges(visible)
    anchor = symptom_anchor(visible)
    common_ms = (time.perf_counter_ns() - start) / 1e6
    start = time.perf_counter_ns()
    scores, _ = propagation_scores(visible, v1, anchor, weighted=True)
    ranked, _ = rank_candidates(candidates, probabilities, scores, plan["graph_strength"])
    v1_ms = common_ms + (time.perf_counter_ns() - start) / 1e6
    methods = dict(p3_kev=prediction(base, base_ms), weighted_v1=prediction(ranked[0], base_ms+v1_ms))

    start = time.perf_counter_ns()
    task = case["request"]["state"].split(STATE_BOUNDARY, 1)[0].removeprefix("Task:\n")
    steps, links = raw_graph(case, visible, v1, task)
    scores, paths = propagation_scores(steps, links, anchor, weighted=True)
    ranked, _ = rank_candidates(candidates, probabilities, scores, plan["graph_strength"])
    raw_ms = common_ms + (time.perf_counter_ns() - start) / 1e6
    methods["raw_graph"] = prediction(ranked[0], base_ms+raw_ms)
    start = time.perf_counter_ns()
    pair = candidate_pair(base, ranked, probabilities, paths)
    setup_ms = raw_ms + (time.perf_counter_ns() - start) / 1e6
    calls = {}
    order = ("plain_pair", "path_pair") if index % 2 == 0 else ("path_pair", "plain_pair")
    for method in order:
        step = base
        start = time.perf_counter_ns()
        if pair:
            req = pair_request(task, steps, links, paths, anchor, pair, encoder, with_paths=method == "path_pair")
            call_start = time.perf_counter_ns()
            result = client.predict(req)
            call_ms = (time.perf_counter_ns() - call_start) / 1e6
            verify_response(result, plan, "p3")
            if result["usage"]["input_tokens"] > BUDGET:
                raise ValueError("pair request crossed its token budget")
            verdict = result["answers"]["decisive_step"]
            challenger = pair[1]
            if verdict["choice"] == challenger and verdict["probabilities"][challenger] >= SWITCH:
                step = challenger
            calls[method] = dict(request=req, response=result, call_ms=call_ms)
        methods[method] = prediction(step, base_ms+setup_ms+(time.perf_counter_ns()-start)/1e6)
    return dict(trace_id=case["trace_id"], group_id=case["group_id"], subset=case["subset"],
                request_sha256=case["sha256"], response=response, methods=methods, pair=pair,
                best_path_next=paths, pair_calls=calls)


def worker(plan_path, output, port):
    plan = read_json(plan_path)
    protocol = frozen()
    if (plan["source"] != source_hashes() or plan["p3_protocol_hash"] != digest(protocol)
            or (plan["split"] != "dev" and not plan["heldout_allowed"])):
        raise ValueError("unapproved source, protocol or split")
    encoder = Encoder(ROOT / protocol["prompt_config"]["tokenizer_json"])
    install_audit_guard(ROOT)
    isolation = landlock_read_allowlist(system_read_paths() + [ROOT / "src", ROOT / "scripts",
                                         ROOT / ".cache/huggingface", plan_path, output], required=True)
    client = KevSystemOne(f"http://127.0.0.1:{port}", timeout=90)
    warmup = dict(model="kev-4b", state="The worker reported 2 records when asked to count 3.", questions={
        "decisive_step": dict(type="choice", instructions="Select the error step.",
                              criteria={"s0001": "Task requests 3", "s0002": "Worker reports 2"})})
    warmed = client.predict(warmup)
    verify_response(warmed, plan, "p3")
    write_json(output / "warmup.json", dict(response=warmed, isolation=isolation))
    with (output / "predictions.jsonl").open("x", encoding="utf-8") as stream:
        for index, case in enumerate(plan["cases"]):
            row = infer(case, client, encoder, plan, index)
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
            stream.flush()
            print(f"{index+1}/{len(plan['cases'])} {case['trace_id']}", flush=True)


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
            for idx in range(2):
                current = subprocess.check_output(["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"],
                                                  text=True, timeout=10).strip()
                gpus = gpu_rows()
                if current or not all(int(row[2]) >= 21000 and int(row[3]) <= 5 for row in gpus):
                    raise RuntimeError("host was not idle at startup")
                if idx == 0:
                    time.sleep(4)
            with socket.socket() as check:
                check.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
                check.bind(("127.0.0.1", port))
            write_json(output / "gpu_before.json", dict(utc=utc(), gpus=gpus))
            try:
                with (output / "server.log").open("x") as server_log, (output / "worker.log").open("x") as worker_log:
                    # Server loads one checkpoint. Split authorization is in this supervisor and worker.
                    service = spawn([sys.executable, "scripts/p3f_serve.py", "--tag", plan["tag"], "--split", "dev"],
                                    env=env, stdout=server_log, stderr=subprocess.STDOUT)
                    client = KevSystemOne(f"http://127.0.0.1:{port}")
                    deadline = time.monotonic() + 400
                    while True:
                        if foreign_gpu_pids(uuid) or service.poll() is not None or time.monotonic() > deadline:
                            raise RuntimeError("model failed to start or another process acquired GPU 0")
                        try:
                            client.metadata()
                            break
                        except OSError:
                            time.sleep(2)
                    child = spawn([sys.executable, "scripts/p5_pair_pilot.py", "worker", "--plan", str(plan_path),
                                   "--output", str(output), "--port", str(port)], env=env,
                                  stdout=worker_log, stderr=subprocess.STDOUT)
                    while child.poll() is None:
                        if foreign_gpu_pids(uuid) or service.poll() is not None:
                            raise RuntimeError("model stopped or another process acquired GPU 0")
                        time.sleep(2)
                    if child.returncode != 0:
                        raise RuntimeError("worker failed; see worker.log")
            finally:
                terminate_own_children()
        status.update(status="completed_model_calls", prediction_sha256=sha256_file(output / "predictions.jsonl"))
    except BaseException as exc:
        status["error"] = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        signal.alarm(0)
        status.update(utc=utc(), own_live_children=[c.pid for c in children if c.poll() is None])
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
    scored = {method: [dict(trace_id=row["trace_id"], subset=row["subset"], method=method, **row["methods"][method],
                           **labels[row["trace_id"]], **score_pair(row["methods"][method], labels[row["trace_id"]]))
                       for row in preds] for method in METHODS}
    metrics = {}
    for method, rows in scored.items():
        times = [row["latency_ms"] for row in rows]
        metrics[method] = dict(n=len(rows), **{axis: sum(row[axis+"_correct"] for row in rows)/len(rows)
                                             for axis in ("agent", "step", "joint")},
                               p50_ms=percentile(times, .50), p95_ms=percentile(times, .95))
    final = metrics["path_pair"]
    allowed = plan["split"] == "dev" and all(final["step"] > metrics[k]["step"] and final["joint"] >= metrics[k]["joint"]
                                            for k in ("p3_kev", "weighted_v1", "raw_graph"))
    changes = {method: dict(Counter("switched" if row["methods"][method]["pred_step_id"] !=
                                  row["methods"]["p3_kev"]["pred_step_id"] else "kept" for row in preds))
               for method in ("plain_pair", "path_pair")}
    summary = dict(split=plan["split"], source=plan["source"], p3_protocol_hash=plan["p3_protocol_hash"],
                   gate_rule=GATE, heldout_allowed=allowed, n=len(ids), metrics=metrics,
                   routed=sum(bool(row["pair"]) for row in preds), changes=changes)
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
