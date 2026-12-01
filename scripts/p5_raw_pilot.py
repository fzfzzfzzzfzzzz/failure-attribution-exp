"""Run the public-raw-log edge impact pilot with frozen P3 attribution inputs."""

import argparse
from collections import Counter
from dataclasses import asdict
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
from p5_edge import Link, make_edge_request, read_judgments, semantic_scores
from p5_edge_pilot import TAG, percentile, smoke_cases, verify_response
from p5_graph import STATE_BOUNDARY, dependency_edges, propagation_scores, rank_candidates, symptom_anchor, visible_steps
from p5_raw_edges import impact_edges, load_public_logs, raw_graph


PRIOR = ROOT / "results/p5_edge_v1"
METHODS = ("stock_kev", "p3_kev", "weighted_v1", "raw_graph", "impact_judgment")
FILES = ("p5_raw_pilot.py", "p5_raw_edges.py", "p5_edge.py", "p5_edge_pilot.py", "p5_graph.py")
GATE = "Step strictly higher and Joint not lower than P3 Kev and weighted v1"
HELDOUT = ("framework_holdout", "ww_locked")


def source_hashes():
    return {name: sha256_file(ROOT / "scripts" / name) for name in FILES}


def prepare(output, split, dev_metrics):
    protocol = frozen()
    p3_hash = digest(protocol)
    prior = read_json(PRIOR / "dev_inputs_r2/plan.json")
    prior_run = read_json(PRIOR / "dev_run_r2/status.json")
    if prior_run["plan_sha256"] != sha256_file(PRIOR / "dev_inputs_r2/plan.json"):
        raise ValueError("prior development input identity changed")
    if p3_hash != prior["p3_protocol_hash"] or prior["tag"] != TAG:
        raise ValueError("prior checkpoint or protocol changed")
    audit = list(read_jsonl(OUT / "input_audit.jsonl"))
    if digest(audit) != protocol["input_audit_hash"]:
        raise ValueError("P3 input audit changed")
    audits = {row["trace_id"]: row for row in audit if row["split"] == split}
    if split == "dev":
        ids = [case["trace_id"] for case in prior["cases"]]
    else:
        if not dev_metrics:
            raise ValueError("held-out preparation requires the development result")
        gate = read_json(dev_metrics)
        if (not gate["heldout_allowed"] or gate["source"] != source_hashes()
                or gate["split"] != "dev" or gate["p3_protocol_hash"] != p3_hash):
            raise ValueError("development result did not authorize this held-out variant")
        ids = protocol["splits"][split]
    wanted = set(ids)
    canonical = {row["trace_id"]: row["steps"] for row in read_jsonl(ROOT / "data/processed/traces.jsonl")
                 if row["trace_id"] in wanted}
    cases = []
    for trace_id in ids:
        expected = audits[trace_id]
        request = read_json(PUBLIC / split / f"{trace_id}.json")
        if body_hash(request) != expected["request_sha256"] or expected["input_tokens"] > 8192:
            raise ValueError(f"P3 public request changed: {trace_id}")
        headers = [{key: step[key] for key in ("step_id", "agent_id", "kind")} for step in canonical[trace_id]]
        cases.append(dict(trace_id=trace_id, subset=expected["subset"], group_id=expected["group_id"],
                          request=request, headers=headers, sha256=expected["request_sha256"],
                          input_tokens=expected["input_tokens"], truncated=expected["truncated"]))
    if split == "dev" and cases != prior["cases"]:
        raise ValueError("this is not the same 24-case pilot")
    load_public_logs(ROOT, cases, canonical)
    counts = Counter()
    types = Counter()
    for case in cases:
        steps = visible_steps(case["request"], case["headers"])
        base = dependency_edges(steps)
        _, links = raw_graph(case, steps, base, task_text(case))
        base_keys = {(edge.source, edge.target) for edge in base}
        types.update(kind for link in links if (link.source, link.target) not in base_keys for kind in link.evidence)
        calls = [call for raw in case["raw_steps"] for call in raw["calls"]]
        counts.update(dict(raw_calls=len(calls), calls_with_id=sum(call["id"] is not None for call in calls),
                           calls_with_arguments=sum(bool(call["args"]) for call in calls),
                           calls_with_same_step_output=sum(len(raw["calls"]) for raw in case["raw_steps"] if raw["text"]),
                           recorded_reply_ids=sum(bool(raw["reply_to"] or raw["in_reply_to"]) for raw in case["raw_steps"]),
                           old_edges=len(base), new_edges=len(links)-len(base),
                           traces_with_new_edges=int(len(links)>len(base))))
    plan = dict(split=split, tag=TAG, p3_protocol_hash=p3_hash, source=source_hashes(), checkpoint=prior["checkpoint"],
                graph_strength=prior["graph_strength"], gate_rule=GATE, heldout_allowed=split != "dev",
                dev_metrics_sha256=sha256_file(dev_metrics) if dev_metrics else None, cases=cases,
                raw_audit=dict(**counts, added_edge_evidence=dict(types)))
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / "plan.json", plan)
    print(json.dumps(dict(cases=len(cases), plan_sha256=sha256_file(output / "plan.json"), **plan["raw_audit"])))


def task_text(case):
    return case["request"]["state"].split(STATE_BOUNDARY, 1)[0].removeprefix("Task:\n")


def infer(case, client, encoder, plan, arm):
    start = time.perf_counter_ns()
    response = client.predict(case["request"])
    base_ms = (time.perf_counter_ns() - start) / 1e6
    verify_response(response, plan, arm)
    if response["usage"]["input_tokens"] != case["input_tokens"] or body_hash(case["request"]) != case["sha256"]:
        raise ValueError("frozen attribution input changed")
    answer = response["answers"]["decisive_step"]
    base_step = answer["choice"]
    actors = {step["step_id"]: public_actor(step["agent_id"]) for step in case["headers"]}

    def prediction(step, ms):
        return dict(pred_step_id=step, pred_agent_id=actors[step], valid_output=True, latency_ms=ms)

    record = dict(trace_id=case["trace_id"], subset=case["subset"], group_id=case["group_id"],
                  request_sha256=case["sha256"], response=response)
    if arm == "stock":
        return dict(**record, methods={"stock_kev": prediction(base_step, base_ms)})

    probabilities = answer["probabilities"]
    candidates = sorted(case["request"]["questions"]["decisive_step"]["criteria"], key=lambda key: key != base_step)
    strength = plan["graph_strength"]
    start = time.perf_counter_ns()
    visible = visible_steps(case["request"], case["headers"])
    baseline = dependency_edges(visible)
    anchor = symptom_anchor(visible)
    common_ms = (time.perf_counter_ns() - start) / 1e6
    start = time.perf_counter_ns()
    v1_scores, _ = propagation_scores(visible, baseline, anchor, weighted=True)
    v1, _ = rank_candidates(candidates, probabilities, v1_scores, strength)
    v1_ms = common_ms + (time.perf_counter_ns() - start) / 1e6

    start = time.perf_counter_ns()
    task = task_text(case)
    steps, links = raw_graph(case, visible, baseline, task)
    scores, _ = propagation_scores(steps, links, anchor, weighted=True)
    raw_rank, _ = rank_candidates(candidates, probabilities, scores, strength)
    raw_ms = common_ms + (time.perf_counter_ns() - start) / 1e6
    start = time.perf_counter_ns()
    ranked, impacts = impact_edges(steps, links, anchor, candidates, probabilities, strength)
    if ranked != raw_rank:
        raise ValueError("impact simulator did not start from the raw graph ranking")
    selected = [Link(**item["link"]) for item in impacts[:plan["max_questions"]]]
    request = make_edge_request(task, steps, selected, encoder)
    judgments, edge_response, edge_ms = {}, None, 0.0
    if request:
        call_start = time.perf_counter_ns()
        edge_response = client.predict(request)
        edge_ms = (time.perf_counter_ns() - call_start) / 1e6
        verify_response(edge_response, plan, arm)
        judgments = read_judgments(request, edge_response, selected)
    final_scores, paths = semantic_scores(steps, links, anchor, judgments)
    final, _ = rank_candidates(candidates, probabilities, final_scores, strength)
    final_ms = raw_ms + (time.perf_counter_ns() - start) / 1e6
    return dict(**record, methods=dict(p3_kev=prediction(base_step, base_ms), weighted_v1=prediction(v1[0], base_ms+v1_ms),
                                      raw_graph=prediction(raw_rank[0], base_ms+raw_ms),
                                      impact_judgment=prediction(final[0], base_ms+final_ms)),
                links=[asdict(link) for link in links], anchor=anchor, paths=paths,
                impact_candidates=impacts, asked_impacts=impacts[:len(selected)],
                edge_request=request, edge_response=edge_response, edge_call_ms=edge_ms,
                judgments=[dict(source=key[0], target=key[1], **value) for key, value in judgments.items()])


def worker(plan_path, output, arm, port):
    protocol = frozen()
    plan = read_json(plan_path)
    if plan["source"] != source_hashes() or plan["p3_protocol_hash"] != digest(protocol):
        raise ValueError("public bundle or worker source changed")
    if plan["split"] != "dev" and not plan["heldout_allowed"]:
        raise ValueError("held-out inputs are gated")
    plan["max_questions"] = 2
    encoder = Encoder(ROOT / protocol["prompt_config"]["tokenizer_json"])
    install_audit_guard(ROOT)
    isolation = landlock_read_allowlist(system_read_paths() + [ROOT / "src", ROOT / "scripts",
                                         ROOT / ".cache/huggingface", plan_path, output], required=True)
    client = KevSystemOne(f"http://127.0.0.1:{port}", timeout=90)
    req = dict(model="kev-4b", state="Count the three records. The worker excluded one.", questions={
        "decisive_step": dict(type="choice", instructions="Select the step where the error appeared.",
                              criteria={"s0001": "Planner asks for 3", "s0002": "Worker reports 2"})})
    warmed = client.predict(req)
    verify_response(warmed, plan, arm)
    write_json(output / f"{arm}_warmup.json", dict(response=warmed, isolation=isolation))
    if arm == "p3" and plan["split"] == "dev":
        write_json(output / "smoke.json", smoke_cases(client, encoder, plan))
    with (output / f"{arm}_predictions.jsonl").open("x", encoding="utf-8") as stream:
        for index, case in enumerate(plan["cases"], 1):
            row = infer(case, client, encoder, plan, arm)
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
            stream.flush()
            print(f"{arm} {index}/{len(plan['cases'])} {case['trace_id']}", flush=True)


def supervise(plan_path, output, expected_hash):
    import fcntl
    import os
    import signal
    import socket
    import subprocess
    import sys
    from p3f_run import foreign_gpu_pids, utc
    from run_p2 import children, gpu_rows, spawn, terminate_own_children

    if sha256_file(plan_path) != expected_hash:
        raise ValueError("public plan transport changed")
    plan = read_json(plan_path)
    if plan["source"] != source_hashes() or (plan["split"] != "dev" and not plan["heldout_allowed"]):
        raise ValueError("unapproved worker source or split")
    output.mkdir(parents=True, exist_ok=False)
    port = frozen()["config"]["service_port"]
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": "0", "OMP_NUM_THREADS": "8", "PYTHONUNBUFFERED": "1"}

    def stop(signum, _frame):
        raise SystemExit(f"supervisor received signal {signum}")

    for sig in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP, signal.SIGALRM):
        signal.signal(sig, stop)
    signal.alarm(7200 if plan["split"] != "dev" else 1800)
    device = next(row for row in gpu_rows() if row[0] == "0")
    status = dict(status="stopped_with_error", plan_sha256=expected_hash, completed_arms=[])

    def wait_idle():
        deadline = time.monotonic() + 40
        consecutive = 0
        while time.monotonic() < deadline:
            running = subprocess.check_output(["nvidia-smi", "--query-compute-apps=pid",
                                               "--format=csv,noheader,nounits"], text=True, timeout=10).strip()
            if running:
                raise RuntimeError("host has an active GPU compute job")
            rows = gpu_rows()
            idle = all(int(row[2]) >= 21000 and int(row[3]) <= 5 for row in rows)
            consecutive = consecutive + 1 if idle else 0
            if consecutive == 2:
                with socket.socket() as check:
                    check.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
                    check.bind(("127.0.0.1", port))
                return
            time.sleep(3)
        raise RuntimeError("host did not show two consecutive idle GPU samples")

    def check_own_gpu():
        if foreign_gpu_pids(device[1]):
            raise RuntimeError("another process acquired GPU 0")

    try:
        with (ROOT / ".cache/p2_gpu0.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            write_json(output / "gpu_before.json", dict(utc=utc(), gpus=gpu_rows()))
            try:
                for arm, tag in (("stock", "zs_unmerged"), ("p3", plan["tag"])):
                    status["phase"] = arm
                    write_json(output / "progress.json", dict(**{**status, "status": "running"}, utc=utc()))
                    wait_idle()
                    with (output / f"{arm}_server.log").open("x") as server_log, (output / f"{arm}_worker.log").open("x") as worker_log:
                        service = spawn([sys.executable, "scripts/p3f_serve.py", "--tag", tag, "--split", plan["split"]],
                                        env=env, stdout=server_log, stderr=subprocess.STDOUT)
                        client = KevSystemOne(f"http://127.0.0.1:{port}")
                        deadline = time.monotonic() + 400
                        while True:
                            check_own_gpu()
                            if service.poll() is not None or time.monotonic() > deadline:
                                raise RuntimeError(f"{arm} model did not start")
                            try:
                                client.metadata()
                                break
                            except OSError:
                                time.sleep(2)
                        child = spawn([sys.executable, "scripts/p5_raw_pilot.py", "worker", "--plan", str(plan_path),
                                       "--output", str(output), "--arm", arm, "--port", str(port)],
                                      env=env, stdout=worker_log, stderr=subprocess.STDOUT)
                        while child.poll() is None:
                            check_own_gpu()
                            if service.poll() is not None:
                                raise RuntimeError(f"{arm} model service exited")
                            time.sleep(2)
                        if child.returncode != 0:
                            raise RuntimeError(f"{arm} worker failed; inspect worker log")
                        terminate_own_children()
                    status["completed_arms"].append(arm)
            finally:
                terminate_own_children()
        status.update(status="completed_model_calls", prediction_sha256={
            arm: sha256_file(output / f"{arm}_predictions.jsonl") for arm in ("stock", "p3")})
    except BaseException as exc:
        status["error"] = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        signal.alarm(0)
        status.update(utc=utc(), own_live_children=[child.pid for child in children if child.poll() is None])
        write_json(output / "status.json", status)
        write_json(output / "gpu_after.json", dict(utc=utc(), gpus=gpu_rows(), own_live_children=status["own_live_children"]))


def score(plan_path, output):
    plan = read_json(plan_path)
    status = read_json(output / "status.json")
    if (status["status"] != "completed_model_calls" or status["own_live_children"]
            or status["plan_sha256"] != sha256_file(plan_path)):
        raise ValueError("score only after the model services exit and predictions are sealed")
    ids = [case["trace_id"] for case in plan["cases"]]
    predictions = {}
    for arm in ("stock", "p3"):
        path = output / f"{arm}_predictions.jsonl"
        rows = list(read_jsonl(path))
        if [row["trace_id"] for row in rows] != ids or sha256_file(path) != status["prediction_sha256"][arm]:
            raise ValueError("missing or altered prediction rows")
        predictions[arm] = rows
    split = plan["split"]
    wanted = set(ids)
    labels = {row["trace_id"]: {key: row[key] for key in ("gold_agent_ids", "gold_step_ids")}
              for row in read_jsonl(OUT / "evaluation" / TAG / split / "scored_predictions.jsonl")
              if row["trace_id"] in wanted}
    rows = {method: [] for method in METHODS}
    for stock, p3 in zip(predictions["stock"], predictions["p3"], strict=True):
        trace_id = p3["trace_id"]
        for method, pred in {**stock["methods"], **p3["methods"]}.items():
            rows[method].append(dict(trace_id=trace_id, method=method, **pred, **labels[trace_id],
                                     **score_pair(pred, labels[trace_id])))
    metrics = {}
    for method, scored in rows.items():
        latency = [row["latency_ms"] for row in scored]
        metrics[method] = dict(n=len(scored), **{axis: sum(row[axis+"_correct"] for row in scored)/len(scored)
                                               for axis in ("agent", "step", "joint")},
                               p50_ms=percentile(latency, .50), p95_ms=percentile(latency, .95))
    final = metrics["impact_judgment"]
    allowed = split == "dev" and all(final["step"] > metrics[name]["step"] and final["joint"] >= metrics[name]["joint"]
                                    for name in ("p3_kev", "weighted_v1"))
    paired = {}
    for method in ("p3_kev", "weighted_v1", "raw_graph"):
        paired[method] = {axis: dict(
            improved=sum(new[axis+"_correct"] and not old[axis+"_correct"] for old, new in
                         zip(rows[method], rows["impact_judgment"], strict=True)),
            regressed=sum(old[axis+"_correct"] and not new[axis+"_correct"] for old, new in
                          zip(rows[method], rows["impact_judgment"], strict=True))) for axis in ("step", "joint")}
    judgments = [decision for row in predictions["p3"] for decision in row["judgments"]]
    summary = dict(split=split, source=plan["source"], p3_protocol_hash=plan["p3_protocol_hash"], gate_rule=GATE,
                   heldout_allowed=allowed, traces=len(ids), metrics=metrics, paired=paired,
                   raw_audit=plan["raw_audit"], edge_requests=sum(bool(row["edge_request"]) for row in predictions["p3"]),
                   edge_questions=len(judgments), accepted_edges=sum(row["accepted"] for row in judgments),
                   choices=dict(Counter(row["choice"] for row in judgments)),
                   decisions_changing_top1=sum(row["methods"]["raw_graph"]["pred_step_id"] !=
                       row["methods"]["impact_judgment"]["pred_step_id"] for row in predictions["p3"]))
    write_json(output / "metrics.json", summary)
    write_jsonl(output / "scored_predictions.jsonl", (row for values in rows.values() for row in values))
    write_jsonl(output / "errors.jsonl", (row for values in rows.values() for row in values if not row["joint_correct"]))
    with (output / "metrics.csv").open("x", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["method", "n", "agent", "step", "joint", "p50_ms", "p95_ms"])
        writer.writeheader()
        writer.writerows(dict(method=method, **values) for method, values in metrics.items())
    print(json.dumps(summary, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("prepare", "run", "worker", "score"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--plan", type=Path)
    parser.add_argument("--plan-sha256")
    parser.add_argument("--split", choices=("dev", *HELDOUT), default="dev")
    parser.add_argument("--dev-metrics", type=Path)
    parser.add_argument("--arm", choices=("stock", "p3"))
    parser.add_argument("--port", type=int)
    args = parser.parse_args()
    output = args.output.resolve()
    if args.phase == "prepare":
        prepare(output, args.split, args.dev_metrics)
    elif args.phase == "run":
        supervise(args.plan.resolve(), output, args.plan_sha256)
    elif args.phase == "worker":
        worker(args.plan.resolve(), output, args.arm, args.port)
    else:
        score(args.plan.resolve(), output)


if __name__ == "__main__":
    main()
