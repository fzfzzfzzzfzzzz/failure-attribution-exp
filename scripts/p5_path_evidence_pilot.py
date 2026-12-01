"""Compare excerpt review with a short appendix from discriminating graph paths."""

import argparse
from collections import Counter
import csv
import json
from pathlib import Path
import time

import p5_context_pilot as prior
from fa_exp.eval.score import score_pair
from fa_exp.io import digest, read_json, read_jsonl, sha256_file, write_json, write_jsonl
from fa_exp.models.kev import KevSystemOne
from fa_exp.prompts.build import Encoder
from fa_exp.security import install_audit_guard, landlock_read_allowlist, system_read_paths
from p2_common import body_hash, public_actor
from p3f_common import OUT, ROOT, frozen
from p5_edge_pilot import TAG, percentile, verify_response
from p5_graph import STATE_BOUNDARY, dependency_edges, propagation_scores, symptom_anchor, visible_steps
from p5_path_evidence import APPENDIX_BUDGET, path_details
from p5_raw_edges import raw_graph
from p5_same_size_pilot import SPLITS, matched_requests
from p5_union_pilot import BUDGET, MARGIN, PROTECT, SWITCH, candidate_pools, choose_review, supported_paths


PREVIOUS = ROOT / "results/p5_context_v1"
METHODS = ("p3_kev", "excerpt_review", "path_review")
GATE = "path review Step strictly higher and Joint not lower than excerpt review and P3"


def source_hashes():
    names = (Path(__file__).name, "p5_path_evidence.py")
    return {**prior.source_hashes(), **{name: sha256_file(ROOT / "scripts" / name) for name in names}}


def validate(plan):
    if (plan["source"] != source_hashes() or plan["p3_protocol_hash"] != digest(frozen())
            or plan["gate_rule"] != GATE or (plan["split"] != "dev" and not plan["heldout_allowed"])):
        raise ValueError("public plan or experiment code does not match the frozen protocol")


def review_inputs(case, answer, encoder):
    base, probabilities = answer["choice"], answer["probabilities"]
    candidates = sorted(case["request"]["questions"]["decisive_step"]["criteria"], key=lambda step: step != base)
    visible = visible_steps(case["request"], case["headers"])
    anchor = symptom_anchor(visible)
    task = case["request"]["state"].split(STATE_BOUNDARY, 1)[0].removeprefix("Task:\n")
    steps, links = raw_graph(case, visible, dependency_edges(visible), task)
    scores, paths = propagation_scores(steps, links, anchor, weighted=True)
    concrete = supported_paths(candidates, links, paths, anchor)
    pools, route = candidate_pools(candidates, probabilities, scores, concrete, base)
    if (pools, route) != (case["fixed_pools"], case["fixed_route"]):
        raise ValueError("candidate pool or review route differs from the frozen run")
    if route != "review":
        return {}, None

    matched, _ = matched_requests(task, steps, anchor, pools, concrete, encoder)
    excerpt = matched["union_review"]
    if case.get("excerpt_sha256") and body_hash(excerpt) != case["excerpt_sha256"]:
        raise ValueError("baseline excerpt differs from the frozen run")
    start = time.perf_counter_ns()
    path_request, details = path_details(task, case["raw_steps"], steps, pools["union"], concrete, excerpt, encoder)
    details["assembly_ms"] = (time.perf_counter_ns() - start) / 1e6
    return dict(excerpt_review=excerpt, path_review=path_request), details


def prepare(output, split, dev_metrics):
    protocol = frozen()
    protocol_hash = digest(protocol)
    if split != "dev":
        gate = read_json(dev_metrics) if dev_metrics else {}
        if (not gate.get("heldout_allowed") or gate["split"] != "dev" or gate["gate_rule"] != GATE
                or gate["p3_protocol_hash"] != protocol_hash or gate["source"] != source_hashes()):
            raise ValueError("development result did not authorize a held-out run")
        old_plan, archived = prior.prior_cases(split)
    else:
        path = PREVIOUS / "dev_inputs/plan.json"
        old_plan = read_json(path)
        status, archived = prior.sealed_run(PREVIOUS / "dev_run")
        if (old_plan["split"] != "dev" or old_plan["source"] != prior.source_hashes()
                or status["plan_sha256"] != sha256_file(path) or old_plan["p3_protocol_hash"] != protocol_hash):
            raise ValueError("previous development baseline failed verification")

    encoder = Encoder(ROOT / protocol["prompt_config"]["tokenizer_json"])
    cases, preflight = [], []
    for old_case in old_plan["cases"]:
        row = archived[old_case["trace_id"]]
        case = {**old_case, "fixed_route": row["route"], "fixed_pools": row["candidate_pools"]}
        if split == "dev" and row["route"] == "review":
            case["excerpt_sha256"] = body_hash(row["review_calls"]["excerpt_review"]["request"])
        requests, details = review_inputs(case, row["response"]["answers"]["decisive_step"], encoder)
        if requests:
            case["excerpt_sha256"] = body_hash(requests["excerpt_review"])
            case["path_sha256"] = body_hash(requests["path_review"])
            del details["assembly_ms"]
            preflight.append(dict(trace_id=case["trace_id"], **details))
        cases.append(case)
    plan = dict(split=split, tag=TAG, cases=cases, source=source_hashes(), checkpoint=old_plan["checkpoint"],
                p3_protocol_hash=protocol_hash, gate_rule=GATE, heldout_allowed=split != "dev",
                dev_metrics_sha256=sha256_file(dev_metrics) if dev_metrics else None,
                budget=BUDGET, appendix_budget=APPENDIX_BUDGET, protect_probability=PROTECT,
                switch_probability=SWITCH, switch_margin=MARGIN)
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / "plan.json", plan)
    write_json(output / "path_details.json", preflight)
    print(json.dumps(dict(split=split, n=len(cases), review=len(preflight),
                          changed=sum(bool(row["added"]) for row in preflight),
                          plan_sha256=sha256_file(output / "plan.json"))))


def infer(case, client, encoder, plan, index):
    start = time.perf_counter_ns()
    base_response = client.predict(case["request"])
    base_ms = (time.perf_counter_ns() - start) / 1e6
    verify_response(base_response, plan, "p3")
    answer = base_response["answers"]["decisive_step"]
    base = answer["choice"]
    if (base != case["fixed_pools"]["kev_top1"][0] or body_hash(case["request"]) != case["sha256"]
            or base_response["usage"]["input_tokens"] != case["input_tokens"]):
        raise ValueError("fresh base request or prediction differs from the frozen baseline")
    actors = {step["step_id"]: public_actor(step["agent_id"]) for step in case["headers"]}

    def prediction(step, latency):
        return dict(pred_step_id=step, pred_agent_id=actors[step], valid_output=True, latency_ms=latency)

    start = time.perf_counter_ns()
    requests, details = review_inputs(case, answer, encoder)
    setup_ms = (time.perf_counter_ns() - start) / 1e6
    methods = {"p3_kev": prediction(base, base_ms)}
    calls, sources, measured = {}, {}, {}
    order = METHODS[1:] if index % 2 == 0 else tuple(reversed(METHODS[1:]))
    if requests and body_hash(requests["path_review"]) != case["path_sha256"]:
        raise ValueError("live evidence appendix differs from the frozen public input")
    for method in order:
        if not requests:
            methods[method] = prediction(base, base_ms + setup_ms)
            continue
        req = requests[method]
        key = body_hash(req)
        if key not in measured:
            start = time.perf_counter_ns()
            response = client.predict(req)
            call_ms = (time.perf_counter_ns() - start) / 1e6
            verify_response(response, plan, "p3")
            expected = details["before_tokens" if method == "excerpt_review" else "after_tokens"]
            if response["usage"]["input_tokens"] != expected or expected > BUDGET:
                raise ValueError("model token accounting differs or exceeds the budget")
            calls[method] = dict(request=req, response=response, call_ms=call_ms)
            measured[key] = method
        sources[method] = measured[key]
        result = calls[measured[key]]
        verdict = result["response"]["answers"]["decisive_step"]
        extra_ms = details["assembly_ms"] if method == "excerpt_review" else 0
        methods[method] = prediction(choose_review(base, verdict), base_ms + setup_ms - extra_ms + result["call_ms"])
    return dict(trace_id=case["trace_id"], subset=case["subset"], group_id=case["group_id"],
                request_sha256=case["sha256"], route=case["fixed_route"], candidate_pools=case["fixed_pools"],
                methods=methods, response=base_response, review_calls=calls, review_call_source=sources,
                path_details=details)


def worker(plan_path, output, port):
    plan = read_json(plan_path)
    validate(plan)
    encoder = Encoder(ROOT / frozen()["prompt_config"]["tokenizer_json"])
    install_audit_guard(ROOT)
    isolation = landlock_read_allowlist(system_read_paths() + [ROOT / "src", ROOT / "scripts",
        ROOT / ".cache/huggingface", plan_path, output], required=True)
    client = KevSystemOne(f"http://127.0.0.1:{port}", timeout=90)
    warm = client.predict(dict(model="kev-4b", state="The worker reported two records when asked for three.", questions={
        "decisive_step": dict(type="choice", instructions="Select the decisive error step.",
                              criteria={"s0001": "Planner requests three", "s0002": "Worker reports two"})}))
    verify_response(warm, plan, "p3")
    write_json(output / "warmup.json", dict(response=warm, isolation=isolation))
    with (output / "predictions.jsonl").open("x", encoding="utf-8") as stream:
        for i, case in enumerate(plan["cases"]):
            row = infer(case, client, encoder, plan, i)
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
            stream.flush()
            print(f"{i+1}/{len(plan['cases'])} {case['trace_id']} {row['route']}", flush=True)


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
    validate(plan)
    if sha256_file(plan_path) != expected_sha:
        raise ValueError("public plan hash differs")
    output.mkdir(parents=True, exist_ok=False)
    port = frozen()["config"]["service_port"]
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": "0", "OMP_NUM_THREADS": "8", "PYTHONUNBUFFERED": "1"}
    status = dict(status="stopped_with_error", plan_sha256=expected_sha, split=plan["split"])

    def stop(sig, _frame):
        raise SystemExit(f"supervisor received signal {sig}")

    for sig in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP, signal.SIGALRM):
        signal.signal(sig, stop)
    signal.alarm(1800 if plan["split"] == "dev" else 7200)
    try:
        with (ROOT / ".cache/p2_gpu0.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            for i in range(2):
                processes = subprocess.check_output(["nvidia-smi", "--query-compute-apps=pid",
                    "--format=csv,noheader"], text=True, timeout=10).strip()
                gpus = gpu_rows()
                if processes or not all(int(row[2]) >= 21000 and int(row[3]) <= 5 for row in gpus):
                    raise RuntimeError("host has active GPU work")
                if i == 0:
                    time.sleep(4)
            uuid = next(row[1] for row in gpus if row[0] == "0")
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
                    child = spawn([sys.executable, str(Path(__file__).resolve()), "worker", "--plan", str(plan_path),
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
        status.update(utc=utc(), own_live_children=[child.pid for child in children if child.poll() is None])
        write_json(output / "status.json", status)
        write_json(output / "gpu_after.json", dict(utc=utc(), gpus=gpu_rows(), own_live_children=status["own_live_children"]))


def score(plan_path, output):
    plan = read_json(plan_path)
    validate(plan)
    status, rows = prior.sealed_run(output)
    ids = [case["trace_id"] for case in plan["cases"]]
    if list(rows) != ids or status["plan_sha256"] != sha256_file(plan_path):
        raise ValueError("prediction set, order or plan changed")
    labels = {r["trace_id"]: {key: r[key] for key in ("gold_step_ids", "gold_agent_ids")}
              for r in read_jsonl(OUT / "evaluation" / TAG / plan["split"] / "scored_predictions.jsonl")}
    metrics, scored = {}, {}
    for method in METHODS:
        records = [dict(trace_id=key, method=method, **rows[key]["methods"][method], **labels[key],
                        **score_pair(rows[key]["methods"][method], labels[key])) for key in ids]
        times = [r["latency_ms"] for r in records]
        metrics[method] = dict(n=len(records), **{axis: sum(r[axis + "_correct"] for r in records) / len(records)
                                               for axis in ("agent", "step", "joint")},
                               p50_ms=percentile(times, .50), p95_ms=percentile(times, .95))
        scored[method] = records
    final = metrics["path_review"]
    allowed = plan["split"] == "dev" and all(final["step"] > metrics[m]["step"] and final["joint"] >= metrics[m]["joint"]
                                            for m in METHODS[:2])
    paired = {}
    for key, row in rows.items():
        if row["route"] != "review":
            continue
        gold = set(labels[key]["gold_step_ids"])
        choices = {}
        for method, source in row["review_call_source"].items():
            call = row["review_calls"][source]
            answer = call["response"]["answers"]["decisive_step"]
            probabilities = answer["probabilities"]
            ranks = sorted(probabilities, key=probabilities.get, reverse=True)
            selected = row["methods"][method]["pred_step_id"]
            choices[method] = dict(top=answer["choice"], top_p=probabilities[answer["choice"]],
                                   margin=probabilities[ranks[0]] - probabilities[ranks[1]],
                                   top_correct=answer["choice"] in gold, final=selected, final_correct=selected in gold,
                                   gold_ranks={step: ranks.index(step) + 1 for step in sorted(gold & probabilities.keys())},
                                   call_ms=call["call_ms"])
        paired[key] = dict(**choices, **row["path_details"])
    changes = {m: {axis: dict(
        improved=sum(new[axis + "_correct"] and not old[axis + "_correct"] for old, new in zip(scored[m], scored["path_review"], strict=True)),
        regressed=sum(old[axis + "_correct"] and not new[axis + "_correct"] for old, new in zip(scored[m], scored["path_review"], strict=True)))
        for axis in ("step", "joint")} for m in METHODS[:2]}
    summary = dict(split=plan["split"], source=plan["source"], p3_protocol_hash=plan["p3_protocol_hash"],
                   gate_rule=GATE, heldout_allowed=allowed, metrics=metrics, changes=changes,
                   routes=dict(Counter(r["route"] for r in rows.values())),
                   review_top_correct={m: sum(r[m]["top_correct"] for r in paired.values()) for m in METHODS[1:]},
                   changed_contexts=sum(bool(r["added"]) for r in paired.values()),
                   evidence_kinds=dict(Counter(d["kind"] for r in paired.values() for d in r["added"])),
                   actual_review_calls=sum(len(r["review_calls"]) for r in rows.values()))
    write_json(output / "metrics.json", summary)
    write_json(output / "paired_reviews.json", paired)
    write_jsonl(output / "scored_predictions.jsonl", (r for records in scored.values() for r in records))
    write_jsonl(output / "errors.jsonl", (r for records in scored.values() for r in records if not r["joint_correct"]))
    with (output / "metrics.csv").open("x", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["method", "n", "agent", "step", "joint", "p50_ms", "p95_ms"])
        writer.writeheader()
        writer.writerows(dict(method=m, **r) for m, r in metrics.items())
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
