"""Compare fixed Kev candidate reviews with longer excerpts of the same evidence."""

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
from p5_graph import STATE_BOUNDARY, dependency_edges, propagation_scores, symptom_anchor, visible_steps
from p5_raw_edges import raw_graph
from p5_same_size_pilot import SPLITS, matched_requests, source_hashes as matching_hashes
from p5_union_pilot import BUDGET, candidate_pools, choose_review, review_request, supported_paths


UNION = ROOT / "results/p5_union_v1"
MATCHED = ROOT / "results/p5_same_size_v1"
METHODS = ("p3_kev", "excerpt_review", "expanded_review")
GATE = "expanded review Step strictly higher and Joint not lower than excerpt review and P3"


def source_hashes():
    return {**matching_hashes(), Path(__file__).name: sha256_file(__file__)}


def sealed_run(path):
    status = read_json(path / "status.json")
    pred = path / "predictions.jsonl"
    if (status["status"] != "completed_model_calls" or status["own_live_children"]
            or status["prediction_sha256"] != sha256_file(pred)):
        raise ValueError(f"archived predictions failed verification: {path}")
    return status, {row["trace_id"]: row for row in read_jsonl(pred)}


def prior_cases(split):
    prefix = SPLITS[split]
    root = MATCHED if split == "dev" else UNION
    path = root / f"{prefix}_inputs/plan.json"
    status, rows = sealed_run(root / f"{prefix}_run")
    plan = read_json(path)
    if (status["plan_sha256"] != sha256_file(path) or plan["p3_protocol_hash"] != digest(frozen())
            or plan["split"] != split or plan["tag"] != TAG):
        raise ValueError(f"archived plan failed verification: {split}")
    return plan, rows


def prepare(output, split, dev_metrics):
    if split != "dev":
        if dev_metrics is None:
            raise ValueError("held-out preparation requires the development result")
        gate = read_json(dev_metrics)
        if (not gate["heldout_allowed"] or gate["split"] != "dev" or gate["gate_rule"] != GATE
                or gate["p3_protocol_hash"] != digest(frozen()) or gate["source"] != source_hashes()):
            raise ValueError("development result did not authorize a held-out run")
    prior, rows = prior_cases(split)
    cases = []
    for case in prior["cases"]:
        row = rows[case["trace_id"]]
        cases.append(dict(**case, fixed_route=row["route"], fixed_pools=row["candidate_pools"]))
    plan = dict(split=split, cases=cases, tag=TAG, checkpoint=prior["checkpoint"], source=source_hashes(),
                p3_protocol_hash=prior["p3_protocol_hash"], gate_rule=GATE, heldout_allowed=split != "dev",
                dev_metrics_sha256=sha256_file(dev_metrics) if dev_metrics else None)
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / "plan.json", plan)
    print(json.dumps(dict(split=split, n=len(cases), plan_sha256=sha256_file(output / "plan.json"))))


def clip(text, tokens, cap, encoder):
    if len(tokens) <= cap:
        return text
    return encoder.text(tokens[:cap//2]) + "\n[excerpt]\n" + encoder.text(tokens[-cap//2:])


def expand_candidates(excerpt, steps, pool, fallback_cap, encoder):
    """Replace only clipped candidate spans. Keep all other request bytes fixed."""
    original_state = excerpt["state"]
    initial_cap = fallback_cap or 420
    clipped = {}
    for step in steps:
        if step.id not in pool:
            continue
        tokens = encoder.ids(step.text)
        if len(tokens) <= initial_cap:
            continue
        short = clip(step.text, tokens, initial_cap, encoder)
        header = f"{step.id} | Agent {step.actor}\n"
        marker = header + short + "\n\n"
        if original_state.count(marker) != 1:
            raise ValueError(f"could not identify the original excerpt for {step.id}")
        clipped[step.id] = (step.text, tokens, header, marker)
    before = encoder.count_request(excerpt)
    best, best_cap = excerpt, initial_cap
    low = initial_cap + 1
    high = min(BUDGET, max((len(tokens) for _, tokens, _, _ in clipped.values()), default=initial_cap))
    while low <= high:
        cap = (low + high) // 2
        state = original_state
        for text, tokens, header, marker in clipped.values():
            state = state.replace(marker, header + clip(text, tokens, cap, encoder) + "\n\n", 1)
        request = {**excerpt, "state": state}
        if encoder.count_request(request) <= BUDGET:
            best, best_cap = request, cap
            low = cap + 1
        else:
            high = cap - 1
    details = {key: dict(raw_tokens=len(tokens), old_cap=initial_cap, expanded_cap=best_cap,
                         full=best_cap >= len(tokens))
               for key, (_, tokens, _, _) in clipped.items()}
    return best, dict(before_tokens=before, after_tokens=encoder.count_request(best), candidates=details,
                      changed=best != excerpt)


def review_inputs(case, answer, encoder):
    base = answer["choice"]
    probabilities = answer["probabilities"]
    candidates = sorted(case["request"]["questions"]["decisive_step"]["criteria"], key=lambda step: step != base)
    visible = visible_steps(case["request"], case["headers"])
    anchor = symptom_anchor(visible)
    task = case["request"]["state"].split(STATE_BOUNDARY, 1)[0].removeprefix("Task:\n")
    steps, links = raw_graph(case, visible, dependency_edges(visible), task)
    scores, paths = propagation_scores(steps, links, anchor, weighted=True)
    concrete = supported_paths(candidates, links, paths, anchor)
    pools, route = candidate_pools(candidates, probabilities, scores, concrete, base)
    if (pools, route) != (case["fixed_pools"], case["fixed_route"]):
        raise ValueError("candidate pools or review routing changed from the archived run")
    if route != "review":
        return {}, None
    matched, cap = matched_requests(task, steps, anchor, pools, concrete, encoder)
    excerpt = matched["union_review"]
    start = time.perf_counter_ns()
    expanded, details = expand_candidates(excerpt, steps, pools["union"], cap, encoder)
    details["expansion_ms"] = (time.perf_counter_ns() - start) / 1e6
    return dict(excerpt_review=excerpt, expanded_review=expanded), details


def audit_four(output):
    source = read_json(MATCHED / "audit/nine_cases.json")
    clipped = [row for row in source["cases"] if row["target_excerpt_clipped"]]
    if len(clipped) != 4:
        raise ValueError("expected four archived clipped cases")
    encoder = Encoder(ROOT / frozen()["prompt_config"]["tokenizer_json"])
    groups = {split: prior_cases(split) for split in {row["split"] for row in clipped}}
    audit = []
    for row in clipped:
        plan, archived = groups[row["split"]]
        key = row["trace_id"]
        old = archived[key]
        case = next(c for c in plan["cases"] if c["trace_id"] == key)
        inputs, expansion = review_inputs(dict(**case, fixed_route=old["route"], fixed_pools=old["candidate_pools"]),
                                          old["response"]["answers"]["decisive_step"], encoder)
        target = row["target_in_union"]
        audit.append(dict(trace_id=key, split=row["split"], candidate=target, archived_rank=row["target_rank"],
                          archived_probability=row["target_p"], archived_request_tokens=row["review_tokens"],
                          current_excerpt_tokens=expansion["before_tokens"], expanded_tokens=expansion["after_tokens"],
                          candidate_expansion=expansion["candidates"].get(target),
                          same_candidates=inputs["excerpt_review"]["questions"] == inputs["expanded_review"]["questions"]))
    write_json(output, dict(analysis="offline prompt reconstruction", new_model_calls=0, cases=audit))
    print(json.dumps(audit, indent=2))


def infer(case, client, encoder, plan, index):
    start = time.perf_counter_ns()
    base_response = client.predict(case["request"])
    base_ms = (time.perf_counter_ns() - start) / 1e6
    verify_response(base_response, plan, "p3")
    if base_response["usage"]["input_tokens"] != case["input_tokens"] or body_hash(case["request"]) != case["sha256"]:
        raise ValueError("P3 did not use the frozen input")
    answer = base_response["answers"]["decisive_step"]
    base = answer["choice"]
    if base != case["fixed_pools"]["kev_top1"][0]:
        raise ValueError("fresh base prediction changed")
    actors = {step["step_id"]: public_actor(step["agent_id"]) for step in case["headers"]}

    def prediction(step, ms):
        return dict(pred_step_id=step, pred_agent_id=actors[step], valid_output=True, latency_ms=ms)

    start = time.perf_counter_ns()
    requests, details = review_inputs(case, answer, encoder)
    setup_ms = (time.perf_counter_ns() - start) / 1e6
    methods = {"p3_kev": prediction(base, base_ms)}
    calls, sources, completed = {}, {}, {}
    order = METHODS[1:] if index % 2 == 0 else tuple(reversed(METHODS[1:]))
    for method in order:
        if not requests:
            methods[method] = prediction(base, base_ms+setup_ms)
            continue
        req = requests[method]
        extra_ms = 0 if method == "expanded_review" else details["expansion_ms"]
        key = body_hash(req)
        if key not in completed:
            start = time.perf_counter_ns()
            result = client.predict(req)
            call_ms = (time.perf_counter_ns() - start) / 1e6
            verify_response(result, plan, "p3")
            if result["usage"]["input_tokens"] > BUDGET:
                raise ValueError("review input exceeded budget")
            calls[method] = dict(request=req, response=result, call_ms=call_ms)
            completed[key] = method
        original = completed[key]
        sources[method] = original
        result = calls[original]
        step = choose_review(base, result["response"]["answers"]["decisive_step"])
        methods[method] = prediction(step, base_ms+setup_ms-extra_ms+result["call_ms"])
    return dict(trace_id=case["trace_id"], subset=case["subset"], group_id=case["group_id"], route=case["fixed_route"],
                request_sha256=case["sha256"], candidate_pools=case["fixed_pools"], methods=methods,
                response=base_response, review_calls=calls, review_call_source=sources, expansion=details)


def worker(plan_path, output, port):
    protocol = frozen()
    plan = read_json(plan_path)
    if (plan["source"] != source_hashes() or plan["p3_protocol_hash"] != digest(protocol)
            or (plan["split"] != "dev" and not plan["heldout_allowed"])):
        raise ValueError("unapproved public plan")
    encoder = Encoder(ROOT / protocol["prompt_config"]["tokenizer_json"])
    install_audit_guard(ROOT)
    isolation = landlock_read_allowlist(system_read_paths() + [ROOT / "src", ROOT / "scripts",
        ROOT / ".cache/huggingface", plan_path, output], required=True)
    client = KevSystemOne(f"http://127.0.0.1:{port}", timeout=90)
    warmup = dict(model="kev-4b", state="The worker reported two records when asked for three.", questions={
        "decisive_step": dict(type="choice", instructions="Select the decisive error step.",
                              criteria={"s0001": "Planner requests three", "s0002": "Worker reports two"})})
    warm = client.predict(warmup)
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
                    child = spawn([sys.executable, "scripts/p5_context_pilot.py", "worker", "--plan", str(plan_path),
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
    plan = read_json(plan_path)
    status, rows = sealed_run(output)
    ids = [case["trace_id"] for case in plan["cases"]]
    if list(rows) != ids or status["plan_sha256"] != sha256_file(plan_path):
        raise ValueError("prediction set, order or plan changed")
    wanted = set(ids)
    labels = {row["trace_id"]: {key: row[key] for key in ("gold_agent_ids", "gold_step_ids")}
              for row in read_jsonl(OUT / "evaluation" / TAG / plan["split"] / "scored_predictions.jsonl")
              if row["trace_id"] in wanted}
    metrics, scored = {}, {}
    for method in METHODS:
        records = [dict(trace_id=key, method=method, **rows[key]["methods"][method], **labels[key],
                        **score_pair(rows[key]["methods"][method], labels[key])) for key in ids]
        times = [row["latency_ms"] for row in records]
        metrics[method] = dict(n=len(ids), **{axis: sum(row[axis+"_correct"] for row in records)/len(ids)
                                            for axis in ("agent", "step", "joint")},
                               p50_ms=percentile(times, .50), p95_ms=percentile(times, .95))
        scored[method] = records
    final = metrics["expanded_review"]
    allowed = plan["split"] == "dev" and all(final["step"] > metrics[name]["step"] and final["joint"] >= metrics[name]["joint"]
                                            for name in ("p3_kev", "excerpt_review"))
    changes = {name: {axis: dict(
        improved=sum(new[axis+"_correct"] and not old[axis+"_correct"] for old, new in
                     zip(scored[name], scored["expanded_review"], strict=True)),
        regressed=sum(old[axis+"_correct"] and not new[axis+"_correct"] for old, new in
                      zip(scored[name], scored["expanded_review"], strict=True))) for axis in ("step", "joint")}
        for name in ("p3_kev", "excerpt_review")}
    expanded = [r["expansion"] for r in rows.values() if r["expansion"] and r["expansion"]["changed"]]
    summary = dict(split=plan["split"], source=plan["source"], p3_protocol_hash=plan["p3_protocol_hash"], gate_rule=GATE,
                   heldout_allowed=allowed, metrics=metrics, changes=changes, routes=dict(Counter(r["route"] for r in rows.values())),
                   changed_contexts=len(expanded), max_added_tokens=max((e["after_tokens"]-e["before_tokens"] for e in expanded), default=0),
                   actual_review_calls=sum(len(r["review_calls"]) for r in rows.values()))
    write_json(output / "metrics.json", summary)
    write_jsonl(output / "scored_predictions.jsonl", (row for group in scored.values() for row in group))
    write_jsonl(output / "errors.jsonl", (row for group in scored.values() for row in group if not row["joint_correct"]))
    with (output / "metrics.csv").open("x", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["method", "n", "agent", "step", "joint", "p50_ms", "p95_ms"])
        writer.writeheader()
        writer.writerows(dict(method=name, **row) for name, row in metrics.items())
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("audit", "prepare", "run", "worker", "score"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--plan", type=Path)
    parser.add_argument("--plan-sha256")
    parser.add_argument("--split", choices=SPLITS, default="dev")
    parser.add_argument("--dev-metrics", type=Path)
    parser.add_argument("--port", type=int)
    args = parser.parse_args()
    if args.phase == "audit":
        audit_four(args.output.resolve())
    elif args.phase == "prepare":
        prepare(args.output.resolve(), args.split, args.dev_metrics)
    elif args.phase == "run":
        supervise(args.plan.resolve(), args.output.resolve(), args.plan_sha256)
    elif args.phase == "worker":
        worker(args.plan.resolve(), args.output.resolve(), args.port)
    else:
        score(args.plan.resolve(), args.output.resolve())
