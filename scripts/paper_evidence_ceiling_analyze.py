"""Verify a completed native evidence assay, then score independently frozen reading policies."""

import argparse
import hashlib
from itertools import combinations
import json
import math
from pathlib import Path
from statistics import median

from paper_evidence_ceiling_score import DEFAULT_LABELS, ROOT, fraction, records, score


TAG = "lr2e-5_s42"


def require(check, message):
    if not check:
        raise ValueError(message)


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def file_hash(path):
    hasher = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            hasher.update(block)
    return hasher.hexdigest()


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2) + "\n", encoding="utf-8")


def write_rows(path, rows):
    with path.open("w", encoding="utf-8") as stream:
        for row in rows:
            print(json.dumps(row, ensure_ascii=False, allow_nan=False), file=stream)


def unique(rows, key):
    table = {}
    for row in rows:
        identity = row[key]
        require(identity not in table, f"Duplicate {key}: {identity}")
        table[identity] = row
    return table


def key_of(trace_id, subset):
    require(isinstance(subset, list) and len(set(subset)) == len(subset), f"Invalid subset for {trace_id}")
    return trace_id, frozenset(subset)


def verify_prediction(native, case, mapped, plan, criteria):
    cid = case["trace_id"]
    req = case["request"]
    body_hash = hashlib.sha256(json.dumps(req, ensure_ascii=False).encode()).hexdigest()
    require(case["request_sha256"] == body_hash, f"Body hash mismatch for {cid}")
    require(list(req["questions"]["decisive_step"]["criteria"]) == criteria, f"Changed candidate order at {cid}")
    response = native["response"]
    identity = response["provenance"]["checkpoint_identity"]
    require(identity.get("tag") == TAG and identity.get("protocol_hash") == plan["p3_protocol_hash"],
            f"Checkpoint/protocol mismatch for {cid}")
    require(all(identity.get(k) == v for k, v in plan["checkpoint"].items()), f"Checkpoint weights mismatch at {cid}")
    require(identity.get("merge") is False and identity.get("temperature") == 1.0, f"Wrong inference mode for {cid}")
    digest = hashlib.sha256(json.dumps(identity, ensure_ascii=False, sort_keys=True,
                                       separators=(",", ":")).encode()).hexdigest()
    require(response["provenance"]["model_revision"] == "formal-p3@" + digest, f"Revision mismatch for {cid}")
    if "public_request_sha256" in response:
        require(response["public_request_sha256"] == body_hash, f"Echoed request hash mismatch at {cid}")
    tokens = response["usage"]["input_tokens"]
    require(type(tokens) is int and 0 < tokens == case["input_tokens"] <= plan["budget"], f"Token mismatch at {cid}")
    answer = response["answers"]["decisive_step"]
    choice = answer["choice"]
    probs = answer["probabilities"]
    require(choice in criteria and set(probs) == set(criteria), f"Invalid answer candidates at {cid}")
    require(all(math.isfinite(v) and 0 <= v <= 1 for v in probs.values()), f"Invalid probabilities at {cid}")
    require(abs(sum(probs.values()) - 1) < .02 and probs[choice] == max(probs.values()),
            f"Invalid native choice distribution at {cid}")
    elapsed = native["latency_ms"]
    require(math.isfinite(elapsed) and elapsed >= 0, f"Invalid request latency at {cid}")
    return dict(case_id=cid, trace_id=mapped["trace_id"], subset=mapped["subset"], choice=choice,
                probabilities=probs, request_sha256=body_hash, input_tokens=tokens, latency_ms=elapsed,
                checkpoint_revision=response["provenance"]["model_revision"])


def public_inputs(directory, requests_path):
    freeze = read(directory / "freeze.json")
    for filename, path in (("public_requests.json", requests_path), ("case_map.jsonl", directory / "case_map.jsonl"),
                           ("public_plan.jsonl", directory / "public_plan.jsonl")):
        require(file_hash(path) == freeze["files"][filename], f"Frozen public input changed: {filename}")
    plan = read(requests_path)
    require(plan["tag"] == TAG, "Unexpected checkpoint tag")
    selected = read(ROOT / "results/p3_formal_v1/selection.json")["checkpoints"][TAG]
    require(plan["checkpoint"] == selected, "Plan weights differ from formal P3 selection")
    traces = unique(records(directory / "public_plan.jsonl"), "trace_id")
    mapping = unique(records(directory / "case_map.jsonl"), "case_id")
    cases = unique(plan["cases"], "trace_id")
    require(cases and set(cases) == set(mapping), "Request and mapping case IDs differ")
    expected = set()
    for tid, trace in traces.items():
        actions = [a["id"] for a in trace["actions"]]
        require(len(set(actions)) == len(actions), f"Duplicate action for {tid}")
        expected.update((tid, frozenset(s)) for k in range(3) for s in combinations(actions, k))
    mapped = {key_of(row["trace_id"], row["subset"]) for row in mapping.values()}
    require(len(mapped) == len(mapping) and mapped == expected, "Mapping differs from planned subset grid")
    require(len(cases) == freeze["observations"] and len(traces) == freeze["traces"], "Frozen counts differ")
    for cid, case in cases.items():
        raw = case["request"]
        encoded = json.dumps(raw, ensure_ascii=False).encode()
        require(hashlib.sha256(encoded).hexdigest() == case["request_sha256"], f"Frozen body hash mismatch for {cid}")
        require(type(case["input_tokens"]) is int and 0 < case["input_tokens"] <= plan["budget"], f"Invalid token budget for {cid}")
        criteria = traces[mapping[cid]["trace_id"]]["criteria"]
        require(list(raw["questions"]["decisive_step"]["criteria"]) == criteria, f"Frozen candidate order mismatch at {cid}")
    return plan, traces, mapping, cases


def collect(directory, requests_path, shards):
    plan, traces, mapping, cases = public_inputs(directory, requests_path)
    verified = {}
    inputs = []
    for shard_path, run in shards:
        shard = plan if shard_path == requests_path else read(shard_path)
        require(all(shard[k] == plan[k] for k in ("tag", "checkpoint", "p3_protocol_hash", "budget")),
                "Shard checkpoint/protocol/budget differs from primary plan")
        status = read(run / "status.json")
        pred_path = run / "predictions.jsonl"
        require(status["status"] == "completed_model_calls" and status["plan_sha256"] == file_hash(shard_path)
                and status["prediction_sha256"] == file_hash(pred_path), f"Invalid run receipt for {run}")
        require(not status.get("own_live_children"), f"Runner still has active children in {run}")
        if "cases" in status:
            require(status["cases"] == len(shard["cases"]), f"Run count differs for {run}")
        for native, case in zip(records(pred_path), shard["cases"], strict=True):
            cid = case["trace_id"]
            require(cid not in verified and native["trace_id"] == cid and cid in cases,
                    f"Native case ID, order or uniqueness mismatch at {cid}")
            require(case == cases[cid], f"Shard request differs from full plan for {cid}")
            item = mapping[cid]
            verified[cid] = verify_prediction(native, case, item, plan, traces[item["trace_id"]]["criteria"])
        inputs.append(dict(plan_sha256=status["plan_sha256"], prediction_sha256=status["prediction_sha256"],
                           status_sha256=file_hash(run / "status.json"), cases=len(shard["cases"])))
    require(set(verified) == set(cases), "Native predictions do not cover all frozen cases")
    revisions = {row["checkpoint_revision"] for row in verified.values()}
    require(len(revisions) == 1, "Checkpoint identity changed within assay")
    write_rows(directory / "results.jsonl", (verified[key] for key in cases))
    receipt = dict(cases=len(cases), traces=len(traces), native_runs=inputs, checkpoint=plan["checkpoint"],
                   checkpoint_revision=next(iter(revisions)), request_plan_sha256=file_hash(requests_path),
                   freeze_sha256=file_hash(directory / "freeze.json"),
                   public_plan_sha256=file_hash(directory / "public_plan.jsonl"),
                   mapping_sha256=file_hash(directory / "case_map.jsonl"), results_sha256=file_hash(directory / "results.jsonl"))
    write_json(directory / "collection.json", receipt)
    return receipt


def summarize(rows):
    n = len(rows)
    counts = {key: fraction(sum(r[key] for r in rows), n) for key in
              ("baseline_hit", "one_hit", "two_hit", "needs_two", "rescued", "static_hit", "dynamic_hit")}
    different = [r for r in rows if r["different_second"]]
    wins = sum(r["dynamic_hit"] and not r["static_hit"] for r in rows)
    losses = sum(r["static_hit"] and not r["dynamic_hit"] for r in rows)
    audit_counts = None
    if rows and "strict_observed_branch" in rows[0]:
        audit_counts = dict(
            strict_observed=sum(r["strict_observed_branch"] for r in rows),
            strict_any_menu=sum(r["strict_any_menu"] for r in rows),
            strict_any_menu_and_needs_two=sum(r["strict_any_menu"] and r["needs_two"] for r in rows),
            strict_observed_and_dynamic_only=sum(r["strict_observed_branch"] and r["dynamic_hit"] and not r["static_hit"]
                                                 for r in rows))
    return dict(n=n, groups=len({r["group_id"] for r in rows}), **counts,
                blind_branch_counts=audit_counts,
                dynamic_only=wins, static_only=losses, net_dynamic_minus_static=fraction(wins - losses, n),
                different_second=len(different), different_static_correct=sum(r["static_hit"] for r in different),
                different_dynamic_correct=sum(r["dynamic_hit"] for r in different),
                terminal_model_calls_per_policy=n,
                traces_with_equal_terminal_tokens=sum(r["static_input_tokens"] == r["dynamic_input_tokens"] for r in rows),
                terminal_input_tokens={p:sum(r[p + "_input_tokens"] for r in rows) for p in ("static","dynamic")},
                incremental_input_tokens_vs_baseline={p:sum(r[p + "_input_tokens"] - r["baseline_tokens"] for r in rows)
                                                      for p in ("static","dynamic")},
                terminal_median_latency_ms={p:median(r[p + "_latency_ms"] for r in rows) if n else None
                                            for p in ("static","dynamic")})


def analyze(directory, decisions_path, labels, expected_decision_hash=None):
    receipt = read(directory / "collection.json")
    require(receipt["results_sha256"] == file_hash(directory / "results.jsonl")
            and receipt["public_plan_sha256"] == file_hash(directory / "public_plan.jsonl"),
            "Scoring inputs have changed since collection")
    plans = unique(records(directory / "public_plan.jsonl"), "trace_id")
    decisions = unique(records(decisions_path), "trace_id")
    require(plans.keys() == decisions.keys(), "Decision trace set differs from public plan")
    decision_hash = file_hash(decisions_path)
    if expected_decision_hash:
        require(decision_hash == expected_decision_hash, "Decisions differ from pre-outcome seal")
    first_stage = decisions_path.parent / "branch_audit_stage1.jsonl"
    if first_stage.exists():
        initial = unique(records(first_stage), "trace_id")
        require(initial.keys() == decisions.keys() and all(initial[k]["static_pair"] == decisions[k]["static_pair"]
                for k in initial), "Static decisions differ from first-stage record")
    audit = None
    audit_metadata = decisions_path.parent / "branch_audit_metadata.json"
    if audit_metadata.is_file():
        sealed = read(audit_metadata)
        for name, sha in sealed["hashes"].items():
            require(file_hash(decisions_path.parent / name) == sha, f"Blind audit hash mismatch: {name}")
        audit = unique(records(decisions_path.parent / "branch_audit.jsonl"), "trace_id")
        require(audit.keys() == decisions.keys(), "Blind audit coverage differs from decisions")
    observations = {key_of(r["trace_id"], r["subset"]):r for r in records(directory / "results.jsonl")}
    chosen = {}
    for tid, decision in decisions.items():
        static, dynamic = decision["static_pair"], decision["dynamic_pair"]
        size = min(2, len(plans[tid]["actions"]))
        require(len(static) == len(dynamic) == size and static[:1] == dynamic[:1], f"Mismatched reading budgets or first action at {tid}")
        if audit is not None:
            require(audit[tid]["static_pair"] == static and audit[tid]["dynamic_pair"] == dynamic
                    and audit[tid]["stratum"] == plans[tid]["stratum"], f"Blind audit row differs for {tid}")
        chosen[tid] = [observations[key_of(tid, pair)] for pair in (static, dynamic)]
    overall = score(directory, labels)
    require(not overall["n_incomplete"], "Incomplete traces in a previously verified native panel")
    rows = []
    for case in records(directory / "per_trace.jsonl"):
        tid = case["trace_id"]
        static, dynamic = chosen[tid]
        gold = case["gold_choices"]
        rows.append(dict(trace_id=tid, group_id=plans[tid]["group_id"], stratum=plans[tid]["stratum"],
                         baseline_hit=case["baseline_hit"], one_hit=case["hit_at_most"][1],
                         two_hit=case["hit_at_most"][2], needs_two=case["needs_two"], rescued=case["rescued_within_two"],
                         **{p + "_pair":decisions[tid][p + "_pair"] for p in ("static","dynamic")},
                         different_second=decisions[tid]["static_pair"] != decisions[tid]["dynamic_pair"],
                         static_choice=static["choice"], dynamic_choice=dynamic["choice"],
                         static_hit=static["choice"] in gold, dynamic_hit=dynamic["choice"] in gold,
                         baseline_tokens=observations[key_of(tid, [])]["input_tokens"],
                         static_input_tokens=static["input_tokens"], dynamic_input_tokens=dynamic["input_tokens"],
                         static_latency_ms=static["latency_ms"], dynamic_latency_ms=dynamic["latency_ms"]))
        if audit is not None:
            rows[-1].update(strict_observed_branch=audit[tid]["strict_observed_branch"],
                            strict_any_menu=audit[tid]["retrospective_full_menu"]["confirmed_strict_opportunity"],
                            blind_branch_category=audit[tid]["category"])
    report = dict(all=summarize(rows), by_stratum={s:summarize([r for r in rows if r["stratum"] == s])
                  for s in sorted({r["stratum"] for r in rows})}, decisions_sha256=decision_hash,
                  static_decisions_sha256=file_hash(first_stage) if first_stage.exists() else None,
                  blind_audit_metadata_sha256=file_hash(audit_metadata) if audit_metadata.exists() else None,
                  results_sha256=receipt["results_sha256"], labels_sha256=file_hash(labels),
                  cost_scope="Cost sums refer to final native subset requests only. Reading, selection, and earlier rounds are excluded.")
    write_rows(directory / "policy_per_trace.jsonl", rows)
    write_json(directory / "stratified_summary.json", report)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    check_cmd = modes.add_parser("check-plan")
    check_cmd.add_argument("--assay-dir", type=Path, required=True)
    collect_cmd = modes.add_parser("collect")
    collect_cmd.add_argument("--assay-dir", type=Path, required=True)
    collect_cmd.add_argument("--requests", type=Path)
    inputs = collect_cmd.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--native-dir", type=Path)
    inputs.add_argument("--shard", nargs=2, type=Path, action="append", metavar=("PLAN","NATIVE_DIR"))
    analyze_cmd = modes.add_parser("analyze")
    analyze_cmd.add_argument("--assay-dir", type=Path, required=True)
    analyze_cmd.add_argument("--decisions", type=Path, required=True)
    analyze_cmd.add_argument("--expected-decisions-sha256")
    analyze_cmd.add_argument("--labels", type=Path, default=DEFAULT_LABELS)
    args = parser.parse_args()
    if args.mode == "check-plan":
        _, traces, _, cases = public_inputs(args.assay_dir, args.assay_dir / "public_requests.json")
        output = dict(traces=len(traces), cases=len(cases), status="verified_public_inputs")
    elif args.mode == "collect":
        requests_path = args.requests or args.assay_dir / "public_requests.json"
        output = collect(args.assay_dir, requests_path, args.shard or [(requests_path, args.native_dir)])
    else:
        output = analyze(args.assay_dir, args.decisions, args.labels, args.expected_decisions_sha256)
    print(json.dumps(output, ensure_ascii=False, indent=2))
