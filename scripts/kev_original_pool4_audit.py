"""Independently replay the frozen dependency routes and the four final Kev ballots."""
import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import sqlite3
from urllib.parse import urlsplit

from kev_recursive_train_score import ROOT, TRACES, index_rows, load_reference
from kev_recursive_train_data import TRANSPORT, archived_answers
from fa_exp.io import read_json, read_jsonl, sha256_file, write_json
from fa_exp.prompts.build import Encoder, INSTRUCTIONS


PUBLIC = ROOT / "results/kev_recursive_train_20261127"
OLD = ROOT / "results/kev_recursive_full_context_20261128"
OUT = ROOT / "results/kev_original_pool4_20261128"
ARMS = ("end_full", "end_path", "all_full", "all_path")
LABELS = ("gold", "benchmark_gold")
CORE = ("key", "choice", "probabilities", "tokens", "model_revision")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def rows_db(path):
    with sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True) as conn:
        require(conn.execute("PRAGMA quick_check").fetchall() == [("ok",)], f"Damaged database {path}")
        rows = {k: json.loads(v) for k, v in conn.execute("SELECT key,response FROM decisions")}
        require(len(rows) == conn.execute("SELECT count(*) FROM decisions").fetchone()[0], f"Duplicate keys {path}")
    return rows


def build_request(state, options, criteria):
    return {"model": "kev-4b", "state": state, "questions": {"decisive_step": {
        "type": "choice", "instructions": INSTRUCTIONS["v3"], "criteria": {k: criteria[k] for k in options}}}}


def request_hash(request):
    return hashlib.sha256(json.dumps(request, ensure_ascii=False, separators=(",", ":")).encode()).hexdigest()


def render(trace, visible):
    sections = []
    for step in trace["steps"]:
        if visible is None or step["step_id"] in visible:
            sections.append(f"{step['step_id']} | Agent {step['agent_id'] or 'environment'} | {step['kind']}\n{step['content']}")
    return "Task:\n" + trace["task_query"] + "\n\nFailed execution, in chronological order:\n" + "\n\n".join(sections)


def check_answer(answer, key, options, tokens, revision):
    p = answer["probabilities"]
    require(answer["key"] == key and answer["tokens"] == tokens and answer["model_revision"] == revision,
            f"Response digest, token count or model mismatch {key}")
    require(set(options) == set(p) and all(math.isfinite(v) and 0 <= v <= 1 for v in p.values())
            and p[answer["choice"]] == max(p.values()) and abs(sum(p.values()) - 1) <= len(options) * .000051 + .00001,
            f"Invalid probabilities, prediction or candidates {key}")


def replay_paths(case, frozen, ids, full, old_db, token_overhead, option_tokens, revision):
    pos = {s: i for i, s in enumerate(ids)}
    parents, children = {s: [] for s in ids}, {s: [] for s in ids}
    for edge in case["dependency_edges"]:
        src, dst = edge["source"], edge["target"]
        require(pos[src] < pos[dst] and src not in parents[dst], "Bad dependency edge")
        parents[dst].append(src)
        children[src].append(dst)
    require(parents == case["dependency_parents"] and children == case["dependency_children"], "Bad dependency index")
    tid = case["trace_id"]
    paths, turns = [], 0
    for seed, record in zip(case["baseline_ranked"][:3], frozen["branches"]["dependency"], strict=True):
        path, examined = [seed], set()
        require(record["seed"] == seed, f"Old branch seed differs {tid}")
        rounds = iter(record["rounds"])
        while True:
            pivot = path[-1]
            vicinity = {pivot, *parents[pivot], *children[pivot]}
            neighbors = [s for s in ids if s in vicinity]
            options = [s for s in neighbors if s in case["criteria"]]
            examined.update(options)
            if len(options) == 1:
                stop = "no_eligible_neighbor"
                break
            key = request_hash(build_request(full, options, case["criteria"]))
            answer = old_db[key]
            check_answer(answer, key, options, token_overhead + sum(option_tokens[s] for s in options), revision)
            turn = next(rounds)
            require((turn["pivot"], turn["neighborhood"], turn["evidence"], turn["candidates"], turn["judgment"]) ==
                    (pivot, neighbors, ids, options, key), f"Historical neighborhood/ballot changed {tid}")
            turns += 1
            winner, p = answer["choice"], answer["probabilities"]
            if p[winner] <= p[pivot]:
                stop = "no_strict_improvement"
                break
            if winner in path:
                stop = "cycle"
                break
            path.append(winner)
        require(next(rounds, None) is None and path == record["path"] and stop == record["stop"] and
                record["evaluated"] == [s for s in ids if s in examined], f"Historical path differs {tid}/{seed}")
        paths.append(path)
    return paths, turns


def add_score(counts, pred, gold, seeds, candidates):
    base, correct = seeds[0] in gold, pred in gold
    outside = gold.isdisjoint(seeds)
    counts.update(correct=int(correct), gained=int(correct and not base), lost=int(base and not correct),
                  outside_recovered=int(correct and outside), candidate_coverage=int(not gold.isdisjoint(candidates)),
                  outside_covered=int(outside and not gold.isdisjoint(candidates)))


def verify_provenance(payload, new_db, old_db, old_manifest, source_seals):
    manifest_file = OUT / "native/manifest.json"
    manifest = read_json(manifest_file)
    historical_local = PUBLIC / "native/decisions.sqlite3"
    cache_hashes = {"identical_full": source_seals["database_file_after_checkpoint"],
                    "identical_local": sha256_file(historical_local)}
    require(manifest["arms"] == list(ARMS) and manifest["instructions"] == INSTRUCTIONS["v3"] and
            manifest["checkpoint"] == old_manifest["checkpoint"] and manifest["model_revision"] == old_manifest["model_revision"] and
            manifest["input_sha256"] == source_seals["public"] and manifest["paths_sha256"] == source_seals["predictions"] and
            manifest["runner_sha256"] == sha256_file(ROOT / "scripts/kev_original_pool4_run.py") and
            manifest["historical_cache_sha256"] == cache_hashes and
            cache_hashes["identical_local"] == old_manifest["historical_cache_sha256"]["local"], "New run provenance disagrees")
    local_db = rows_db(historical_local)
    replica_path = OUT / "infrastructure/replica_check.json"
    replicas = read_json(replica_path)
    old_replica_path = OLD / "infrastructure/replica_check.json"
    old_replicas = read_json(old_replica_path)
    old_preflight = read_json(OLD / "evaluation/replay_audit.json")["replicas"]["preflight_sha256"]
    require(sha256_file(old_replica_path) == old_preflight and
            (replicas["case"], replicas["request_sha256"]) == (old_replicas["case"], old_replicas["request_sha256"]),
            "Replica reference probe changed")
    reference = next(c for c in read_json(ROOT / "results/paper_evidence_ceiling_20261127/public_requests.json")["cases"]
                     if c["trace_id"] == replicas["case"])
    require(reference["request_sha256"] == replicas["request_sha256"], "Replica probe digest differs")
    ports, native_counts = {}, Counter()
    for replica in replicas["replicas"]:
        prov, meta = replica["provenance"], replica["metadata"]["models"][0]
        port = replica["port"]
        require(port not in ports and prov["checkpoint_identity"] == manifest["checkpoint"] and
                prov["model_revision"] == manifest["model_revision"] and
                meta["dtype"] == prov["kernel_environment"]["dtype"] == "bfloat16" and meta["truncate_states"] is False and
                meta["temperature"] == manifest["checkpoint"]["temperature"] and
                reference["input_tokens"] == replica["usage"]["input_tokens"] and
                any(prov["kernel_environment"] == old["kernel"] and replica["answers"] == old["answers"] and
                    all(old["matches"].values()) for old in old_replicas["replicas"]), f"Unverified replica {port}")
        ports[port] = meta["max_state_tokens"]
    for key, answer in new_db.items():
        if key in old_db or key in local_db:
            origin, source = ("identical_full", old_db) if key in old_db else ("identical_local", local_db)
            require(answer["origin"] == origin and all(answer[k] == source[key][k] for k in CORE),
                    f"Cached answer differs from the original {key}")
        else:
            endpoint = urlsplit(answer["endpoint"])
            require(answer["origin"] == "native_single" and endpoint.hostname == "127.0.0.1" and
                    endpoint.port in ports and 0 < answer["tokens"] <= ports[endpoint.port] and
                    math.isfinite(answer["latency_ms"]) and answer["latency_ms"] >= 0, f"Unverified native answer {key}")
            native_counts[endpoint.port] += 1
    database = OUT / "native/decisions.sqlite3"
    wal = Path(str(database) + "-wal")
    require(not wal.exists() or wal.stat().st_size == 0, "Output decisions not checkpointed")
    payload.update(database_sha256=sha256_file(database), manifest_sha256=sha256_file(manifest_file),
                   replica_check_sha256=sha256_file(replica_path), registered_replicas=len(ports),
                   native_decisions_by_port=dict(native_counts))


def verify_summary(payload):
    summary_path = OUT / "evaluation/summary.json"
    summary = read_json(summary_path)
    require((summary["total"], summary["different_pools"], summary["no_move"]) ==
            (payload["traces"], payload["candidate_pools_differ"], payload["no_movement"]), "Reported cohort differs")
    for report_label, audited_label in (("strict", "gold"), ("benchmark", "benchmark_gold")):
        metrics = payload["scores"][audited_label]
        label = summary[report_label]
        for report_arm, arm in (("initial", "baseline"), ("original", "old_endpoint"), *((a, a) for a in ARMS)):
            result, check = label["policies"][report_arm], metrics[arm]
            require(result["correct"] == check["correct"] and result["outside_top3_rescued"] == check["outside_recovered"]
                    and result["vs_initial"]["wrong_to_correct"] == check["gained"] and
                    result["vs_initial"]["correct_to_wrong"] == check["lost"], f"Scoring mismatch {report_label}/{arm}")
        for pool, arm in (("top3", "baseline"), ("end_pool", "end_full"), ("all_pool", "all_full")):
            check = metrics[arm]
            require(label["coverage"][pool]["covered"] == check["candidate_coverage"] and
                    len(label["coverage"][pool]["outside_top3_covered_ids"]) == check["outside_covered"],
                    f"Coverage mismatch {report_label}/{pool}")
    cost = summary["cost"]
    require(cost["unique"] == payload["unique_expected_request_keys"] and cost["unused_database_keys"] == 0 and
            {a: c["input_tokens"] for a, c in cost["logical"].items()} == payload["logical_tokens_by_arm"] and
            {k: v["requests"] for k, v in cost["by_origin"].items()} == payload["origins"], "Costs differ")
    payload["summary_sha256"] = sha256_file(summary_path)


def audit(preflight=False):
    cohort, labels = PUBLIC / "public_inputs.jsonl", PUBLIC / "evaluation/train_labels.jsonl"
    old_file, old_db_file = OLD / "native/results.jsonl", OLD / "native/decisions.sqlite3"
    freeze_path = ROOT / "data/splits/p3_formal_v1_freeze.json"
    old_audit = read_json(OLD / "evaluation/replay_audit.json")
    old_manifest = read_json(OLD / "native/manifest.json")
    identity = read_json(ROOT / "results/paper_evidence_ceiling_20261127/run/identity.json")
    revision = identity["model_revision"]
    require(old_manifest["model_revision"] == revision and old_manifest["checkpoint"] == identity["checkpoint_identity"],
            "Frozen checkpoint changed")
    source_seals = {k: sha256_file(p) for k, p in {"public": cohort, "gold": labels, "predictions": old_file,
                    "database_file_after_checkpoint": old_db_file, "manifest": OLD / "native/manifest.json"}.items()}
    require(all(old_audit["sha256"][k] == v for k, v in source_seals.items()), "Frozen public, labels or routes changed")
    public_manifest = read_json(PUBLIC / "public_manifest.json")
    for p in (TRACES, freeze_path):
        require(sha256_file(p) == public_manifest["source_sha256"][p.relative_to(ROOT).as_posix()], f"Corpus changed {p}")
    freeze = read_json(freeze_path)
    split = freeze["splits"]["train"]
    cases, old = index_rows(cohort), index_rows(old_file)
    refs = load_reference(labels)
    baselines = archived_answers(read_json(TRANSPORT / "features/manifest.json"))
    require(len(split) == 1181 and cases.keys() == old.keys() == refs.keys() == baselines.keys() == set(split),
            "Incomplete or unexpected training sample")
    old_db = rows_db(old_db_file)
    new_db = {} if preflight else rows_db(OUT / "native/decisions.sqlite3")
    new_rows = {} if preflight else index_rows(OUT / "native/results.jsonl")
    if not preflight:
        require(new_rows.keys() == cases.keys(), "Incomplete paired four-arm results")
    encoder = Encoder(ROOT / freeze["prompt_config"]["tokenizer_json"])
    scores = {label: {arm: Counter() for arm in ("baseline", "old_endpoint", *ARMS)} for label in LABELS}
    stats, seen, expected_keys = Counter(), set(), set()
    arm_keys, arm_tokens = {a: set() for a in ARMS}, Counter()
    for trace in read_jsonl(TRACES):
        tid = trace["trace_id"]
        if tid not in cases:
            continue
        require(tid not in seen, f"Canonical trace duplicated {tid}")
        seen.add(tid)
        case, frozen, ref = cases[tid], old[tid], refs[tid]
        template = read_json(ROOT / f"data/processed/p3_formal_v1/train/{tid}.json")
        raw_answer, raw_sha = baselines[tid]
        require(raw_sha == case["base_request_sha256"] ==
                hashlib.sha256(json.dumps(template, ensure_ascii=False).encode()).hexdigest(), f"Original baseline request {tid}")
        ids = [s["step_id"] for s in trace["steps"]]
        packed = [{k: s[k] for k in ("step_id", "agent_id", "kind", "content", "candidate")} for s in trace["steps"]]
        criteria = template["questions"]["decisive_step"]["criteria"]
        require(case["steps"] == packed and case["task_query"] == trace["task_query"] and len(ids) == len(set(ids))
                and list(criteria.items()) == list(case["criteria"].items())
                and list(criteria) == [s["step_id"] for s in trace["steps"] if s["candidate"]]
                and template == build_request(template["state"], list(criteria), criteria), f"Canonical text/options/eligibility {tid}")
        choice, p = raw_answer["choice"], raw_answer["probabilities"]
        seeds = sorted(criteria, key=lambda s: (-p[s], s != choice))[:3]
        require(case["baseline_probs"] == p and seeds[0] == case["baseline_choice"] == choice == frozen["baseline"]
                and seeds == frozen["top3"] == case["baseline_ranked"][:3] and len(seeds) == 3, f"Frozen Top3 mismatch {tid}")
        full = render(trace, None)
        overhead = encoder.count_request(build_request(full, [], criteria))
        costs = {s: 2 + len(encoder.ids(f"{s}: {desc}" if desc else s)) for s, desc in criteria.items()}
        paths, turns = replay_paths(case, frozen, ids, full, old_db, overhead, costs, revision)
        endpoints = {p[-1] for p in paths}
        visited = {s for p in paths for s in p}
        old_opts = [s for s in ids if s in endpoints]
        old_key, old_pred = None, choice
        guarded = all(len(path) == 1 for path in paths)
        if not guarded:
            old_pred = old_opts[0]
            if len(old_opts) > 1:
                old_key = request_hash(build_request(full, old_opts, criteria))
                check_answer(old_db[old_key], old_key, old_opts, overhead + sum(costs[s] for s in old_opts), revision)
                old_pred = old_db[old_key]["choice"]
        require(old_pred == frozen["predictions"]["dependency"] and old_key == frozen["final_judgments"]["dependency"],
                f"Old dependency final mismatch {tid}")
        end_pool = endpoints | set(seeds)
        path_state = render(trace, visited)
        path_overhead = encoder.count_request(build_request(path_state, [], criteria))
        stats.update(traces=1, branches=len(paths), canonical_steps=len(ids), replayed_route_rounds=turns,
                     no_movement=int(guarded), candidate_pools_differ=int(end_pool != visited),
                     contexts_differ=int(full != path_state))
        for label in LABELS:
            add_score(scores[label]["baseline"], choice, ref[label], seeds, seeds)
            add_score(scores[label]["old_endpoint"], old_pred, ref[label], seeds, end_pool if guarded else endpoints)
        if not preflight:
            row = new_rows[tid]
            require(row["top3"] == seeds and row["paths"] == paths and set(row["predictions"]) == set(row["keys"]) == set(ARMS),
                    f"Incomplete arms or changed routes {tid}")
        for arm in ARMS:
            pool = end_pool if arm.startswith("end_") else visited
            opts = [s for s in ids if s in pool]
            state = full if arm.endswith("_full") else path_state
            key = None if guarded else request_hash(build_request(state, opts, criteria))
            if key:
                expected_keys.add(key)
                arm_keys[arm].add(key)
                token_count = (overhead if arm.endswith("_full") else path_overhead) + sum(costs[s] for s in opts)
                arm_tokens[arm] += token_count
            if preflight:
                continue
            require(row["keys"][arm] == key, f"Wrong context, criteria, order or guard {tid}/{arm}")
            pred = choice
            if key:
                check_answer(new_db[key], key, opts, token_count, revision)
                pred = new_db[key]["choice"]
            require(row["predictions"][arm] == pred, f"Final choice mismatch {tid}/{arm}")
            for label in LABELS:
                add_score(scores[label][arm], pred, ref[label], seeds, pool)
    require(seen == set(split), "Canonical sample incomplete")
    payload = dict(status="source_preflight" if preflight else "passed", **stats,
                   model_revision=revision, checkpoint=identity["checkpoint_identity"], sha256_frozen=source_seals,
                   logical_final_calls_per_arm=len(seen) - stats["no_movement"],
                   unique_expected_request_keys=len(expected_keys), unique_by_arm={a: len(arm_keys[a]) for a in ARMS},
                   logical_tokens_by_arm=dict(arm_tokens), scores=scores)
    if not preflight:
        require(new_db.keys() == expected_keys, "Missing final decisions or out-of-design cache rows")
        payload.update(audit_sha256=sha256_file(__file__), results_sha256=sha256_file(OUT / "native/results.jsonl"),
                       max_request_tokens=max(r["tokens"] for r in new_db.values()),
                       origins=dict(Counter(r["origin"] for r in new_db.values())))
        verify_provenance(payload, new_db, old_db, old_manifest, source_seals)
        verify_summary(payload)
        write_json(OUT / "evaluation/audit.json", payload)
    print(json.dumps(payload, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preflight", action="store_true", help="replay frozen sources and enumerate final requests only")
    audit(parser.parse_args().preflight)
