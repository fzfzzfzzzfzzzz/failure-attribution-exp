"""Walk full-step neighborhoods using one frozen native Kev. Reads public records only."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import queue
import sqlite3
import sys
import threading
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from fa_exp.models.kev import KevSystemOne
from fa_exp.prompts.build import Encoder, INSTRUCTIONS
from fa_exp.io import read_json, sha256_file, write_json

POLICIES = ("keep_initial_if_no_move", "always_compare_endpoints")
LEGACY_RUNNER_SHA = "06de04ba7b7235ba5dff3079df6bbe30636d6bdc90d2d5d430213fc4d09d5a55"
LEGACY_RULES = ("Full task and complete recorded contents; chronological options; "
                "same-round strict win; stop before revisit; final judgment among unique endpoints.")


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def now():
    return datetime.now(timezone.utc).isoformat()


def rows(path):
    if path.exists():
        with path.open(encoding="utf-8") as stream:
            for line in stream:
                yield json.loads(line)


def trace_result(case, ask, endpoint_policy=POLICIES[0]):
    if endpoint_policy not in POLICIES:
        raise ValueError(f"Unknown endpoint policy {endpoint_policy}")
    steps = {s["step_id"]: s for s in case["steps"]}
    position = {s: i for i, s in enumerate(steps)}
    criteria = case["criteria"]
    seeds = case["baseline_ranked"][:3]
    if seeds[0] != case["baseline_choice"] or not set(seeds) <= criteria.keys():
        raise ValueError("Frozen baseline ranking mismatch")

    def ordered(sequence):
        return sorted(set(sequence), key=position.__getitem__)

    def judge(evidence, options):
        lines = []
        for sid in evidence:
            step = steps[sid]
            lines.append(f"{sid} | Agent {step['agent_id'] or 'environment'} | {step['kind']}\n{step['content']}")
        request = dict(model="kev-4b",
                       state="Task:\n" + case["task_query"] + "\n\nFailed execution, in chronological order:\n" + "\n\n".join(lines),
                       questions={"decisive_step": dict(type="choice", instructions=INSTRUCTIONS["v3"],
                                                        criteria={sid: criteria[sid] for sid in options})})
        return ask(request)

    def walk(seed, arm):
        path = [seed]
        rounds = []
        evaluated = set()
        while True:
            pivot = path[-1]
            if arm == "dependency":
                neighbors = case["dependency_parents"][pivot] + case["dependency_children"][pivot]
            else:
                neighbors = case["temporal_neighbors"][pivot]
            evidence = ordered([pivot, *neighbors])
            options = [s for s in evidence if s in criteria]
            evaluated.update(options)
            if len(options) == 1:
                stop = "no_eligible_neighbor"
                break
            decision = judge(evidence, options)
            winner = decision["choice"]
            rounds.append(dict(pivot=pivot, evidence=evidence, candidates=options, judgment=decision["key"]))
            if decision["probabilities"][winner] <= decision["probabilities"][pivot]:
                stop = "no_strict_improvement"
                break
            if winner in path:
                stop = "cycle"
                break
            path.append(winner)
        return dict(seed=seed, path=path, stop=stop, rounds=rounds, evaluated=ordered(evaluated))

    record = dict(id=case["trace_id"], trace_id=case["trace_id"], top3=seeds, baseline=seeds[0],
                  branches={}, predictions={}, final_judgments={})
    guarded = endpoint_policy == "keep_initial_if_no_move"
    if guarded:
        record["final_routes"] = {}
    for arm in ("dependency", "temporal"):
        branches = [walk(seed, arm) for seed in seeds]
        endpoints = ordered(b["path"][-1] for b in branches)
        record["branches"][arm] = branches
        decision = None
        if guarded and all(len(b["path"]) == 1 for b in branches):
            prediction, route = seeds[0], "baseline_no_movement"
        elif len(endpoints) == 1:
            prediction, route = endpoints[0], "single_endpoint"
        else:
            decision = judge(endpoints, endpoints)
            prediction, route = decision["choice"], "compare_endpoints"
        record["predictions"][arm] = prediction
        if guarded:
            record["final_routes"][arm] = route
        record["final_judgments"][arm] = decision["key"] if decision else None
    return record


def request_key(request):
    return digest(json.dumps(request, ensure_ascii=False, separators=(",", ":")).encode())


def replay_cached(args, manifest, revision):
    source = args.replay_cache.resolve()
    cache_sha = manifest["cache_source"]["sha256"]
    hits = 0
    used = set()
    completed = set()
    staged = args.run / "results.replaying"
    result = args.run / "results.jsonl"
    report = dict(source_sha256=cache_sha, model_revision=revision, new_model_calls=0)
    current_trace = None
    try:
        with sqlite3.connect(source.as_uri() + "?mode=ro&immutable=1", uri=True) as db, staged.open("w", encoding="utf-8", newline="\n") as out:
            report["source_entries"] = db.execute("SELECT COUNT(*) FROM decisions").fetchone()[0]

            def ask(request):
                nonlocal hits
                key = request_key(request)
                row = db.execute("SELECT response FROM decisions WHERE key=?", (key,)).fetchone()
                if not row:
                    raise KeyError(f"No original Kev decision for {current_trace}/{key}")
                value = json.loads(row[0])
                probs = value["probabilities"]
                if (value["key"] != key or value["model_revision"] != revision or
                        set(probs) != set(request["questions"]["decisive_step"]["criteria"]) or
                        not all(math.isfinite(p) and 0 <= p <= 1 for p in probs.values()) or
                        abs(sum(probs.values()) - 1) > len(probs) * 0.000051 + 0.00001 or
                        probs.get(value["choice"]) != max(probs.values())):
                    raise ValueError(f"Invalid original Kev decision for {current_trace}/{key}")
                hits += 1
                used.add(key)
                return value

            for case in rows(args.input):
                current_trace = case["trace_id"]
                if current_trace in completed:
                    raise ValueError(f"Duplicated trace id: {current_trace}")
                prediction = trace_result(case, ask, args.endpoint_policy)
                out.write(json.dumps(prediction, separators=(",", ":")) + "\n")
                completed.add(current_trace)
        if not completed or sha256_file(source) != cache_sha:
            raise ValueError("Empty public input or source database changed during replay")
        if result.exists() and sha256_file(result) != sha256_file(staged):
            raise ValueError("Existing results differ from this replay")
        staged.replace(result)
        write_json(args.run / "progress.json", dict(total=len(completed), completed=len(completed),
                   failed=0, calls=0, tokens=0, cache_hits=hits, updated=now()))
        report.update(status="complete", records=len(completed), results_sha256=sha256_file(result))
    except Exception as exc:
        report.update(status="failed", at_trace=current_trace, error=repr(exc))
        raise
    finally:
        report.update(logical_cache_lookups=hits, distinct_verified_requests=len(used))
        write_json(args.run / "reuse_audit.json", report)
        staged.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--run", type=Path, required=True)
    backend = parser.add_mutually_exclusive_group(required=True)
    backend.add_argument("--urls", nargs="+")
    backend.add_argument("--replay-cache", type=Path, help="Read-only SQLite archive of frozen native Kev decisions")
    parser.add_argument("--endpoint-policy", choices=POLICIES, default=POLICIES[0])
    args = parser.parse_args()
    args.run.mkdir(parents=True, exist_ok=True)
    identity = read_json(ROOT / "results/paper_evidence_ceiling_20261127/run/identity.json")
    expected = identity["checkpoint_identity"]
    frozen = json.loads((ROOT / "data/splits/p3_formal_v1_freeze.json").read_text(encoding="utf-8"))
    manifest = dict(input_sha256=sha256_file(args.input), runner_sha256=sha256_file(__file__),
                    public_input=os.path.relpath(args.input.resolve(), args.run.resolve()),
                    checkpoint=expected, endpoint_policy=args.endpoint_policy, rules=LEGACY_RULES)
    if args.endpoint_policy == "keep_initial_if_no_move":
        manifest["rules"] += " If no branch accepted a move in this arm, keep the global first choice without a final comparison."
    if args.replay_cache:
        cache = args.replay_cache.resolve()
        wal = Path(str(cache) + "-wal")
        if wal.exists() and wal.stat().st_size:
            raise ValueError("Source cache has uncheckpointed WAL content")
        old = read_json(cache.parent / "manifest.json")
        if old["input_sha256"] != manifest["input_sha256"] or old["checkpoint"] != expected:
            raise ValueError("Source run used a different checkpoint or public input")
        manifest["cache_source"] = dict(path=os.path.relpath(cache, args.run.resolve()),
                                       sha256=sha256_file(cache), manifest_sha256=sha256_file(cache.parent / "manifest.json"))
    plan = args.run / "manifest.json"
    if plan.exists() and json.loads(plan.read_text()) != manifest:
        raise ValueError("Refusing to resume with different input, checkpoint or runner")
    plan.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    if args.replay_cache:
        replay_cached(args, manifest, identity["model_revision"])
        return
    enc = Encoder(ROOT / frozen["prompt_config"]["tokenizer_json"])
    output = args.run / "results.jsonl"
    done = {r["id"] for r in rows(output)}
    cases = list(rows(args.input))
    ids = [c["trace_id"] for c in cases]
    if len(set(ids)) != len(ids) or not done.issubset(ids):
        raise ValueError("Invalid input or result identities")
    todo = queue.Queue()
    # Balancing longest records first avoids stranding a slow GPU at the end.
    for case in sorted(cases, key=lambda c: -sum(len(s["content"]) for s in c["steps"])):
        if case["trace_id"] not in done:
            todo.put(case)
    cache = args.run / "decisions.sqlite3"
    with sqlite3.connect(cache) as db:
        db.execute("PRAGMA journal_mode=WAL")
        db.execute("CREATE TABLE IF NOT EXISTS decisions (key TEXT PRIMARY KEY, response TEXT NOT NULL)")
    lock = threading.Lock()
    counters = dict(total=len(cases), completed=len(done), failed=0, calls=0, tokens=0, cache_hits=0)
    started = time.monotonic()

    def progress():
        path = args.run / "progress.json"
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(dict(**counters, updated=now(), elapsed_seconds=round(time.monotonic()-started, 1))), encoding="utf-8")
        tmp.replace(path)

    def worker(url):
        client = KevSystemOne(url, timeout=300)
        client.metadata()
        with sqlite3.connect(cache, timeout=60) as db:
            def ask(request):
                key = request_key(request)
                hit = db.execute("SELECT response FROM decisions WHERE key=?", (key,)).fetchone()
                if hit:
                    with lock:
                        counters["cache_hits"] += 1
                    return json.loads(hit[0])
                count = enc.count_request(request)
                for attempt in range(3):
                    try:
                        body = client.predict(request)
                        break
                    except (OSError, RuntimeError) as exc:
                        if "HTTP 422" in str(exc) or attempt == 2:
                            raise
                        time.sleep(2 ** attempt)
                provenance = body["provenance"]
                if provenance["checkpoint_identity"] != expected or provenance["kernel_environment"]["dtype"] != "bfloat16":
                    raise ValueError("Frozen checkpoint or precision mismatch")
                if body["usage"]["input_tokens"] != count:
                    raise ValueError(f"Server used {body['usage']['input_tokens']} of {count} input tokens")
                answer = body["answers"]["decisive_step"]
                decision = dict(key=key, choice=answer["choice"], probabilities=answer["probabilities"],
                                tokens=count, model_revision=provenance["model_revision"], latency_ms=body["latency_ms"])
                db.execute("INSERT OR IGNORE INTO decisions VALUES (?,?)", (key, json.dumps(decision)))
                db.commit()
                with lock:
                    counters["calls"] += 1
                    counters["tokens"] += count
                    if counters["calls"] % 20 == 0:
                        progress()
                return decision

            while True:
                try:
                    case = todo.get_nowait()
                except queue.Empty:
                    return
                try:
                    result = trace_result(case, ask, args.endpoint_policy)
                except (RuntimeError, ValueError, OSError) as exc:
                    with lock:
                        with (args.run/"errors.jsonl").open("a", encoding="utf-8") as stream:
                            stream.write(json.dumps(dict(id=case["trace_id"], error=str(exc), url=url, utc=now()))+"\n")
                        counters["failed"] += 1
                        progress()
                    continue
                with lock:
                    with output.open("a", encoding="utf-8") as stream:
                        stream.write(json.dumps(result, separators=(",", ":"))+"\n")
                    counters["completed"] += 1
                    progress()

    progress()
    with ThreadPoolExecutor(max_workers=len(args.urls)) as pool:
        futures = [pool.submit(worker, url) for url in args.urls]
        for future in futures:
            future.result()
    print(json.dumps(counters), flush=True)
    if counters["completed"] != len(cases):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
