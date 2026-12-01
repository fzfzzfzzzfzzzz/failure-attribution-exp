"""Run the guarded neighborhood walk with the complete public trajectory in every Kev state."""
import argparse
from collections import Counter
from concurrent.futures import Future, ThreadPoolExecutor
import json
from pathlib import Path
from queue import Empty, Queue
import sqlite3
import threading
import time

import kev_recursive_train_run as walk
from fa_exp.io import read_json, read_jsonl, sha256_file, write_json
from fa_exp.models.kev import KevSystemOne
from fa_exp.prompts.build import Encoder

ROOT = walk.ROOT
OLD = ROOT / "results/kev_recursive_train_20261127"
GUARD = ROOT / "results/kev_recursive_train_guard_20261128"
OUT = ROOT / "results/kev_recursive_full_context_20261128/native"
INPUT = OLD / "public_inputs.jsonl"


def complete_state(case):
    sections = [f"{s['step_id']} | Agent {s['agent_id'] or 'environment'} | {s['kind']}\n{s['content']}"
                for s in case["steps"]]
    return "Task:\n" + case["task_query"] + "\n\nFailed execution, in chronological order:\n" + "\n\n".join(sections)


def full_walk(case, state, ask):
    all_steps = [s["step_id"] for s in case["steps"]]

    def full_ask(local):
        return ask(dict(local, state=state))

    record = walk.trace_result(case, full_ask, endpoint_policy="keep_initial_if_no_move")
    record["context_scope"] = "full_trajectory"
    for branches in record["branches"].values():
        for branch in branches:
            for turn in branch["rounds"]:
                turn["neighborhood"] = turn["evidence"]
                turn["evidence"] = all_steps
    return record


def check(answer, key, criteria, tokens, revision):
    probs = answer["probabilities"]
    if (answer["key"] != key or answer["model_revision"] != revision or answer["tokens"] != tokens
            or set(probs) != set(criteria) or not all(0 <= p <= 1 for p in probs.values())
            or abs(sum(probs.values()) - 1) > len(probs) * 0.000051 + 0.00001
            or probs.get(answer["choice"]) != max(probs.values())):
        raise ValueError(f"Inconsistent Kev decision {key}")


def main(urls):
    OUT.mkdir(parents=True, exist_ok=True)
    identity = read_json(ROOT / "results/paper_evidence_ceiling_20261127/run/identity.json")
    revision = identity["model_revision"]
    input_hash = sha256_file(INPUT)
    if input_hash != read_json(OLD / "public_manifest.json")["public_inputs_sha256"]:
        raise ValueError("Frozen public input changed")
    cached_db = OLD / "native/decisions.sqlite3"
    cached_json = GUARD / "context_control/full_context_predictions.jsonl"
    sources = dict(local=sha256_file(cached_db), control=sha256_file(cached_json))
    if (read_json(GUARD / "native/reuse_audit.json")["source_sha256"] != sources["local"]
            or read_json(GUARD / "context_control/summary.json")["responses_sha256"] != sources["control"]):
        raise ValueError("Historical native evidence seal mismatch")
    manifest = dict(input_sha256=input_hash, runner_sha256=sha256_file(__file__),
                    shared_walk_sha256=sha256_file(walk.__file__), checkpoint=identity["checkpoint_identity"],
                    model_revision=revision, historical_cache_sha256=sources, endpoint_policy="keep_initial_if_no_move",
                    rules="Use the frozen Top-3 seeds and their original neighborhoods. Use the entire original public task "
                    "and all complete chronological steps for each single-question round and endpoint decision. "
                    "Retain the initial choice if no branch moved; merge equal endpoints.")
    manifest_path = OUT / "manifest.json"
    if manifest_path.exists() and read_json(manifest_path) != manifest:
        raise ValueError("Cannot resume a different experiment in this directory")
    write_json(manifest_path, manifest)
    enc = Encoder(ROOT / read_json(ROOT/"data/splits/p3_formal_v1_freeze.json")["prompt_config"]["tokenizer_json"])
    cases = list(read_jsonl(INPUT))
    output = OUT / "results.jsonl"
    completed = [r["id"] for r in walk.rows(output)]
    ids = {c["trace_id"] for c in cases}
    if len(cases) != 1181 or len(ids) != len(cases) or len(completed) != len(set(completed)) or not set(completed) <= ids:
        raise ValueError("Trace coverage mismatch")
    done = set(completed)
    pending = Queue()
    for case in sorted(cases, key=lambda c: -sum(len(s["content"]) for s in c["steps"])):
        if case["trace_id"] not in done:
            pending.put(case)
    with sqlite3.connect(cached_db.as_uri()+"?mode=ro&immutable=1", uri=True) as old:
        archive = {k:dict(json.loads(v),origin="identical_archived_native") for k,v in old.execute("SELECT key,response FROM decisions")}
    for v in read_jsonl(cached_json):
        archive.setdefault(v["key"],dict(v,origin="identical_full_context_control"))
    database = sqlite3.connect(OUT/"decisions.sqlite3", check_same_thread=False)
    database.execute("PRAGMA journal_mode=WAL")
    database.execute("CREATE TABLE IF NOT EXISTS decisions (key TEXT PRIMARY KEY, response TEXT NOT NULL)")
    database.commit()
    used = {k:json.loads(v) for k,v in database.execute("SELECT key,response FROM decisions")}
    in_flight = {}
    lock = threading.Lock()
    failed = []
    counts = Counter({v:0 for v in ("native_single","identical_archived_native","identical_full_context_control","identical_global")})
    counts.update(v["origin"] for v in used.values())

    def progress():
        # This file is informational. Prediction rows and committed decisions are the resume checkpoints.
        try:
            write_json(OUT/"progress.json", dict(total=len(ids), completed=len(done), failed=len(failed),
                                                unique=len(used), origins=dict(counts), updated=walk.now()))
        except PermissionError:
            pass

    def worker(url):
        client = KevSystemOne(url, timeout=300)
        client.metadata()
        while True:
            try:
                case = pending.get_nowait()
            except Empty:
                return
            tid = case["trace_id"]
            state = complete_state(case)
            state_length = len(enc.ids(state))
            global_key = None

            def ask(req):
                nonlocal global_key
                key = walk.request_key(req)
                criteria = req["questions"]["decisive_step"]["criteria"]
                tokens = state_length + enc.count_request(dict(req, state=""))
                with lock:
                    if key in used:
                        decision = used[key]
                        check(decision, key, criteria, tokens, revision)
                        return decision
                    fresh = key not in in_flight
                    ticket = in_flight.setdefault(key, Future())
                if not fresh:
                    return ticket.result()
                try:
                    decision = archive.get(key)
                    if decision is None and criteria == case["criteria"]:
                        if global_key is None:
                            original = read_json(ROOT/f"data/processed/p3_formal_v1/train/{tid}.json")
                            sha = walk.digest(json.dumps(original,ensure_ascii=False).encode())
                            if sha != case["base_request_sha256"]:
                                raise ValueError(f"Global request changed: {tid}")
                            global_key = walk.request_key(original)
                        if key == global_key:
                            decision = dict(key=key, choice=case["baseline_choice"], probabilities=case["baseline_probs"],
                                            tokens=tokens, model_revision=revision, origin="identical_global")
                    if decision is None:
                        for attempt in range(3):
                            try:
                                body = client.predict(req)
                                break
                            except (OSError, RuntimeError) as exc:
                                if attempt == 2 or "HTTP 422" in str(exc):
                                    raise
                                time.sleep(2 ** attempt)
                        prov = body["provenance"]
                        if (prov["checkpoint_identity"] != identity["checkpoint_identity"]
                                or prov["kernel_environment"]["dtype"] != "bfloat16"):
                            raise ValueError(f"Unexpected checkpoint on {url}")
                        a = body["answers"]["decisive_step"]
                        decision = dict(key=key, choice=a["choice"], probabilities=a["probabilities"],
                                        tokens=body["usage"]["input_tokens"], model_revision=prov["model_revision"],
                                        origin="native_single", endpoint=url, latency_ms=body["latency_ms"])
                    check(decision, key, criteria, tokens, revision)
                    with lock:
                        database.execute("INSERT INTO decisions VALUES (?,?)", (key,json.dumps(decision)))
                        database.commit()
                        used[key] = decision
                        counts[decision["origin"]] += 1
                        ticket.set_result(decision)
                        del in_flight[key]
                        if len(used)%60 == 0:
                            progress()
                    return decision
                except BaseException as exc:
                    with lock:
                        ticket.set_exception(exc)
                        in_flight.pop(key,None)
                    raise

            try:
                rec = full_walk(case,state,ask)
            except (OSError, RuntimeError, ValueError) as exc:
                with lock:
                    failed.append(tid)
                    with (OUT/"errors.jsonl").open("a",encoding="utf-8") as f:
                        f.write(json.dumps(dict(id=tid,url=url,error=str(exc),utc=walk.now()))+"\n")
                    progress()
                continue
            with lock:
                with output.open("a",encoding="utf-8") as f:
                    f.write(json.dumps(rec,separators=(",",":"))+"\n")
                done.add(tid)
                progress()

    progress()
    try:
        with ThreadPoolExecutor(max_workers=len(urls)) as pool:
            jobs=[pool.submit(worker,url) for url in urls]
            for job in jobs:
                job.result()
    finally:
        database.close()
        progress()
    if done != ids:
        raise RuntimeError(f"Missing {len(ids - done)} traces; see run status and errors")
    print(json.dumps(dict(completed=len(done), unique=len(used), origins=dict(counts))),flush=True)


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--urls",nargs="+",required=True)
    main(parser.parse_args().urls)
