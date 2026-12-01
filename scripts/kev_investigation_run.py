"""Run two direct-action investigation policies on the original full-context train cohort."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
from queue import Empty, Queue
import sqlite3
import threading
import time

import kev_investigation_policy as policy
from kev_recursive_full_run import ROOT, INPUT, OUT as PREVIOUS, check, complete_state
from kev_recursive_train_run import now, request_key
from fa_exp.io import read_json, read_jsonl, sha256_file, write_json, write_jsonl
from fa_exp.models.kev import KevSystemOne
from fa_exp.prompts.build import Encoder

RUN = ROOT / "results/kev_investigation_walk_20261128"
NATIVE = RUN / "native"
DEFAULT_REGISTRY = RUN / "infrastructure/urls.txt"


def save_json_atomic(path, content):
    staging = path.with_suffix(".staging")
    write_json(staging, content)
    staging.replace(path)


def load_cases():
    cases = list(read_jsonl(INPUT))
    frozen = {r["trace_id"]: r for r in read_jsonl(PREVIOUS / "results.jsonl")}
    if {c["trace_id"] for c in cases} != set(frozen) or len(cases) != len(frozen) or len(cases) != 1181:
        raise ValueError("Unexpected training population")
    for c in cases:
        r = frozen[c["trace_id"]]
        if c["baseline_ranked"][:3] != r["top3"] or c["baseline_choice"] != r["baseline"]:
            raise ValueError(f"Changed seeds at {c['trace_id']}")
    return cases


def run(registry):
    NATIVE.mkdir(parents=True, exist_ok=True)
    prior = read_json(PREVIOUS / "manifest.json")
    manifest = dict(input_sha256=sha256_file(INPUT), original_walk_sha256=sha256_file(PREVIOUS / "results.jsonl"),
                    runner_sha256=sha256_file(__file__), policy_sha256=sha256_file(policy.__file__),
                    checkpoint=prior["checkpoint"], model_revision=prior["model_revision"], prompts=policy.PROMPTS,
                    original_db_sha256=sha256_file(PREVIOUS / "decisions.sqlite3"),
                    final="Original full-context v3 endpoint rule and no-movement guard.")
    if manifest["input_sha256"] != prior["input_sha256"]:
        raise ValueError("Changed public input")
    seal = NATIVE / "manifest.json"
    if seal.exists() and read_json(seal) != manifest:
        raise ValueError("Cannot resume changed experiment")
    write_json(seal, manifest)
    settings = read_json(ROOT / "data/splits/p3_formal_v1_freeze.json")
    enc = Encoder(ROOT / settings["prompt_config"]["tokenizer_json"])
    cases = load_cases()
    with sqlite3.connect((PREVIOUS / "decisions.sqlite3").resolve().as_uri() + "?mode=ro", uri=True) as old:
        prior_decisions = dict(old.execute("select key,response from decisions"))
    db = sqlite3.connect(NATIVE / "decisions.sqlite3", check_same_thread=False)
    db.execute("PRAGMA journal_mode=WAL")
    db.execute("CREATE TABLE IF NOT EXISTS decisions (key TEXT PRIMARY KEY, response TEXT NOT NULL)")
    db.execute("CREATE TABLE IF NOT EXISTS traces (id TEXT PRIMARY KEY, record TEXT NOT NULL)")
    db.commit()
    cached = {k:json.loads(s) for k,s in db.execute("select key,response from decisions")}
    done = {row[0] for row in db.execute("select id from traces")}
    lock = threading.Lock()
    halt = threading.Event()
    counts = Counter(v["origin"] for v in cached.values())
    attempts = Counter()
    pending = Queue()
    for case in sorted(cases, key=lambda c: -sum(len(s["content"]) for s in c["steps"])):
        if case["trace_id"] not in done:
            pending.put(case)

    def worker(url):
        client = KevSystemOne(url, timeout=180)
        consecutive_failures = 0
        while not halt.is_set():
            try:
                case = pending.get(timeout=1)
            except Empty:
                continue
            tid = case["trace_id"]
            state = complete_state(case)
            size = len(enc.ids(state))

            def ask(req):
                key = request_key(req)
                criteria = next(iter(req["questions"].values()))["criteria"]
                with lock:
                    known = cached.get(key)
                if known:
                    return known
                tokens = size + enc.count_request(dict(req, state=""))
                if key in prior_decisions:
                    answer = dict(json.loads(prior_decisions[key]), origin="identical_frozen_request")
                else:
                    body = client.predict(req)
                    prov = body["provenance"]
                    if (prov["checkpoint_identity"] != manifest["checkpoint"]
                            or prov["kernel_environment"]["dtype"] != "bfloat16"):
                        raise ValueError(f"Wrong checkpoint or precision on {url}")
                    a = body["answers"]["decisive_step"]
                    answer = dict(key=key, choice=a["choice"], probabilities=a["probabilities"],
                                  model_revision=prov["model_revision"], tokens=body["usage"]["input_tokens"],
                                  origin="native_single", endpoint=url, latency_ms=body["latency_ms"])
                check(answer, key, criteria, tokens, manifest["model_revision"])
                with lock:
                    if key not in cached:
                        db.execute("INSERT INTO decisions VALUES (?,?)", (key, json.dumps(answer)))
                        db.commit()
                        cached[key] = answer
                        counts[answer["origin"]] += 1
                    return cached[key]

            try:
                record = dict(trace_id=tid, top3=case["baseline_ranked"][:3], baseline=case["baseline_choice"],
                              branches={}, predictions={}, final_routes={}, final_judgments={})
                for arm in policy.ARMS:
                    branches, pred, route, key = policy.run_arm(case, state, arm, ask)
                    record["branches"][arm] = branches
                    record["predictions"][arm] = pred
                    record["final_routes"][arm] = route
                    record["final_judgments"][arm] = key
            except (RuntimeError, OSError) as exc:
                with lock:
                    attempts[tid] += 1
                    with (NATIVE / "errors.jsonl").open("a", encoding="utf-8") as log:
                        log.write(json.dumps(dict(trace_id=tid, url=url, error=str(exc), time=now())) + "\n")
                    tries = attempts[tid]
                pending.put(case)
                if tries >= 25:
                    raise RuntimeError(f"Repeated inference failure at {tid}") from exc
                consecutive_failures += 1
                time.sleep(min(30, 2 ** min(consecutive_failures, 5)))
                continue
            consecutive_failures = 0
            with lock:
                db.execute("INSERT INTO traces VALUES (?,?)", (tid, json.dumps(record, separators=(",", ":"))))
                db.commit()
                done.add(tid)

    active = {}
    last_report = 0.0
    pool = ThreadPoolExecutor(max_workers=64)
    print(f"Frozen cohort {len(cases)}, resuming {len(done)}, registry {registry}", flush=True)
    try:
        while len(done) < len(cases):
            urls = registry.read_text(encoding="utf-8-sig").splitlines() if registry.exists() else []
            for url in (u.strip() for u in urls if u.strip()):
                if url not in active:
                    if not url.startswith("http://127.0.0.1:"):
                        raise ValueError(f"Unexpected model URL {url}")
                    active[url] = pool.submit(worker, url)
            for job in active.values():
                if job.done():
                    job.result()
            if time.monotonic() - last_report > 10:
                with lock:
                    progress = dict(total=len(cases), completed=len(done), endpoints=len(active), unique=len(cached),
                                    origins=dict(counts), retry_events=sum(attempts.values()), updated=now())
                save_json_atomic(NATIVE / "progress.json", progress)
                print(json.dumps(progress), flush=True)
                last_report = time.monotonic()
            halt.wait(1)
    finally:
        halt.set()
        pool.shutdown(wait=True)
        db.close()
    with sqlite3.connect((NATIVE / "decisions.sqlite3").resolve().as_uri() + "?mode=ro", uri=True) as db_read:
        staged = NATIVE / "results.staging"
        write_jsonl(staged, (json.loads(s) for (s,) in db_read.execute("select record from traces order by id")))
        staged.replace(NATIVE / "results.jsonl")
    final = dict(total=len(cases), completed=len(done), endpoints=len(active), unique=len(cached),
                 origins=dict(counts), retry_events=sum(attempts.values()), updated=now())
    save_json_atomic(NATIVE / "progress.json", final)
    print(json.dumps(final), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--registry", type=Path, default=DEFAULT_REGISTRY)
    run(parser.parse_args().registry)
