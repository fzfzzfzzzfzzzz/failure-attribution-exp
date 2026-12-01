"""Factorial final-choice experiment on the original, frozen dependency paths."""
from collections import Counter, deque
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
import json
import sqlite3
import time

from kev_recursive_full_run import INPUT, OLD, OUT as OLD_NATIVE, ROOT, check, complete_state
from kev_recursive_train_run import now, request_key
from fa_exp.io import read_json, read_jsonl, sha256_file, write_json, write_jsonl
from fa_exp.models.kev import KevSystemOne
from fa_exp.prompts.build import Encoder, INSTRUCTIONS

OUT = ROOT / "results/kev_original_pool4_20261128"
NATIVE = OUT / "native"
ARMS = ("end_full", "end_path", "all_full", "all_path")


def assemble(case, old, requests, lengths, enc):
    tid = case["trace_id"]
    seeds = case["baseline_ranked"][:3]
    branches = old["branches"]["dependency"]
    paths = [b["path"] for b in branches]
    if old["top3"] != seeds or seeds != [p[0] for p in paths] or old["baseline"] != seeds[0]:
        raise ValueError(f"Initial choices differ for {tid}")
    row = dict(trace_id=tid, top3=seeds, paths=paths, predictions={}, keys={})
    if all(len(p) == 1 for p in paths):
        row["keys"] = dict.fromkeys(ARMS)
        return row
    visited = {sid for path in paths for sid in path}
    ends = set(seeds) | {p[-1] for p in paths}
    steps = case["steps"]
    path_steps = [s for s in steps if s["step_id"] in visited]
    context = {"full": complete_state(case), "path": complete_state(dict(case, steps=path_steps))}
    sizes = {scope: len(enc.ids(state)) for scope, state in context.items()}
    for arm in ARMS:
        pool, scope = arm.split("_")
        options = ends if pool == "end" else visited
        criteria = {s["step_id"]: case["criteria"][s["step_id"]] for s in path_steps if s["step_id"] in options}
        if set(criteria) != options:
            raise ValueError(f"Missing candidates for {tid}")
        question = dict(type="choice", instructions=INSTRUCTIONS["v3"], criteria=criteria)
        req = dict(model="kev-4b", state=context[scope], questions={"decisive_step":question})
        key = request_key(req)
        row["keys"][arm] = key
        if key not in requests:
            requests[key] = req
            lengths[key] = sizes[scope] + enc.count_request(dict(req, state=""))
    return row


def serve(url, req, key, identity):
    body = KevSystemOne(url, timeout=300).predict(req)
    prov = body["provenance"]
    if prov["checkpoint_identity"] != identity["checkpoint"] or prov["kernel_environment"]["dtype"] != "bfloat16":
        raise ValueError(f"Checkpoint mismatch on {url}")
    ans = body["answers"]["decisive_step"]
    return dict(key=key, choice=ans["choice"], probabilities=ans["probabilities"],
                tokens=body["usage"]["input_tokens"], model_revision=prov["model_revision"],
                origin="native_single", endpoint=url, latency_ms=body["latency_ms"])


def main():
    NATIVE.mkdir(parents=True, exist_ok=True)
    oldfile = OLD_NATIVE / "results.jsonl"
    identity = read_json(OLD_NATIVE / "manifest.json")
    audit = read_json(OLD_NATIVE.parent / "evaluation/replay_audit.json")["sha256"]
    archives = {"identical_full": OLD_NATIVE / "decisions.sqlite3",
                "identical_local": OLD / "native/decisions.sqlite3"}
    hashes = {name: sha256_file(path) for name, path in archives.items()}
    paths_hash, public_hash = sha256_file(oldfile), sha256_file(INPUT)
    if ((paths_hash, public_hash, hashes["identical_full"], hashes["identical_local"])
            != (audit["predictions"], audit["public"], audit["database_file_after_checkpoint"],
                identity["historical_cache_sha256"]["local"])):
        raise ValueError("Frozen original data or native cache changed")
    manifest = dict(input_sha256=public_hash, paths_sha256=paths_hash, runner_sha256=sha256_file(__file__),
                    checkpoint=identity["checkpoint"], model_revision=identity["model_revision"],
                    historical_cache_sha256=hashes, arms=list(ARMS), instructions=INSTRUCTIONS["v3"],
                    no_movement="keep initial top1 when all three dependency branches stay",
                    path_context="task plus chronological, unique complete visited steps")
    manifest_path = NATIVE / "manifest.json"
    if manifest_path.exists() and read_json(manifest_path) != manifest:
        raise ValueError("Resume configuration differs")
    write_json(manifest_path, manifest)
    records = {r["trace_id"]:r for r in read_jsonl(oldfile)}
    enc = Encoder(ROOT / read_json(ROOT/"data/splits/p3_formal_v1_freeze.json")["prompt_config"]["tokenizer_json"])
    requests, lengths, rows = {}, {}, []
    for case in read_jsonl(INPUT):
        rows.append(assemble(case, records[case["trace_id"]], requests, lengths, enc))
    ids = {r["trace_id"] for r in rows}
    if len(rows) != 1181 or len(ids) != len(rows) or ids != set(records):
        raise ValueError("Frozen trace population differs")
    db = sqlite3.connect(NATIVE/"decisions.sqlite3")
    db.execute("PRAGMA journal_mode=WAL")
    db.execute("CREATE TABLE IF NOT EXISTS decisions (key TEXT PRIMARY KEY, response TEXT NOT NULL)")
    used = {}

    def validate(key, decision):
        criteria = requests[key]["questions"]["decisive_step"]["criteria"]
        check(decision, key, criteria, lengths[key], identity["model_revision"])

    def save(key, decision):
        validate(key, decision)
        db.execute("INSERT INTO decisions VALUES (?,?)", (key, json.dumps(decision)))
        used[key] = decision

    for key, raw in db.execute("SELECT key,response FROM decisions"):
        decision = json.loads(raw)
        validate(key, decision)
        used[key] = decision
    for origin, path in archives.items():
        with sqlite3.connect(path.as_uri()+"?mode=ro&immutable=1", uri=True) as source:
            for key, raw in source.execute("SELECT key,response FROM decisions"):
                if key in requests and key not in used:
                    decision = dict(json.loads(raw), origin=origin)
                    save(key, decision)
        db.commit()
    remaining = deque(sorted(requests.keys()-used.keys(), key=lengths.__getitem__, reverse=True))
    failures = Counter()

    def progress():
        status = dict(traces=len(rows), logical=sum(k is not None for r in rows for k in r["keys"].values()),
                      unique=len(requests), completed=len(used), origins=dict(Counter(r["origin"] for r in used.values())),
                      transport_errors=sum(failures.values()), updated=now())
        write_json(NATIVE/"progress.json", status)
        print(json.dumps(status), flush=True)

    progress()
    active, backoff = {}, {}
    endpoints_file = OUT/"infrastructure/urls.txt"
    last_update = time.monotonic()
    with ThreadPoolExecutor(max_workers=32) as executor:
        while remaining or active:
            if remaining:
                endpoints = endpoints_file.read_text(encoding="utf-8-sig").splitlines() if endpoints_file.exists() else []
                busy = {url for _, url in active.values()}
                for url in dict.fromkeys(line.strip() for line in endpoints if line.strip()):
                    if not remaining:
                        break
                    if url not in busy and time.monotonic() >= backoff.get(url, 0):
                        key = remaining.popleft()
                        active[executor.submit(serve, url, requests[key], key, identity)] = (key, url)
            if active:
                finished, _ = wait(active, timeout=2, return_when=FIRST_COMPLETED)
                for f in finished:
                    key, url = active.pop(f)
                    try:
                        decision = f.result()
                    except (OSError, RuntimeError) as exc:
                        if "HTTP 422" in str(exc):
                            raise
                        failures[url] += 1
                        print(f"{now()} retry {url} {key}: {exc}", flush=True)
                        backoff[url] = time.monotonic() + 10
                        remaining.append(key)
                        continue
                    save(key, decision)
                    db.commit()
            else:
                time.sleep(2)
            if time.monotonic() - last_update >= 20:
                progress()
                last_update = time.monotonic()
    progress()
    for row in rows:
        row["predictions"] = {arm:used[key]["choice"] if key else row["top3"][0] for arm,key in row["keys"].items()}
    stage = NATIVE/"results.pending"
    write_jsonl(stage, sorted(rows, key=lambda r:r["trace_id"]))
    db.execute("PRAGMA wal_checkpoint(TRUNCATE)")
    db.close()
    stage.replace(NATIVE/"results.jsonl")


if __name__ == "__main__":
    main()
