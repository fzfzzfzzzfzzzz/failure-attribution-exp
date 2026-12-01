"""Repeat the archived Kev walks and final decisions on the frozen development cohort."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, wait, FIRST_COMPLETED
import json
from pathlib import Path
import sqlite3
import threading
import time

import kev_final_evidence_run as evidence
import kev_investigation_policy as investigation
import kev_original_pool4_run as pool4
import kev_recursive_full_run as full_walk
import kev_recursive_train_run as walk
from kev_final_confidence import ranked_disagreements
from fa_exp.io import digest, read_json, read_jsonl, sha256_file, write_json, write_jsonl
from fa_exp.models.kev import KevSystemOne
from fa_exp.prompts.build import Encoder

ROOT = walk.ROOT
RUN = ROOT / "results/kev_unfinetuned_dev"
OUT = RUN / "walks"


def public_walks(case, ask, encoder):
    """Compute decisions from a single public record. Gold is joined downstream."""
    state = full_walk.complete_state(case)
    base = case["baseline_choice"]
    local = walk.trace_result(case, ask, "keep_initial_if_no_move")
    full = full_walk.full_walk(case, state, ask)
    record = dict(trace_id=case["trace_id"], baseline=base, top3=case["baseline_ranked"][:3],
                  p_initial=case["baseline_probs"][base], local=local, full=full,
                  investigation=dict(branches={}, final_routes={}, final_judgments={}),
                  controls={}, predictions={})
    preds = record["predictions"]
    for scope, archived in (("local", local), ("full", full)):
        for arm, branches in archived["branches"].items():
            ends = {b["path"][-1] for b in branches}
            steps = [s for s in case["steps"] if s["step_id"] in ends]
            options = [s["step_id"] for s in steps]
            moved = any(len(b["path"]) > 1 for b in branches)
            pred = archived["predictions"][arm]
            guard_key = archived["final_judgments"][arm]
            preds[f"{scope}_{arm}_guard"] = pred
            if moved or len(ends) == 1:
                always, decision_key = pred, guard_key
            else:
                final_context = state if scope == "full" else full_walk.complete_state(dict(case, steps=steps))
                d = ask(investigation.final_request(case, final_context, options))
                always, decision_key = d["choice"], d["key"]
            preds[f"{scope}_{arm}_always"] = always
            record["controls"][f"{scope}_{arm}_always"] = decision_key
            if scope == "local":
                if moved and len(ends) > 1:
                    d = ask(investigation.final_request(case, state, options))
                    restored, restored_key = d["choice"], d["key"]
                else:
                    restored, restored_key = pred, None
                preds[f"local_{arm}_restore_full"] = restored
                record["controls"][f"local_{arm}_restore_full"] = restored_key

    for arm in investigation.ARMS:
        branches, pred, route, key = investigation.run_arm(case, state, arm, ask)
        record["investigation"]["branches"][arm] = branches
        record["investigation"]["final_routes"][arm] = route
        record["investigation"]["final_judgments"][arm] = key
        preds[arm] = pred
    requests = {}
    expanded = pool4.assemble(case, full, requests, {}, encoder)
    choices = {key:ask(req)["choice"] for key,req in requests.items()}
    expanded["predictions"] = {arm:choices[key] if key else base for arm,key in expanded["keys"].items()}
    record["pool4"] = expanded
    preds.update(expanded["predictions"])
    challenger = full["predictions"]["dependency"]
    decision = evidence.predict_case(case, full, ask) if base != challenger else None
    record["evidence"] = decision
    preds["plain"] = decision["plain_choice"] if decision else base
    preds["evidence"] = decision["evidence_choice"] if decision else base
    preds["confidence_half"] = challenger if record["p_initial"] < 0.5 else base
    return record


def add_matched_confidence(rows):
    decisions = {r["trace_id"]:dict(trace_id=r["trace_id"], initial=r["baseline"],
                 search=r["predictions"]["full_dependency_guard"], p_initial=r["p_initial"]) for r in rows}
    k = sum(r["predictions"]["evidence"] != r["baseline"] for r in rows)
    accepted = {v["trace_id"] for v in ranked_disagreements(decisions)[:k]}
    for r in rows:
        decision = decisions[r["trace_id"]]
        r["predictions"]["confidence_matched"] = decision["search"] if r["trace_id"] in accepted else r["baseline"]


REVISION = "formal-p3@12ecc66d265509fdc24f454f5acdbfb14ff3242f7e6ebf0f9f8ed9425e52395a"


def main(registry, limit):
    data_path = RUN / "public_inputs.jsonl"
    freeze_path = ROOT / "data/splits/p3_formal_v1_freeze.json"
    settings = read_json(freeze_path)
    cases = {c["trace_id"]:c for c in read_jsonl(data_path)}
    if sorted(cases) != sorted(settings["splits"]["dev"]) or len(cases) != 140:
        raise ValueError("Require all 140 frozen development traces")
    OUT.mkdir(parents=True, exist_ok=True)
    reference = read_json(ROOT / "results/p5_origin_diagnostic_v1/stock_checkpoint.json")
    manifest = dict(split="dev", input_sha256=sha256_file(data_path), freeze_sha256=sha256_file(freeze_path),
                    model_revision=REVISION, weights=reference, tag="zs_unmerged",
                    implementation={Path(m).name:sha256_file(m) for m in
                    (__file__, walk.__file__, full_walk.__file__, investigation.__file__, pool4.__file__,
                     evidence.__file__, ROOT/"scripts/kev_final_confidence.py")})
    manifest_file = OUT / "manifest.json"
    if manifest_file.exists() and read_json(manifest_file) != manifest:
        raise ValueError("Resume identity changed")
    write_json(manifest_file, manifest)
    enc = Encoder(ROOT / settings["prompt_config"]["tokenizer_json"])
    db = sqlite3.connect(OUT/"decisions.sqlite3", check_same_thread=False)
    db.execute("PRAGMA journal_mode=WAL")
    db.execute("CREATE TABLE IF NOT EXISTS decisions (key TEXT PRIMARY KEY,response TEXT NOT NULL)")
    db.execute("CREATE TABLE IF NOT EXISTS traces (id TEXT PRIMARY KEY,record TEXT NOT NULL)")
    db.commit()
    done = {r[0] for r in db.execute("SELECT id FROM traces")}
    if not done <= set(cases):
        raise ValueError("Unexpected prior walk IDs")
    cached = {k:json.loads(s) for k,s in db.execute("SELECT key,response FROM decisions")}
    lock = threading.Lock()
    transport_errors = Counter()

    def run_case(tid, url):
        client = KevSystemOne(url, timeout=300)
        state_tokens = {}

        def ask(req):
            state = req["state"]
            if state not in state_tokens:
                state_tokens[state] = len(enc.ids(state))
            expected = state_tokens[state] + enc.count_request(dict(req, state=""))
            criteria = req["questions"]["decisive_step"]["criteria"]
            key = walk.request_key(req)
            with lock:
                answer = cached.get(key)
            if answer is None:
                body = client.predict(req)
                provenance = body["provenance"]
                ck = provenance["checkpoint_identity"]
                if (provenance["model_revision"] != REVISION or REVISION != "formal-p3@"+digest(ck) or
                        ck["tag"] != "zs_unmerged" or any(ck[k] != v for k,v in reference.items()) or
                        provenance["kernel_environment"]["dtype"] != "bfloat16"):
                    raise ValueError(f"Unexpected Kev checkpoint on {url}")
                result = body["answers"]["decisive_step"]
                answer = dict(key=key, choice=result["choice"], probabilities=result["probabilities"],
                              tokens=body["usage"]["input_tokens"], model_revision=REVISION,
                              endpoint=url, latency_ms=body["latency_ms"], dtype="bfloat16")
                full_walk.check(answer, key, criteria, expected, REVISION)
                with lock:
                    if key not in cached:
                        db.execute("INSERT INTO decisions VALUES (?,?)",(key,json.dumps(answer)))
                        db.commit()
                        cached[key] = answer
                    answer = cached[key]
            full_walk.check(answer, key, criteria, expected, REVISION)
            return answer

        return public_walks(cases[tid], ask, enc)

    # Longest records first so very long full-context calls do not form a slow tail.
    pending = sorted(set(cases)-done, key=lambda t: sum(len(s["content"]) for s in cases[t]["steps"]))
    active, retry_at = {}, {}

    def log_progress():
        with lock:
            p = dict(total=len(cases), completed=len(done), unique=len(cached),
                     transport_errors=sum(transport_errors.values()), active=len(active), updated=walk.now())
        temp = OUT/"progress.staging"
        write_json(temp,p)
        temp.replace(OUT/"progress.json")
        print(json.dumps(p), flush=True)

    with ThreadPoolExecutor(max_workers=limit) as pool:
        last = 0.0
        while pending or active:
            urls = (registry.read_text(encoding="utf-8-sig").splitlines()
                    if registry.is_file() and pending else [])
            busy = {url for tid,url in active.values()}
            for raw in list(dict.fromkeys(urls))[:limit]:
                url = raw.strip()
                if not url or not pending or url in busy or time.monotonic() < retry_at.get(url,0):
                    continue
                if not url.startswith("http://127.0.0.1:"):
                    raise ValueError(f"Unexpected registry URL {url}")
                tid = pending.pop()
                active[pool.submit(run_case,tid,url)] = (tid,url)
            if active:
                finished, _ = wait(active, timeout=1, return_when=FIRST_COMPLETED)
                for future in finished:
                    tid,url = active.pop(future)
                    try:
                        record = future.result()
                    except (RuntimeError,OSError) as exc:
                        if "HTTP 422" in str(exc):
                            raise
                        transport_errors[url] += 1
                        retry_at[url] = time.monotonic()+8
                        pending.insert(0,tid)
                        with (OUT/"transport_errors.jsonl").open("a",encoding="utf-8") as log:
                            log.write(json.dumps(dict(trace_id=tid,url=url,error=str(exc),time=walk.now()))+"\n")
                        continue
                    with lock:
                        db.execute("INSERT INTO traces VALUES (?,?)",(tid,json.dumps(record)))
                        db.commit()
                        done.add(tid)
            else:
                time.sleep(1)
            if time.monotonic()-last >= 20:
                log_progress()
                last = time.monotonic()
    results = [json.loads(s) for (s,) in db.execute("SELECT record FROM traces ORDER BY id")]
    add_matched_confidence(results)
    staged = OUT / "results.staging"
    write_jsonl(staged,results)
    db.execute("PRAGMA wal_checkpoint(TRUNCATE)")
    db.close()
    staged.replace(OUT / "results.jsonl")
    log_progress()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--registry",type=Path,default=RUN/"infrastructure/urls.txt")
    parser.add_argument("--limit",type=int,default=9)
    args = parser.parse_args()
    main(args.registry,args.limit)

