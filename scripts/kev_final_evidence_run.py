"""Rejudge frozen dependency disagreements with a plain pair and a downstream-evidence pair."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from queue import Empty, Queue
import sqlite3
import threading
import time

from kev_recursive_full_run import ROOT, complete_state, check
from kev_recursive_train_run import request_key
from fa_exp.io import read_json, read_jsonl, sha256_file, write_json
from fa_exp.models.kev import KevSystemOne
from fa_exp.prompts.build import Encoder, INSTRUCTIONS

INPUT = ROOT / "results/kev_recursive_train_20261127/public_inputs.jsonl"
FULL = ROOT / "results/kev_recursive_full_context_20261128"
OUT = ROOT / "results/kev_final_evidence_20261128"
NATIVE = OUT / "native"
KINDS = ("adoption", "correction")
QUESTIONS = {
    "adoption": (
        "Find a later step that actually uses a specific mistaken claim, decision or artifact from {sid} "
        "to act, reason or produce the final answer. Prefer the strongest explicit link. "
        "Sharing a topic, discussing an error or repeating it only to reject it does not count. "
        "Choose none when the record does not establish both a mistake and its later use."
    ),
    "correction": (
        "Find a later step that actually corrects, replaces or neutralizes a specific mistake from {sid}. "
        "Look for the corrected claim, decision or artifact. Merely raising doubts or promising a check "
        "does not establish a correction. Choose none when no such correction is evidenced."
    ),
}
FINAL = (
    "Diagnose the failed execution. Compare the two candidate steps against the original task. "
    "For each candidate, identify its specific error if any, inspect whether later work adopted it "
    "and whether a correction actually prevented it from affecting the outcome. The suggested links "
    "below are model predictions: verify them in the original steps. A later step can directly spoil "
    "the final output without further consumers. Missing evidence of adoption does not imply correction. "
    "Prefer the step whose correction would most likely avert this failure; distinguish an originating "
    "mistake from an agent simply reporting its consequences. Select one candidate."
)


def request(state, prompt, criteria):
    return dict(model="kev-4b", state=state, questions={
        "decisive_step": dict(type="choice", instructions=prompt, criteria=criteria)})


def witness_request(case, state, sid, kind):
    steps = case["steps"]
    idx = next(i for i, s in enumerate(steps) if s["step_id"] == sid)
    later = steps[idx + 1:]
    if not later:
        return None
    criteria = {s["step_id"]: case["criteria"].get(s["step_id"],
                f"Agent {s['agent_id'] or 'environment'}; {s['kind']}") for s in later}
    criteria["none"] = "No supported later step in the recorded trajectory."
    return request(state, QUESTIONS[kind].format(sid=sid), criteria)


def pair_request(case, state, pair, witnesses=None):
    criteria = {sid: case["criteria"][sid] for sid in pair}
    if witnesses is None:
        return request(state, INSTRUCTIONS["v3"], criteria)
    pointers = {(w["candidate"], w["kind"]): w["choice"] for w in witnesses}
    statements = [f"{sid}: later use = {pointers[sid, 'adoption']}; later correction = {pointers[sid, 'correction']}"
                  for sid in pair]
    return request(state, FINAL + "\nSuggested links to check:\n" + "\n".join(statements), criteria)


def predict_case(case, record, ask):
    state = complete_state(case)
    base = record["baseline"]
    challenger = record["predictions"]["dependency"]
    pair = [s["step_id"] for s in case["steps"] if s["step_id"] in {base, challenger}]
    assert len(pair) == 2
    witnesses = []
    for sid in pair:
        for kind in KINDS:
            req = witness_request(case, state, sid, kind)
            answer = ask(req) if req is not None else None
            witnesses.append(dict(candidate=sid, kind=kind, tested=answer is not None,
                                  choice=answer["choice"] if answer else "none",
                                  key=answer["key"] if answer else None))
    result = dict(trace_id=case["trace_id"], baseline=base, challenger=challenger, witnesses=witnesses)
    for name, notes in (("plain", None), ("evidence", witnesses)):
        decision = ask(pair_request(case, state, pair, notes))
        probs = decision["probabilities"]
        result[name + "_choice"] = challenger if probs[challenger] > probs[base] else base
        result[name + "_key"] = decision["key"]
        result[name + "_probabilities"] = probs
    return result


def run(urls):
    NATIVE.mkdir(exist_ok=True, parents=True)
    identity = read_json(FULL / "native/manifest.json")
    path = FULL / "native/results.jsonl"
    manifest = dict(source=sha256_file(INPUT), paths=sha256_file(path), model=identity["model_revision"],
                    checkpoint=identity["checkpoint"], script=sha256_file(__file__),
                    policy="Original chronological order. Same IDs pass through. Strict win required to replace Top1.",
                    witness_prompts=QUESTIONS, final_prompt=FINAL, plain_prompt=INSTRUCTIONS["v3"])
    if manifest["source"] != identity["input_sha256"]:
        raise ValueError("Frozen inputs changed")
    path_manifest = NATIVE / "manifest.json"
    if path_manifest.exists() and read_json(path_manifest) != manifest:
        raise ValueError("Resume manifest changed")
    write_json(path_manifest, manifest)
    records = {r["trace_id"]: r for r in read_jsonl(path)}
    cases = list(read_jsonl(INPUT))
    if len(cases) != 1181 or len(records) != len(cases) or {c["trace_id"] for c in cases} != set(records):
        raise ValueError("Frozen corpus coverage mismatch")
    disagreements = []
    for c in cases:
        rec = records[c["trace_id"]]
        if rec["baseline"] != c["baseline_choice"] or rec["top3"] != c["baseline_ranked"][:3]:
            raise ValueError("Frozen initial candidates changed")
        if rec["baseline"] != rec["predictions"]["dependency"]:
            disagreements.append(c)
    out = NATIVE / "decisions.jsonl"
    done = {r["trace_id"] for r in read_jsonl(out)} if out.exists() else set()
    targets = {c["trace_id"] for c in disagreements}
    if not done <= targets:
        raise ValueError("Unexpected prior output")
    q = Queue()
    for c in sorted(disagreements, key=lambda c: -sum(len(s["content"]) for s in c["steps"])):
        if c["trace_id"] not in done:
            q.put(c)
    tokenizer = read_json(ROOT / "data/splits/p3_formal_v1_freeze.json")["prompt_config"]["tokenizer_json"]
    enc = Encoder(ROOT / tokenizer)
    db = sqlite3.connect(NATIVE / "calls.sqlite3", check_same_thread=False)
    db.execute("CREATE TABLE IF NOT EXISTS calls (key TEXT PRIMARY KEY, response TEXT NOT NULL)")
    db.commit()
    with sqlite3.connect((FULL / "native/decisions.sqlite3").resolve().as_uri() + "?mode=ro", uri=True) as orig:
        archive = dict(orig.execute("SELECT key,response FROM decisions"))
    lock = threading.Lock()
    failures = []
    print(f"Disagreements {len(targets)}, remaining {q.qsize()}, endpoints {len(urls)}", flush=True)

    def worker(url):
        client = KevSystemOne(url, timeout=180)

        def ask(req):
            key = request_key(req)
            criteria = req["questions"]["decisive_step"]["criteria"]
            tokens = enc.count_request(req)
            with lock:
                saved = db.execute("SELECT response FROM calls WHERE key=?", (key,)).fetchone()
            if saved:
                answer = json.loads(saved[0])
            elif key in archive:
                answer = dict(json.loads(archive[key]), origin="identical_frozen_request")
            else:
                for attempt in range(3):
                    try:
                        body = client.predict(req)
                        break
                    except (OSError, RuntimeError) as exc:
                        if attempt == 2 or "422" in str(exc):
                            raise
                        time.sleep(2 ** attempt)
                provenance = body["provenance"]
                if (provenance["checkpoint_identity"] != manifest["checkpoint"]
                        or provenance["kernel_environment"]["dtype"] != "bfloat16"):
                    raise ValueError("Wrong model or precision")
                a = body["answers"]["decisive_step"]
                answer = dict(key=key, choice=a["choice"], probabilities=a["probabilities"],
                              tokens=body["usage"]["input_tokens"], model_revision=provenance["model_revision"],
                              origin="native", endpoint=url)
            check(answer, key, criteria, tokens, manifest["model"])
            if not saved:
                with lock:
                    db.execute("INSERT OR IGNORE INTO calls VALUES (?, ?)", (key, json.dumps(answer)))
                    db.commit()
            return answer

        while True:
            try:
                case = q.get_nowait()
            except Empty:
                return
            tid = case["trace_id"]
            try:
                res = predict_case(case, records[tid], ask)
            except (OSError, RuntimeError, ValueError) as exc:
                with lock:
                    failures.append(tid)
                    print(f"Incomplete {tid} on {url}: {exc}", flush=True)
                continue
            with lock:
                with out.open("a", encoding="utf-8") as stream:
                    stream.write(json.dumps(res) + "\n")
                done.add(tid)
                if len(done) % 10 == 0 or len(done) == len(targets):
                    print(f"Completed {len(done)}/{len(targets)}", flush=True)

    try:
        with ThreadPoolExecutor(max_workers=len(urls)) as pool:
            for f in [pool.submit(worker, u) for u in urls]:
                f.result()
    finally:
        db.close()
    if done != targets:
        raise RuntimeError(f"{len(targets - done)} incomplete; resume this run with healthy endpoints")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--urls", nargs="+", required=True)
    run(parser.parse_args().urls)
