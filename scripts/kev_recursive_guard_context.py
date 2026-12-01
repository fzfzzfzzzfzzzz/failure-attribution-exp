"""Paired diagnostic on mistaken endpoint decisions: keep options fixed and restore the other full steps."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
from queue import Empty, Queue
import sqlite3
import sys
from threading import Lock
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from fa_exp.io import read_json, read_jsonl, sha256_file, write_json, write_jsonl
from fa_exp.models.kev import KevSystemOne
from fa_exp.prompts.build import Encoder, INSTRUCTIONS

OLD = ROOT / "results/kev_recursive_train_20261127"
OUT = ROOT / "results/kev_recursive_train_guard_20261128/context_control"


def key(request):
    packed = json.dumps(request, ensure_ascii=False, separators=(",", ":")).encode()
    return hashlib.sha256(packed).hexdigest()


def request_for(case, steps, endpoints):
    lines = [f"{s['step_id']} | Agent {s['agent_id'] or 'environment'} | {s['kind']}\n{s['content']}" for s in steps]
    return dict(model="kev-4b", state="Task:\n"+case["task_query"]+"\n\nFailed execution, in chronological order:\n"+"\n\n".join(lines),
                questions={"decisive_step":dict(type="choice", instructions=INSTRUCTIONS["v3"],
                                                 criteria={sid:case["criteria"][sid] for sid in endpoints})})


def run(urls):
    OUT.mkdir(parents=True, exist_ok=True)
    public = {r["trace_id"]:r for r in read_jsonl(OLD/"public_inputs.jsonl")}
    labels = {r["trace_id"]:set(r["gold_steps"]) for r in read_jsonl(OLD/"evaluation/train_labels.jsonl")}
    plan, requests = [], {}
    for rec in read_jsonl(OLD / "native/results.jsonl"):
        tid = rec["id"]
        case, gold = public[tid], labels[tid]
        if rec["baseline"] not in gold:
            continue
        for arm, branches in rec["branches"].items():
            if all(len(b["path"]) == 1 for b in branches) or rec["predictions"][arm] in gold:
                continue
            final_ids = {b["path"][-1] for b in branches}
            if not final_ids.intersection(gold):
                continue
            local_steps = [s for s in case["steps"] if s["step_id"] in final_ids]
            opts = [s["step_id"] for s in local_steps]
            local = request_for(case, local_steps, opts)
            if key(local) != rec["final_judgments"][arm]:
                raise ValueError(f"Local decision does not match sealed original at {tid}/{arm}")
            full = request_for(case, case["steps"], opts)
            full_key = key(full)
            requests[full_key] = full
            plan.append(dict(trace_id=tid, arm=arm, local_choice=rec["predictions"][arm], local_key=key(local),
                             endpoints=opts, full_key=full_key))
    write_jsonl(OUT/"paired_cases.jsonl", plan)
    expected = read_json(ROOT/"results/paper_evidence_ceiling_20261127/run/identity.json")
    enc = Encoder(ROOT/read_json(ROOT/"data/splits/p3_formal_v1_freeze.json")["prompt_config"]["tokenizer_json"])
    native = OUT/"full_context_predictions.jsonl"
    saved = {d["key"]:d for d in read_jsonl(native)} if native.exists() else {}
    if not saved.keys() <= requests.keys():
        raise ValueError("Existing predictions outside current plan")
    pending = Queue()
    with sqlite3.connect((OLD/"native/decisions.sqlite3").resolve().as_uri()+"?mode=ro", uri=True) as db:
        for k,req in requests.items():
            if k in saved:
                continue
            old = db.execute("SELECT response FROM decisions WHERE key=?", (k,)).fetchone()
            if old:
                row = dict(json.loads(old[0]), source="identical_native_request")
                with native.open("a", encoding="utf-8") as handle:
                    handle.write(json.dumps(row)+"\n")
                saved[k] = row
            else:
                pending.put((k, req))
    print(f"Paired cases {len(plan)}, distinct {len(requests)}, need new native judgments {pending.qsize()}", flush=True)
    if not urls and not pending.empty():
        return
    lock = Lock()

    def worker(url):
        client = KevSystemOne(url, timeout=240)
        while True:
            try:
                k, req = pending.get_nowait()
            except Empty:
                return
            for attempt in range(3):
                try:
                    body = client.predict(req)
                    break
                except (OSError, RuntimeError):
                    if attempt == 2:
                        raise
                    time.sleep(2 ** attempt)
            prov = body["provenance"]
            if (prov["checkpoint_identity"] != expected["checkpoint_identity"] or
                    prov["kernel_environment"]["dtype"] != "bfloat16" or prov["model_revision"] != expected["model_revision"]):
                raise ValueError("Unexpected frozen model or precision")
            ans = body["answers"]["decisive_step"]
            row = dict(key=k, choice=ans["choice"], probabilities=ans["probabilities"], tokens=body["usage"]["input_tokens"],
                       model_revision=prov["model_revision"], source="native_full_context", endpoint=url)
            with lock:
                with native.open("a", encoding="utf-8") as handle:
                    handle.write(json.dumps(row)+"\n")
                saved[k] = row

    with ThreadPoolExecutor(max_workers=max(1,len(urls))) as workers:
        futures = [workers.submit(worker, url) for url in urls]
        for f in futures:
            f.result()
    for k, req in requests.items():
        d = saved[k]
        if (d["model_revision"] != expected["model_revision"] or d["tokens"] != enc.count_request(req)
                or list(d["probabilities"]) != list(req["questions"]["decisive_step"]["criteria"])
                or d["probabilities"][d["choice"]] != max(d["probabilities"].values())):
            raise ValueError(f"Restored context response mismatch at {k}")
    counts = {}
    for row in plan:
        a = counts.setdefault(row["arm"], Counter())
        full = saved[row["full_key"]]
        ok = full["choice"] in labels[row["trace_id"]]
        a.update(cases=1, corrected=int(ok), still_wrong=int(not ok))
        row.update(full_choice=full["choice"],corrected=ok)
    write_jsonl(OUT/"scored_pairs.jsonl",plan)
    summary = dict(selection="Baseline correct, at least one accepted move, endpoint-only prediction wrong, eligible gold endpoint present. "
                   "Retrospective diagnostic, not an estimate of a full-train deployment gain.",
                   change="Identical model, prompt and ordered endpoint choices. Add all remaining complete public trace steps in chronological order.",
                   arm_counts=counts, paired_trajectories=len({r["trace_id"] for r in plan}), unique_requests=len(requests),
                   maximum_input_tokens=max(d["tokens"] for d in saved.values()),
                   sources=Counter(d["source"] for d in saved.values()),
                   public_sha256=sha256_file(OLD/"public_inputs.jsonl"), responses_sha256=sha256_file(native))
    write_json(OUT/"summary.json",summary)
    print(json.dumps(summary),flush=True)


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--urls", nargs="*", default=[])
    run(parser.parse_args().urls)
