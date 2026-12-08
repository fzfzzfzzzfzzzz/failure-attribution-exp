"""Seal complete four-way and binary native KEV menus for the two external benchmarks."""
import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
from itertools import combinations
import json
from pathlib import Path
import statistics
import subprocess

from kev4b_invariance_pull import fetch_files
from kev4b_signal_collect import digest, lines, reject_labels
from kev4b_signal_design import dump, frozen, read, rowkey
from kev4b_three_design import probe, sha

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/kev4b_cross_benchmark_20261202"
REFERENCE = ROOT / "results/kev4b_probability_20261202/new"
HOST = "lab151"
REMOTE = "~/failure-attribution-exp-20261104/results/kev4b_cross_benchmark_20261202"
POOL = list("ABCD")
NAMES = {"arc": "ARC-Challenge", "race": "RACE-high"}


def ssh(host, command, check=True):
    return subprocess.run(["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10",
                           "-o", "ServerAliveInterval=10", "-o", "ServerAliveCountMax=2",
                           host, command], capture_output=True, timeout=50, check=check)


def inventory():
    from concurrent.futures import ThreadPoolExecutor

    def poll(host):
        cmd = ("date -u && nvidia-smi --query-gpu=index,uuid,name,compute_mode,memory.used,utilization.gpu "
               "--format=csv,noheader,nounits && nvidia-smi --query-compute-apps=gpu_uuid,pid,used_gpu_memory "
               "--format=csv,noheader,nounits")
        reply = ssh(host, cmd, check=False)
        return host, {"exit": reply.returncode, "output": reply.stdout.decode().splitlines(),
                      "error": reply.stderr.decode().splitlines()}

    with ThreadPoolExecutor() as pool:
        inventory = dict(pool.map(poll, ("lab151","lab154","lab157","lab158","lab-a100")))
    report = {"observed_utc": datetime.now(timezone.utc).isoformat(), "selected_host": HOST,
              "selected_gpus": [1,2], "inventory": inventory,
              "reason": "Free compute-enabled cards with the exact released weights, vendor code and Python stack already installed."}
    OUT.mkdir(parents=True, exist_ok=True)
    frozen(OUT/"initial_gpu_inventory.json",dump([report]))
    print(HOST, inventory[HOST], flush=True)


def schedule():
    menus = [probe(POOL)]
    for left, right in combinations(POOL, 2):
        menus.extend((probe([left,right]), probe([right,left])))
    return menus


def prepare(part):
    source = OUT / f"{part}_inputs.jsonl"
    qs = read(source)
    stage = OUT / part
    stage.mkdir(parents=True, exist_ok=True)
    assert qs and len({rowkey(q) for q in qs}) == len(qs)
    plans = []
    for q in qs:
        reject_labels(q)
        assert q["dataset"] == NAMES[part] and q["evidence"] and q["instruction"] and q["question_id"]
        assert [c["id"] for c in q["candidates"]] == POOL and all(c["text"] for c in q["candidates"])
        plans.append({"dataset":q["dataset"], "qid":q["qid"], "probes":schedule()})
    frozen(stage/"inputs.jsonl",source.read_bytes())
    frozen(stage/"probe_manifest.jsonl",dump(plans))
    freeze = {"source":part, "questions":len(qs), "queries":13*len(qs), "inputs_sha256":sha(source),
              "manifest_sha256":sha(stage/"probe_manifest.jsonl"), "protocol_sha256":sha(Path(__file__)),
              "allow_truncation":False, "schedule":"Original ABCD, then lexicographic unordered pairs each in both orientations. Identical semantic and display letters. No inference reuse."}
    frozen(stage/"collection_plan.json",dump([freeze]))
    print(part,len(qs),freeze["queries"],flush=True)


def bundle(part):
    stage = OUT / part
    plan = json.loads((stage/"collection_plan.json").read_bytes())
    assert plan["protocol_sha256"] == sha(Path(__file__))
    fetch_files(part,OUT,REMOTE,host=HOST)
    complete = json.loads((stage/"complete.json").read_bytes())
    assert complete["responses_sha256"] == sha(stage/"responses.jsonl")
    assert plan["manifest_sha256"] == sha(stage/"probe_manifest.jsonl") and plan["inputs_sha256"] == sha(stage/"inputs.jsonl")
    results = []
    encoded = set()
    counts, workers = Counter(), Counter()
    durations, admitted_lengths = [], []
    forwards = processed = 0
    reqs, expected = lines(stage/"responses.jsonl"), lines(stage/"expected_encodings.jsonl")
    for q in lines(stage/"inputs.jsonl"):
        views = []
        evidence_hash = hashlib.sha256(q["evidence"].encode()).hexdigest()
        for p in schedule():
            m, e = next(reqs), next(expected)
            assert rowkey(q) == rowkey(m) == rowkey(e) and m["probe_id"] == e["probe_id"] == p["probe_id"]
            assert m["display"] == m["order"] == m["returned_keys"] == p["display"] == p["order"]
            assert m["status"] == "ok" and m["run_id"] == complete["run_id"] and m["forwards"] == 2
            assert m["tokens"] == e["tokens"] and m["input_ids_sha256"] == e["input_ids_sha256"]
            assert m["evidence_sha256"] == evidence_hash and len(m["logits"]) == len(p["order"])
            views.append({k:m[k] for k in ("order","display","logits","tokens","forwards","processed_tokens",
                                           "seconds","input_ids_sha256")})
            encoded.add(m["input_ids_sha256"])
            admitted_lengths.append(m["tokens"])
            durations.append(m["seconds"])
            workers[m["worker"]] += 1
            counts[len(p["order"])] += 1
            forwards += m["forwards"]
            processed += m["processed_tokens"]
        assert len({v["input_ids_sha256"] for v in views}) == 13
        out = {k:q[k] for k in ("dataset","qid","group","source_split","split")}
        out.update(pool=POOL, original=views[0], pairs=views[1:])
        results.append(out)
    assert next(reqs,None) is None and next(expected,None) is None
    n = len(results)
    assert n == complete["questions"] == complete["measured_questions"] == plan["questions"]
    assert counts == {4:n, 2:12*n} and sum(counts.values()) == complete["menus"] == plan["queries"]
    assert forwards == 2*sum(counts.values())
    output = OUT / f"{part}_bundles.jsonl"
    frozen(output, dump(results))
    audit = {"questions":n, "menus":13*n, "menu_sizes":dict(counts), "forwards":forwards, "processed_tokens":processed,
             "physical_requests":13*n, "reused_requests":0, "synchronized_model_seconds":sum(durations),
             "physical_seconds_min_median_max":[min(durations),statistics.median(durations),max(durations)],
             "admitted_tokens_min_median_max":[min(admitted_lengths),statistics.median(admitted_lengths),max(admitted_lengths)],
             "distinct_input_encodings":len(encoded), "workers":dict(workers), "input_sha256":plan["inputs_sha256"],
             "expected_encodings_sha256":sha(stage/"expected_encodings.jsonl"),"native_responses_sha256":complete["responses_sha256"],
             "bundles_sha256":sha(output), "schedule_sha256":plan["manifest_sha256"]}
    frozen(stage/"bundle_audit.json",dump([audit]))
    print(part, audit, flush=True)


def summarize():
    model = json.loads((REFERENCE/"model.json").read_bytes())
    baseline = json.loads((REFERENCE/"identity.json").read_bytes())
    stages, releases, encodings = {}, {}, {}
    for part in NAMES:
        stage = OUT / part
        assert json.loads((stage/"model.json").read_bytes()) == model
        identity = json.loads((stage/"identity.json").read_bytes())
        for field in ("model","dtype","label_mode","collector_sha256","shared_collector_sha256","adapter_sha256"):
            assert identity[field] == baseline[field]
        assert digest(identity) == json.loads((stage/"complete.json").read_bytes())["run_id"]
        dispatch = [json.loads(p.read_bytes()) for p in sorted(stage.glob("dispatch_*.json"))]
        assert dispatch and all(g["memory_used_mib"]<=700 and g["utilization_percent"]<=5
                                for d in dispatch for g in d["preflight"].values())
        info = json.loads((stage/"bundle_audit.json").read_bytes())
        info["dispatch"] = dispatch
        stages[part] = info
        raw = ssh(HOST,f"cat {REMOTE}/{part}_gpu_release.json").stdout
        frozen(OUT/f"{part}_gpu_release.json", raw)
        releases[part] = json.loads(raw)
        assert releases[part]["all_staged_model_workers_finished"] and releases[part]["alias"]==HOST
        encodings[part] = {m["input_ids_sha256"] for m in lines(stage/"expected_encodings.jsonl")}
    totals = {k:sum(s[k] for s in stages.values()) for k in ("questions","menus","forwards","processed_tokens",
                                                            "physical_requests","reused_requests","synchronized_model_seconds")}
    totals["unique_tokenizations"] = len(set.union(*encodings.values()))
    totals["cross_source_token_overlap"] = len(set.intersection(*encodings.values()))
    report = {"host":HOST,"model":model,"total":totals,"stages":stages,"release":releases,"strict_admission":True,
              "state_token_limit":65536,"branch_token_limit":73728}
    frozen(OUT/"collection_audit.json",(json.dumps(report,indent=2)+"\n").encode())
    print(totals,flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action",choices=("inventory","prepare","pull","summary"))
    cli.add_argument("part",choices=NAMES,nargs="?")
    args = cli.parse_args()
    if args.action == "inventory":
        inventory()
    elif args.action == "summary":
        summarize()
    else:
        {"prepare":prepare,"pull":bundle}[args.action](args.part)
