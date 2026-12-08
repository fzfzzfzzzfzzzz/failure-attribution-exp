"""Prepare, dispatch, recover, and audit matched-budget native AQuA depth measurements."""
import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import statistics
import subprocess

from kev4b_aqua_depth_schedule import menus
from kev4b_cross_duels_collect import HOST, ROOT, REFERENCE, ssh
from kev4b_invariance_pull import fetch_files
from kev4b_signal_collect import digest, lines, reject_labels
from kev4b_signal_design import dump, frozen, read, rowkey
from kev4b_three_design import probe, sha


NAME = "kev4b_aqua_depth_20261202"
OUT = ROOT/"results"/NAME
REMOTE_ROOT = "~/failure-attribution-exp-20261104"
REMOTE = f"{REMOTE_ROOT}/results/{NAME}"
STAGES = {"train":600, "test":1600}
DEVICES = [1, 2, 3, 6, 7]
POOL = list("ABCDE")
PROTOCOL = Path(menus.__code__.co_filename)


def schedule(q):
    assignment = menus(*rowkey(q))
    return [(key,probe(order)) for key,orders in assignment.items()
            for order in ([orders] if key == "original" else orders)]


def prepare(stage):
    source = OUT/f"{stage}_inputs.jsonl"
    rows = read(source)
    assert len({rowkey(q) for q in rows}) == len(rows) == STAGES[stage]
    folder = OUT/stage
    folder.mkdir(parents=True,exist_ok=True)
    plans = []
    for q in rows:
        reject_labels(q)
        assert q["dataset"] == "AQuA-RAT" and q["evidence"] and q["instruction"] and q["question_id"]
        assert [c["id"] for c in q["candidates"]] == POOL and all(c["text"] for c in q["candidates"])
        requests = schedule(q)
        assert len({p["probe_id"] for _,p in requests}) == len(requests) == 21
        plans.append({"dataset":q["dataset"],"qid":q["qid"],"probes":[p for _,p in requests]})
    frozen(folder/"inputs.jsonl",source.read_bytes())
    frozen(folder/"probe_manifest.jsonl",dump(plans))
    frozen(folder/"collection_plan.json",dump([{
        "questions":len(rows),"menus":len(rows)*21,"allow_truncation":False,
        "inputs_sha256":sha(source),"manifest_sha256":sha(folder/"probe_manifest.jsonl"),
        "schedule_sha256":sha(PROTOCOL),"collector_sha256":sha(Path(__file__))}]))
    print(stage,len(rows),21*len(rows),"requests planned",flush=True)


def upload(stage):
    remote_folder = f"failure-attribution-exp-20261104/results/{NAME}/{stage}/"
    files = ["inputs.jsonl","probe_manifest.jsonl","collection_plan.json"]
    subprocess.run(["scp","-o","BatchMode=yes",*[str(OUT/stage/f) for f in files],
                    f"{HOST}:{remote_folder}"],check=True)
    remote_sha = ssh(HOST,f"cd {REMOTE}/{stage} && sha256sum {' '.join(files)}").stdout.decode().splitlines()
    assert [s.split()[0] for s in remote_sha] == [sha(OUT/stage/f) for f in files]
    print(stage,"public files staged",flush=True)


def launch(stage):
    command = (f"cd {REMOTE_ROOT} && OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 "
               f".venv-kev/bin/python results/{NAME}/kev4b_invariance_launch.py start-{stage}-chain "
               f"--root . --study {NAME} --gpus {' '.join(map(str,DEVICES))}")
    reply = ssh(HOST,command)
    print(stage,reply.stdout.decode().strip(),flush=True)


def pull(stage):
    folder = OUT/stage
    plan = json.loads((folder/"collection_plan.json").read_bytes())
    assert plan["collector_sha256"] == sha(Path(__file__)) and plan["schedule_sha256"] == sha(PROTOCOL)
    fetch_files(stage,OUT,REMOTE,host=HOST)
    complete = json.loads((folder/"complete.json").read_bytes())
    identity = json.loads((folder/"identity.json").read_bytes())
    baseline = json.loads((REFERENCE/"identity.json").read_bytes())
    for field in ("model","dtype","label_mode","collector_sha256","shared_collector_sha256","adapter_sha256"):
        assert baseline[field] == identity[field]
    assert digest(identity) == complete["run_id"]
    assert complete["responses_sha256"] == sha(folder/"responses.jsonl")
    assert plan["inputs_sha256"] == sha(OUT/f"{stage}_inputs.jsonl") == identity["inputs_sha256"]
    assert plan["manifest_sha256"] == identity["manifest_sha256"]
    dispatch = [json.loads(p.read_bytes()) for p in sorted(folder.glob("dispatch_*.json"))]
    assert dispatch and all(int(gpu) in DEVICES and g["memory_used_mib"] <= 700 and g["utilization_percent"] <= 5
                            for d in dispatch for gpu,g in d["preflight"].items())
    reqs, encs = lines(folder/"responses.jsonl"), lines(folder/"expected_encodings.jsonl")
    results, workers, sizes, by_arm = [],Counter(),Counter(),Counter()
    lengths, durations, all_ids = [],[],set()
    forwards = processed = 0
    for q in lines(folder/"inputs.jsonl"):
        keys = ("dataset","qid","group","split","source_split")
        out = {k:q[k] for k in keys if k in q}
        out["pool"] = POOL
        seen = set()
        evidence_hash = hashlib.sha256(q["evidence"].encode()).hexdigest()
        for block,p in schedule(q):
            m,e = next(reqs),next(encs)
            assert rowkey(q)==rowkey(m)==rowkey(e) and p["probe_id"]==m["probe_id"]==e["probe_id"]
            assert m["order"]==m["display"]==m["returned_keys"]==p["order"]==p["display"]
            assert m["status"]=="ok" and m["run_id"]==complete["run_id"] and m["forwards"]==2
            assert m["input_ids_sha256"]==e["input_ids_sha256"] and m["tokens"]==e["tokens"]
            assert m["evidence_sha256"]==evidence_hash and len(m["logits"])==len(m["order"])
            assert all(map(math.isfinite,m["logits"]))
            view = {k:m[k] for k in ("order","display","logits","tokens","forwards",
                                     "processed_tokens","seconds","input_ids_sha256")}
            if block=="original":
                out[block]=view
            else:
                out.setdefault(block,[]).append(view)
            seen.add(m["input_ids_sha256"])
            lengths.append(m["tokens"])
            durations.append(m["seconds"])
            processed+=m["processed_tokens"]
            forwards+=m["forwards"]
            sizes[len(m["order"])]+=1
            workers[m["worker"]]+=1
            by_arm[block]+=1
        assert len(seen)==21
        all_ids.update(seen)
        results.append(out)
    assert next(reqs,None) is None and next(encs,None) is None
    n=len(results)
    assert n==complete["questions"]==complete["measured_questions"]==plan["questions"]==STAGES[stage]
    assert 21*n==complete["menus"]==plan["menus"]==len(all_ids)
    assert sizes=={5:6*n,4:5*n,3:5*n,2:5*n} and forwards==42*n
    dest=OUT/f"{stage}_bundles.jsonl"
    frozen(dest,dump(results))
    audit={"questions":n,"menus":21*n,"forwards":forwards,"physical_requests":21*n,"reused_requests":0,
           "processed_tokens":processed,"synchronized_model_seconds":sum(durations),
           "physical_seconds_min_median_max":[min(durations),statistics.median(durations),max(durations)],
           "admitted_tokens_min_median_max":[min(lengths),statistics.median(lengths),max(lengths)],
           "distinct_input_encodings":len(all_ids),"by_arm":dict(by_arm),"by_size":dict(sizes),"workers":dict(workers),
           "input_sha256":plan["inputs_sha256"],"schedule_sha256":plan["manifest_sha256"],
           "response_sha256":complete["responses_sha256"],"independent_encoding_sha256":sha(folder/"expected_encodings.jsonl"),
           "bundles_sha256":sha(dest),"dispatch":dispatch}
    frozen(folder/"bundle_audit.json",dump([audit]))
    release=ssh(HOST,f"cat {REMOTE}/{stage}_gpu_release.json").stdout
    assert json.loads(release)["all_staged_model_workers_finished"]
    frozen(OUT/f"{stage}_gpu_release.json",release)
    print(stage,audit["questions"],audit["menus"],audit["processed_tokens"],audit["synchronized_model_seconds"],flush=True)


def summary():
    audits={s:json.loads((OUT/s/"bundle_audit.json").read_bytes()) for s in STAGES}
    sets=[{v["input_ids_sha256"] for v in lines(OUT/s/"expected_encodings.jsonl")} for s in STAGES]
    assert sets[0].isdisjoint(sets[1])
    total={k:sum(v[k] for v in audits.values()) for k in ("questions","menus","forwards","physical_requests",
                    "reused_requests","processed_tokens","synchronized_model_seconds","distinct_input_encodings")}
    frozen(OUT/"collection_audit.json",(json.dumps({"host":HOST,"model":json.loads((REFERENCE/"model.json").read_bytes()),
          "stages":audits,"total":total,"train_test_encoding_overlap":0,"strict_admission":True,
          "release":{s:json.loads((OUT/f"{s}_gpu_release.json").read_bytes()) for s in STAGES}},
          indent=2,allow_nan=False)+"\n").encode())
    print(total,flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action",choices=("prepare","upload","launch","pull","summary"))
    cli.add_argument("stage",nargs="?",choices=STAGES)
    args=cli.parse_args()
    if args.action=="summary":
        summary()
    else:
        {"prepare":prepare,"upload":upload,"launch":launch,"pull":pull}[args.action](args.stage)
