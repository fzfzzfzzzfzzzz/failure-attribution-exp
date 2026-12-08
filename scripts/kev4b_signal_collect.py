"""Score a frozen, answer-blind menu manifest with the released native KEV-4B adapter."""
import argparse
from contextlib import contextmanager
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import socket
import subprocess
import time

from choice_response_models import INSTRUCTION, open_model, sha


def lines(path):
    with path.open(encoding="utf-8-sig") as stream:
        for line in stream:
            if line.strip():
                yield json.loads(line)


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                     separators=(",", ":")).encode()).hexdigest()


def record_bytes(obj):
    return (json.dumps(obj, ensure_ascii=False, separators=(",", ":"), allow_nan=False)+"\n").encode()


def atomic(path, data):
    partial = path.with_name(path.name+f".{os.getpid()}.tmp")
    with partial.open("wb") as stream:
        stream.write(data)
        stream.flush()
        os.fsync(stream.fileno())
    partial.replace(path)


def reject_labels(obj):
    if isinstance(obj, dict):
        for key, value in obj.items():
            if key.casefold() in {"gold","gold_ids","answerkey","correct_answer","target","targets","label","labels"}:
                raise ValueError(f"Unexpected supervision field in inference input: {key}")
            reject_labels(value)
    elif isinstance(obj, list):
        for item in obj:
            reject_labels(item)


def tasks(inputs, manifest):
    questions = {}
    for row in lines(inputs):
        reject_labels(row)
        key = (row["dataset"], row["qid"])
        if key in questions:
            raise ValueError(f"Duplicate question {key}")
        candidates = {c["id"]:c["text"] for c in row["candidates"]}
        if len(candidates) != len(row["candidates"]) or not all(isinstance(k,str) and isinstance(v,str)
                for k,v in candidates.items()):
            raise ValueError(f"Candidate IDs or texts are invalid for {key}")
        questions[key] = dict(dataset=key[0], qid=key[1], evidence=row["evidence"], candidates=candidates,
                              instruction=row.get("instruction",INSTRUCTION), question_id=row.get("question_id","answer"))
    all_tasks = []
    seen = set()
    for plan in lines(manifest):
        reject_labels(plan)
        key = (plan["dataset"],plan["qid"])
        if key in seen:
            raise ValueError(f"Duplicate question plan {key}")
        seen.add(key)
        q = questions[key]
        evidence_hash = hashlib.sha256(q["evidence"].encode()).hexdigest()
        if plan.get("evidence_sha256",evidence_hash) != evidence_hash:
            raise ValueError(f"Evidence digest mismatch for {key}")
        probes = []
        used_ids = set()
        for p in plan["probes"]:
            pid, order = p["probe_id"], p["order"]
            if not isinstance(pid,str) or pid in used_ids or not isinstance(order,list) or len(order)<2 or (
                    len(set(order)) != len(order) or not set(order)<=q["candidates"].keys()):
                raise ValueError(f"Invalid ordered probe for {key}: {pid}")
            used_ids.add(pid)
            probes.append(dict(probe_id=pid, order=order))
        all_tasks.append(dict(**q, evidence_sha256=evidence_hash, probes=probes, key=digest(key)))
    if questions.keys() != seen:
        raise ValueError("Question and manifest IDs differ")
    return all_tasks


def check_part(task, records, run_id):
    if len(records)>len(task["probes"]):
        raise ValueError("Saved more rows than planned")
    for r, p in zip(records,task["probes"]):
        if (r["run_id"]!=run_id or r["dataset"]!=task["dataset"] or r["qid"]!=task["qid"] or
                r["probe_id"]!=p["probe_id"] or r["order"]!=p["order"] or
                r["evidence_sha256"]!=task["evidence_sha256"] or r["status"]!="ok" or
                len(r["logits"])!=len(p["order"]) or not all(map(math.isfinite,r["logits"])) or
                min(r["tokens"],r["processed_tokens"],r["forwards"])<1 or r["seconds"]<0):
            raise ValueError(f"Saved measurement does not match {task['qid']}/{p['probe_id']}")


def gpu_row(gpu):
    def query(*args):
        return subprocess.check_output(["nvidia-smi",*args,"--format=csv,noheader,nounits"],text=True)
    row = next(csv.reader(query("-i",str(gpu),"--query-gpu=uuid,compute_mode,memory.used,utilization.gpu").splitlines(),
                          skipinitialspace=True))
    uuid, mode, used, utilization = row
    apps = list(csv.reader(query("--query-compute-apps=gpu_uuid,pid").splitlines(),skipinitialspace=True))
    if mode.strip().casefold()=="prohibited" or int(used)>700 or int(utilization)>5 or any(a[0]==uuid for a in apps if a):
        raise RuntimeError(f"GPU {gpu} not idle or not compute-enabled: mode={mode}, used={used}, util={utilization}")
    return dict(uuid=uuid, compute_mode=mode, memory_used_mib=int(used), utilization_percent=int(utilization))


@contextmanager
def claim(path, wait=False):
    import fcntl
    with path.open("a") as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | (0 if wait else fcntl.LOCK_NB))
        except BlockingIOError:
            yield False
        else:
            yield True


def freeze(path, obj):
    with claim(path.with_suffix(path.suffix+".lock"), wait=True):
        if path.exists():
            if json.loads(path.read_text(encoding="utf8")) != obj:
                raise ValueError(f"Run identity mismatch: {path}")
        else:
            atomic(path,record_bytes(obj))


def run(args):
    qs = tasks(args.inputs,args.manifest)
    path = args.out
    if args.action=="validate":
        print(f"{len(qs)} questions, {sum(len(t['probes']) for t in qs)} ordered menus")
        return
    identity = dict(model="native", dtype="bf16", eval=True, label_mode="stable",
                    cache="none; independent singleton-menu evaluations including repeats",
                    inputs_sha256=sha(args.inputs), manifest_sha256=sha(args.manifest),
                    collector_sha256=sha(__file__), adapter_sha256=sha(Path(__file__).with_name("choice_response_models.py")))
    run_id = digest(identity)
    planned_questions = len(qs)
    qs = [q for q in qs if q["probes"]]  # Other questions are already fully covered by the upstream cache.
    if args.action=="merge":
        if json.loads((path/"identity.json").read_text(encoding="utf8")) != identity:
            raise ValueError("Collection identity differs from merge inputs")
        total = 0
        dest = path/"responses.jsonl"
        staged = path/"responses.merge.tmp"
        with staged.open("wb") as f:
            for t in qs:
                records = json.loads((path/"parts"/(t["key"]+".json")).read_text(encoding="utf8"))
                check_part(t,records,run_id)
                if len(records)!=len(t["probes"]):
                    raise ValueError(f"Incomplete {t['qid']}")
                for r in records:
                    f.write(record_bytes(r))
                total += len(records)
        staged.replace(dest)
        atomic(path/"complete.json",record_bytes(dict(questions=planned_questions,measured_questions=len(qs),menus=total,
                                                       responses_sha256=sha(dest),run_id=run_id)))
        print(f"Verified {len(qs)} questions, {total} measured menus")
        return
    if args.action=="smoke":
        # The smoke run is separate and contains only the first question's scheduled probes.
        path = path/"smoke"
        qs = qs[:1]
    parts=path/"parts"
    parts.mkdir(parents=True,exist_ok=True)
    freeze(path/"identity.json",identity)
    if not qs:
        print("The manifest has no additional probes",flush=True)
        return
    available = gpu_row(args.gpu)
    before=time.monotonic()
    with open_model("native",gpu=args.gpu,dtype="bf16",label_mode="stable",root=args.root) as runner:
        worker = dict(runner.metadata)
        runtime = {k:v for k,v in worker.items() if k not in ("host","gpu")}
        freeze(path/"model.json",runtime)
        worker_id = f"{socket.gethostname()}_gpu{args.gpu}"
        atomic(path/f"{worker_id}.json",record_bytes(dict(model=worker,preflight=available)))
        completed=0
        for t in qs:
            dest = parts/(t["key"]+".json")
            with claim(dest.with_suffix(".lock")) as acquired:
                if not acquired:
                    continue
                saved = json.loads(dest.read_text(encoding="utf8")) if dest.exists() else []
                check_part(t,saved,run_id)
                if len(saved)==len(t["probes"]):
                    continue
                for p in t["probes"][len(saved):]:
                    menu={i:t["candidates"][i] for i in p["order"]}
                    result=runner.score(t["evidence"],menu,instruction=t["instruction"],question_id=t["question_id"])
                    logits=result.pop("logits")
                    if list(logits)!=p["order"]:
                        raise ValueError("Misaligned model scores")
                    row=dict(dataset=t["dataset"],qid=t["qid"],probe_id=p["probe_id"],order=p["order"],
                             logits=list(logits.values()),evidence_sha256=t["evidence_sha256"],status="ok",
                             run_id=run_id,worker=worker_id,**result)
                    saved.append(row)
                    # Atomic menu-level checkpoints preserve complete observations on interruption.
                    atomic(dest,record_bytes(saved))
                completed+=1
                if completed==1 or completed%10==0:
                    print(worker_id,"finished questions",completed,"elapsed s",round(time.monotonic()-before),flush=True)
        print(worker_id,"finished questions",completed,"elapsed s",round(time.monotonic()-before),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=("validate","smoke","collect","merge"))
    parser.add_argument("--inputs",type=Path,required=True)
    parser.add_argument("--manifest",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--gpu",type=int,default=0)
    parser.add_argument("--root",type=Path,default=None,help="Existing model project root (defaults to current directory)")
    run(parser.parse_args())
