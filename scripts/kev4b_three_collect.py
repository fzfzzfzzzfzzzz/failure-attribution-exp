"""Collect native KEV scores for content orders and independently assigned display keys."""
import argparse
import json
from pathlib import Path
import socket
import time

from choice_response_models import open_model, sha
import kev4b_signal_collect as shared


def tasks(inputs, manifest):
    result = shared.tasks(inputs, manifest)
    for task, plan in zip(result, shared.lines(manifest), strict=True):
        for probe, original in zip(task["probes"], plan["probes"], strict=True):
            display = original["display"]
            if (not isinstance(display, list) or len(display) != len(probe["order"])
                    or not all(isinstance(k,str) and k for k in display)
                    or len(set(display)) != len(display)
                    or not set(display) <= task["candidates"].keys()):
                raise ValueError(f"Invalid display keys for {task['qid']}/{probe['probe_id']}")
            probe["display"] = display
    return result


def check(task, saved, run_id):
    shared.check_part(task, saved, run_id)
    for row, probe in zip(saved, task["probes"]):
        if (row["display"] != probe["display"] or row["returned_keys"] != probe["display"]
                or len(row["input_ids_sha256"]) != 64):
            raise ValueError(f"Broken semantic/display alignment for {task['qid']}/{probe['probe_id']}")


def merge(folder, qs, run_id):
    measured = [q for q in qs if q["probes"]]
    count = 0
    tmp = folder/"responses.merge.tmp"
    with tmp.open("wb") as stream:
        for q in measured:
            data = json.loads((folder/"parts"/(q["key"]+".json")).read_bytes())
            check(q,data,run_id)
            if len(data) != len(q["probes"]):
                raise ValueError(f"Incomplete question {q['qid']}")
            for row in data:
                stream.write(shared.record_bytes(row))
            count += len(data)
    dest = folder/"responses.jsonl"
    tmp.replace(dest)
    shared.atomic(folder/"complete.json",shared.record_bytes(dict(questions=len(qs),measured_questions=len(measured),
                  menus=count,responses_sha256=sha(dest),run_id=run_id)))
    print("Verified",count,"menus",flush=True)


def collect(folder, qs, runner, gpu, preflight, run_id):
    worker = dict(runner.metadata)
    shared.freeze(folder/"model.json",{k:v for k,v in worker.items() if k not in ("host","gpu")})
    worker_id = f"{socket.gethostname()}_gpu{gpu}"
    shared.atomic(folder/(worker_id+".json"),shared.record_bytes(dict(model=worker,preflight=preflight)))
    # Capture exactly the admitted token sequence produced by the usual scoring path.
    evaluate_native = runner.native
    admitted = []
    def observe(item, menu):
        scores, enc = evaluate_native(item, menu)
        admitted.append(shared.digest(enc["ids"]))
        return scores,enc
    runner.native = observe
    started = time.monotonic()
    finished, menus = 0, 0
    for q in qs:
        if not q["probes"]:
            continue
        dst = folder/"parts"/(q["key"]+".json")
        with shared.claim(dst.with_suffix(".lock")) as owned:
            if not owned:
                continue
            saved = json.loads(dst.read_bytes()) if dst.is_file() else []
            check(q,saved,run_id)
            if len(saved) == len(q["probes"]):
                continue
            for p in q["probes"][len(saved):]:
                menu = {k:q["candidates"][sid] for k,sid in zip(p["display"],p["order"],strict=True)}
                result = runner.score(q["evidence"],menu,instruction=q["instruction"],question_id=q["question_id"])
                scores = result.pop("logits")
                if list(scores)!=p["display"] or len(admitted)!=1:
                    raise ValueError("Native readout or admitted input did not preserve this request")
                saved.append(dict(dataset=q["dataset"],qid=q["qid"],**p,returned_keys=list(scores),
                                  logits=list(scores.values()),input_ids_sha256=admitted.pop(),
                                  evidence_sha256=q["evidence_sha256"],run_id=run_id,worker=worker_id,status="ok",**result))
                shared.atomic(dst,shared.record_bytes(saved))
                menus += 1
            finished += 1
            if finished == 1 or finished % 10 == 0:
                print(worker_id,finished,"questions",menus,"menus",round(time.monotonic()-started),"s",flush=True)
    print(worker_id,finished,"questions",menus,"menus finished",flush=True)


def run(args):
    qs = tasks(args.inputs,args.manifest)
    n = sum(len(q["probes"]) for q in qs)
    print(len(qs),"questions",n,"menus",flush=True)
    if args.action == "validate":
        return
    folder = args.out
    (folder/"parts").mkdir(parents=True,exist_ok=True)
    identity = dict(model="native",dtype="bf16",label_mode="per-menu display keys mapped to fixed content IDs",
                    inputs_sha256=sha(args.inputs),manifest_sha256=sha(args.manifest),collector_sha256=sha(__file__),
                    shared_collector_sha256=sha(shared.__file__),adapter_sha256=sha(Path(__file__).with_name("choice_response_models.py")))
    run_id = shared.digest(identity)
    shared.freeze(folder/"identity.json",identity)
    if args.action=="merge":
        merge(folder,qs,run_id)
        return
    if not n:
        return
    available = shared.gpu_row(args.gpu)
    with open_model("native",gpu=args.gpu,dtype="bf16",label_mode="stable",root=args.root) as runner:
        collect(folder,qs,runner,args.gpu,available,run_id)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=("validate","collect","merge"))
    parser.add_argument("--inputs",type=Path,required=True)
    parser.add_argument("--manifest",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--root",type=Path,default=None)
    parser.add_argument("--gpu",type=int,default=0)
    run(parser.parse_args())
