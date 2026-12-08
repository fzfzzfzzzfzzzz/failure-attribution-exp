"""Dispatch answer-blind, checkpointed jobs using the prior verified native collector."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess
import sys
import time


BASE = "kev4b_invariance_20261202"
REPLICATION = "kev4b_invariance_replication_20261202"
DUEL = "kev4b_duel_replication_20261202"
CSQA = "kev4b_csqa_duels_20261202"
CROSS = "kev4b_cross_benchmark_20261202"
AQUA_DEPTH = "kev4b_aqua_depth_20261202"


def reference_dir(root, study_name):
    if study_name in (CROSS, AQUA_DEPTH):
        return root/"results"/CROSS/"canonical"
    return root/"results/kev4b_probability_20261202"


def run(root, stage, devices, study_name=BASE):
    prior = reference_dir(root, study_name)
    code = prior/"code"
    study = root/"results"/study_name
    out = study/stage
    sys.path.insert(0, str(code))
    from kev4b_signal_collect import atomic, gpu_row, record_bytes
    from importlib.metadata import version
    model = json.loads((prior/"new/model.json").read_bytes())
    assert model["torch"] == version("torch") and model["transformers"] == version("transformers")
    pre = {g:gpu_row(g) for g in devices}
    def start(name, argv):
        with (out/(name+".log")).open("ab") as stream:
            child = subprocess.Popen([sys.executable,*argv],cwd=root,stdin=subprocess.DEVNULL,
                                     stdout=stream,stderr=subprocess.STDOUT,start_new_session=True)
        return child.pid
    started = datetime.now(timezone.utc).isoformat()
    pids = {"encode": start("encoding",[code/"kev4b_probability_collection_audit.py", "encode", "--root", root,
                                             "--folder", study, "--stage", stage])} if stage in ("old","new") else {}
    if stage not in ("old","new"):
        # The historical CLI exposes old/new names, but its unmodified codec accepts any stage directory.
        target = "import sys;from pathlib import Path;sys.path.insert(0,sys.argv[1]);from kev4b_probability_collection_audit import encode_stage;encode_stage(Path(sys.argv[2]),Path(sys.argv[3]),sys.argv[4])"
        pids["encode"] = start("encoding",["-c",target,code,root,study,stage])
    for g in devices:
        pids[str(g)] = start(f"worker_gpu{g}",[code/"kev4b_three_collect.py","collect","--root",root,"--out",out,
                              "--inputs",out/"inputs.jsonl","--manifest",out/"probe_manifest.jsonl","--gpu",str(g)])
    stamp=started.replace(":","").replace(".","_")
    audit = {"stage":stage,"start_utc":started,"preflight":pre,"pids":pids}
    atomic(out/("dispatch_"+stamp+".json"),record_bytes(audit))
    print(json.dumps(audit),flush=True)


def live(pid):
    stat = Path(f"/proc/{pid}/stat")
    if not stat.exists():
        return False
    try:
        return stat.read_text().split(") ")[1][0] != "Z"
    except FileNotFoundError:
        return False


def chain(root, devices, kind, study_name=BASE):
    study = root/"results"/study_name
    archive = reference_dir(root, study_name)
    sys.path.insert(0, str(archive/"code"))
    from kev4b_signal_collect import atomic, claim, gpu_row, record_bytes
    prefix = "" if kind == "chain" else kind.removesuffix("-chain") + "_"
    phases = {"chain":("old","exact","new"), "equation-chain":("equation",), "echo-chain":("echo_old","echo_new"),
              "natural-chain":("natural",),"matched-chain":("matched",),"dev-chain":("dev",),"train-chain":("train",),
              "arc-chain":("arc",),"race-chain":("race",),"test-chain":("test",)}
    with claim(study/(prefix+"chain.lock")) as owns:
        if not owns:
            raise RuntimeError("A coordinator is already running")
        for stage in phases[kind]:
            out = study/stage
            if (out/"complete.json").exists():
                continue
            attempts = 0
            while True:
                files = list(out.glob("dispatch_*.json"))
                jobs = [json.loads(f.read_bytes()) for f in files]
                if any(live(pid) for job in jobs for pid in job["pids"].values()):
                    time.sleep(8)
                    continue
                count = sum(1 for _ in (out/"parts").glob("*.json"))
                with (out/"probe_manifest.jsonl").open("rb") as f:
                    expected = sum(1 for _ in f)
                if count == expected and (out/"expected_encodings.jsonl").is_file():
                    break
                if attempts >= 2:
                    raise RuntimeError(f"Incomplete {stage}: {count}/{expected}, check worker logs")
                idle = []
                for device in devices:
                    try:
                        gpu_row(device)
                        idle.append(device)
                    except RuntimeError:
                        pass
                if not idle:
                    time.sleep(10)
                    continue
                run(root, stage, idle, study_name)
                attempts += 1
                time.sleep(8)
            subprocess.run([sys.executable, archive/"code/kev4b_three_collect.py","merge","--root",root,"--out",out,
                            "--inputs",out/"inputs.jsonl","--manifest",out/"probe_manifest.jsonl"], check=True)
        gpus = []
        for g in devices:
            line = subprocess.check_output(["nvidia-smi","-i",str(g),
                    "--query-gpu=uuid,memory.used,utilization.gpu","--format=csv,noheader,nounits"],text=True).strip()
            uuid, used, util = [v.strip() for v in line.split(",")]
            apps = subprocess.check_output(["nvidia-smi","--query-compute-apps=gpu_uuid,pid",
                                           "--format=csv,noheader,nounits"],text=True).splitlines()
            pids = [int(row.split(",")[1]) for row in apps if row.split(",")[0].strip()==uuid]
            gpus.append(dict(index=g,uuid=uuid,memory_used_mib=int(used),utilization_percent=int(util),compute_pids=pids))
        alias = "lab151" if study_name in (CROSS, AQUA_DEPTH) else "lab158"
        atomic(study/(prefix+"gpu_release.json"), record_bytes({"alias":alias,"timestamp_utc":datetime.now(timezone.utc).isoformat(),
                                                         "all_staged_model_workers_finished":True,"gpus":gpus}))


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("old","new","exact","equation","echo_old","echo_new","chain","start-chain",
                                     "equation-chain","start-equation-chain","echo-chain","start-echo-chain",
                                     "natural-chain","start-natural-chain","matched-chain","start-matched-chain",
                                     "dev-chain","start-dev-chain","train-chain","start-train-chain",
                                     "arc-chain","start-arc-chain","race-chain","start-race-chain",
                                     "test-chain","start-test-chain"))
    p.add_argument("--root",type=Path,required=True)
    p.add_argument("--study",choices=(BASE,REPLICATION,DUEL,CSQA,CROSS,AQUA_DEPTH),default=BASE)
    p.add_argument("--gpus",nargs="+",type=int,required=True)
    args=p.parse_args()
    root=args.root.resolve()
    if args.stage == "chain" or args.stage.endswith("-chain") and not args.stage.startswith("start-"):
        chain(root,args.gpus,args.stage,args.study)
    elif args.stage.startswith("start-"):
        study = root/"results"/args.study
        command = args.stage.removeprefix("start-")
        with (study/(command+".log")).open("ab") as log:
            job=subprocess.Popen([sys.executable,Path(__file__).resolve(),command,"--root",root,"--study",args.study,
                                  "--gpus",*map(str,args.gpus)],
                                 cwd=root,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        print("Coordinator PID",job.pid,flush=True)
    else:
        run(root,args.stage,args.gpus,args.study)
