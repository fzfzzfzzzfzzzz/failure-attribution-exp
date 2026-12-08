"""Stage, launch and collect the two single-GPU native-math confirmation arms on lab158."""
import argparse
import hashlib
import io
import json
import shlex
import tarfile
from pathlib import Path

from system_one_followup_common import DATA, PREVIOUS, RESULT, ROOT, sha
from system_one_math_remote import ssh

HOST="lab158"
BASE="/data/fangc/system_one_math_20261203"
REMOTE=BASE+"/jobs/followup_20261204/e3_small"
RUNTIME="/home/fangc/failure-attribution-p2-20261104"
PYTHON=RUNTIME+"/.venv-p2/bin/python"
KEV_CACHE="/data/fangc/kev-scale-stability-20261203/hf9/hub"
COMMON_CACHE=RUNTIME+"/.cache/huggingface/hub"
SPECS={"clef_flash":("clef-flash","22b75507981345858dd152fbd9a6f8c0c4068b0a",BASE+"/weights/clef-flash",COMMON_CACHE),
       "kev9":("kev-9b","b5d8c18e44c60888d138b65cb6507ff0a5a448a0",KEV_CACHE+"/models--jaredpalmer--kev-9b/snapshots/b5d8c18e44c60888d138b65cb6507ff0a5a448a0",KEV_CACHE)}
PANEL=DATA/"native_holdout.jsonl"


def stage():
    items={PANEL:"input.jsonl",PREVIOUS/"smoke.jsonl":"smoke_input.jsonl"}
    hashes={name:sha(file) for file,name in items.items()}
    buffer=io.BytesIO()
    with tarfile.open(fileobj=buffer,mode="w:gz") as archive:
        for file,name in items.items():
            archive.add(file,arcname=name)
    ssh(HOST,f"mkdir -p {REMOTE} && cd {REMOTE} && tar xzf -",buffer.getvalue())
    report=ssh(HOST,f"cd {REMOTE} && sha256sum input.jsonl smoke_input.jsonl").decode().splitlines()
    if {x.split()[1]:x.split()[0] for x in report}!=hashes:
        raise ValueError("Server panel hash mismatch")
    path=RUNTIME+"/vendor/kev:/data/fangc/jev_family_20261203/clef/optional"
    shell=["set -eu",f"cd {REMOTE}","export TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 HF_HUB_OFFLINE=1",
           "export PYTHONPATH="+shlex.quote(path),"gpu=$1","export CUDA_VISIBLE_DEVICES=$gpu",
           "nvidia-smi -i \"$gpu\" --query-gpu=index,uuid,name,memory.free --format=csv > device.csv",
           f"sha256sum {BASE}/scripts/system_one_math_run.py {BASE}/scripts/system_one_math_models.py > code.sha256"]
    for folder,(model,revision,weights,cache) in SPECS.items():
        shell.extend([f"export HF_HUB_CACHE={cache}",
             f"test -d {weights}",
             f"{PYTHON} {BASE}/scripts/system_one_math_run.py --model {model} --revision {revision} --device cuda:0"
             f" --model-dir {weights} --input input.jsonl --smoke smoke_input.jsonl --out {folder}"
             f" --protocol lab158-3090gpu${{gpu}}-bf16-b1-warm-e2e > {folder}.log 2>&1"])
    ssh(HOST,f"cat > {REMOTE}/small_lane.sh",("\n".join(shell)+"\n").encode())
    print("Verified staged files",hashes,flush=True)


def start(gpu):
    if not (RESULT/"e1/analysis_complete.json").is_file() or not (RESULT/"stage2_complete.json").is_file():
        raise ValueError("Stage 1 and 2 must have finished before native confirmations")
    cmd=(f"cd {REMOTE} && test -s small_lane.sh && "
         f"test $(nvidia-smi -i {gpu} --query-gpu=memory.free --format=csv,noheader,nounits | tr -d ' ') -ge 21300 && "
         f"(nohup flock -n lane.lock bash small_lane.sh {gpu} > lane.log 2>&1 </dev/null &)")
    ssh(HOST,cmd)
    print("Launched the two official singleton arms sequentially on",HOST,gpu,flush=True)


def collect():
    for name in SPECS:
        directory=RESULT/"e3"/name
        file=directory/"predictions.jsonl"
        if (directory/"complete.json").exists():
            if sha(file)!=json.loads((directory/"complete.json").read_bytes())["sha256"]:
                raise ValueError("Local result changed")
            continue
        remote_dir=f"{REMOTE}/{name}"
        ready=ssh(HOST,f"test -s {remote_dir}/complete.json && echo complete || echo pending").decode().strip()
        if ready!="complete":
            print(name,ready,flush=True)
            continue
        buf=ssh(HOST,f"cd {remote_dir} && tar czf - config.json smoke.json predictions.jsonl complete.json")
        with tarfile.open(fileobj=io.BytesIO(buf),mode="r:gz") as archive:
            data={n:archive.extractfile(n).read() for n in ["config.json","smoke.json","predictions.jsonl","complete.json"]}
        done=json.loads(data["complete.json"])
        if (hashlib.sha256(data["predictions.jsonl"]).hexdigest()!=done["sha256"] or done["rows"]!=1815 or
                len(data["predictions.jsonl"].splitlines())!=1815 or json.loads(data["config.json"])["input_sha256"]!=sha(PANEL)):
            raise ValueError("Incomplete remote run")
        directory.mkdir(parents=True,exist_ok=True)
        for key in ("code.sha256","device.csv"):
            (directory/key).write_bytes(ssh(HOST,f"cat {REMOTE}/{key}"))
        for key,raw in data.items():
            (directory/key).write_bytes(raw)
        print("Verified",name,done["rows"],flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=["stage","start","collect"])
    parser.add_argument("--gpu",type=int,default=1)
    args=parser.parse_args()
    if args.action=="stage":
        stage()
    elif args.action=="start":
        start(args.gpu)
    else:
        collect()
