"""Resumeable remote preparation and the authorized P0/P1 actual run."""
import json
import os
from pathlib import Path
import subprocess
import sys
import time
ROOT=Path(__file__).resolve().parents[1]
statefile=ROOT/"results/remote_execution_status.json"


def state(stage,**details):
    record=dict(stage=stage,updated_unix=time.time(),fine_tuning_executed=False,**details)
    statefile.write_text(json.dumps(record,indent=2),encoding="utf-8")
    print(json.dumps(record),flush=True)


def call(args):
    subprocess.run(args,cwd=ROOT,check=True,env={**os.environ,"CUDA_VISIBLE_DEVICES":"0"})


def main():
    deadline=time.monotonic()+7200
    state("waiting_verified_runtime_wheels")
    while len(list((ROOT/".cache/cuda-wheels").glob("*.whl")))<15:
        if time.monotonic()>deadline:raise TimeoutError("verified wheel transfer exceeded two hours")
        time.sleep(2)
    state("installing_isolated_runtime")
    call(["bash","scripts/finish_remote.sh"])
    if not (ROOT/".git").exists():call(["git","init","-q"])
    call(["git","add",".gitignore",".gitattributes","README.md","pyproject.toml","src","scripts","configs","tests","data/splits","reports"])
    changed=subprocess.run(["git","diff","--cached","--quiet"],cwd=ROOT).returncode
    if changed:
        call(["git","-c","user.name=Codex Experiment","-c","user.email=codex@local.invalid","commit","-qm","Implement isolated P0 and native Kev P1 experiment"])
    state("waiting_verified_model_weights")
    base=ROOT/".cache/huggingface/hub/models--Qwen--Qwen3.5-4B-Base/snapshots/1001bb4d826a52d1f399e183466143f4da7b741b"
    files=[(base/"model.safetensors-00001-of-00002.safetensors",5329398712),(base/"model.safetensors-00002-of-00002.safetensors",3990429344)]
    while not all(p.exists() and p.stat().st_size==size for p,size in files):
        if time.monotonic()>deadline:raise TimeoutError("verified model transfer exceeded two hours")
        time.sleep(2)
    python=str(ROOT/".venv-kev/bin/python")
    state("native_cuda_load_and_synthetic_probe",physical_gpu=0)
    call([python,"scripts/probe_native.py","--device","cuda","--timeout","300","--keep"])
    state("p1_non_test_then_locked_evaluation",physical_gpu=0)
    call([python,"scripts/run_p1.py"])
    state("completed",pipeline=json.loads((ROOT/"results/p1_pipeline_status.json").read_text()))


if __name__=="__main__":
    try:main()
    except Exception as e:
        state("stopped_with_error",error=type(e).__name__+": "+str(e))
        raise
