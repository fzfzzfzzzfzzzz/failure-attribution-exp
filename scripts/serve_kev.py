"""Native Kev server with per-request instrumentation and label read isolation.

Model loading, pointer scoring, native /v1/systemone and option probabilities
are upstream. No model, weight, question or answer logic is replaced here.
"""
import os
from pathlib import Path
import sys
import time
import hashlib

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"src"))
os.environ.setdefault("HF_HOME",str(ROOT/".cache/huggingface"))
os.environ.setdefault("HF_HUB_OFFLINE","1")
os.environ.setdefault("TRANSFORMERS_OFFLINE","1")
os.environ.setdefault("KEV_CUDA_GRAPHS","0")
os.environ.setdefault("KEV_FUSED","0")
os.environ.setdefault("KEV_PREFIX_CACHE","0")
os.environ.setdefault("KEV_MAX_BATCH","1")
os.environ.setdefault("KEV_DTYPE","bf16")
os.environ.setdefault("OMP_NUM_THREADS","8")
os.environ.setdefault("TMPDIR",str(ROOT/".cache/tmp"))
(ROOT/".cache/tmp").mkdir(parents=True,exist_ok=True)
expected_run="jaredpalmer/kev-4b@6cfce5c2fa4b4bd64026336ab649c5ca78857d52"
if "--run" not in sys.argv:
    sys.argv.extend(["--run",expected_run])
elif sys.argv[sys.argv.index("--run")+1]!=expected_run:
    raise ValueError("P1 server accepts only its pinned Kev-4B revision")
adapter=ROOT/".cache/huggingface/hub/models--jaredpalmer--kev-4b/snapshots/6cfce5c2fa4b4bd64026336ab649c5ca78857d52/adapter_model.safetensors"
if not adapter.is_file():raise FileNotFoundError(adapter)
# Hash is checked against the downloaded manifest before serving any response.
import json
model_manifest=json.loads((ROOT/"models/manifest.json").read_text(encoding="utf-8"))
expected_adapter=next(f["sha256"] for m in model_manifest if m["repo"]=="jaredpalmer/kev-4b" for f in m["files"] if f["file"]==adapter.name)
if expected_adapter!="90e817356246e7f18bfa7ca3d31794cd4fbeb3332a66a84cb51d9ceae925f2b2" or hashlib.sha256(adapter.read_bytes()).hexdigest()!=expected_adapter:
    raise ValueError("Kev adapter checksum mismatch")
for m in model_manifest:
    if m["repo"]=="Qwen/Qwen3.5-4B-Base":
        assert m["revision"]=="1001bb4d826a52d1f399e183466143f4da7b741b"
        for f in m["files"]:
            if f["file"].endswith(".safetensors"):
                p=ROOT/Path(m["path"].replace("\\","/"))/f["file"]
                h=hashlib.sha256()
                with p.open("rb") as stream:
                    for block in iter(lambda:stream.read(8*1024*1024),b""):h.update(block)
                if h.hexdigest()!=f["sha256"]:raise ValueError("base weight checksum mismatch")
from fa_exp.security import install_audit_guard, landlock_read_allowlist, system_read_paths
# Kev's explicit GPU device probe starts a child. Landlock is inherited across
# exec, so that child has the same kernel-enforced label read restrictions.
install_audit_guard(ROOT,allow_subprocess=True)
isolation=landlock_read_allowlist(system_read_paths()+[ROOT/"src",ROOT/"vendor/kev",ROOT/".cache",ROOT/"models"],required=True)
import torch
import kev.serve as native
native.MAX_BATCH=1

torch.manual_seed(42)
torch.set_num_threads(8)
original_run=native.Server._run
original_body=native.Server._body


def measured_run(self,encs):
    cuda=self.device.startswith("cuda")
    if cuda:
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    started=time.perf_counter()
    result=original_run(self,encs)
    if cuda: torch.cuda.synchronize()
    for _,stats in result:
        stats["measurement"]={"model_wall_ms":(time.perf_counter()-started)*1000,
            "peak_vram_mb":torch.cuda.max_memory_allocated()/2**20 if cuda else None,
            "peak_reserved_mb":torch.cuda.max_memory_reserved()/2**20 if cuda else None,
            "device":self.device,"isolation":isolation,"cuda_graphs":False,"fused":False}
    return result


def measured_body(self,req,meta,ps,stats):
    body=original_body(self,req,meta,ps,stats)
    body["measurement"]=stats["measurement"]
    body["provenance"]={"model_revision":"6cfce5c2fa4b4bd64026336ab649c5ca78857d52",
        "base_revision":"1001bb4d826a52d1f399e183466143f4da7b741b",
        "kev_commit":"2074cc44256200bb37540103fa4572901faa10f3"}
    return body


native.Server._run=measured_run
native.Server._body=measured_body
print("inference read isolation:",isolation,flush=True)
native.main()
