"""Save machine information and dependency versions, excluding credentials."""
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[1]
records=dict(platform=platform.platform(),python=sys.version,executable=sys.executable,packages={},commands={})
for name in ["torch","transformers","peft","accelerate","tokenizers","huggingface-hub","numpy","fastapi","uvicorn","pydantic","pytest","pyyaml"]:
    try:records["packages"][name]=importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:records["packages"][name]=None
for name,args in {"gpu":["nvidia-smi","--query-gpu=name,driver_version,memory.total,memory.free","--format=csv"],
                  "git":["git","rev-parse","HEAD"],"git_status":["git","status","--short"]}.items():
    try:
        r=subprocess.run(args,capture_output=True,text=True,timeout=20,cwd=ROOT)
        records["commands"][name]=dict(returncode=r.returncode,stdout=r.stdout,stderr=r.stderr)
    except Exception as e:records["commands"][name]=dict(error=str(e))
if records["packages"]["torch"]:
    try:
        import torch
        records["torch"]=dict(cuda_available=torch.cuda.is_available(),cuda_version=torch.version.cuda,
            bf16_supported=torch.cuda.is_bf16_supported() if torch.cuda.is_available() else None)
        if torch.cuda.is_available():
            free,total=torch.cuda.mem_get_info()
            records["torch"].update(free_bytes=free,total_bytes=total,name=torch.cuda.get_device_name(),
                compute_capability=torch.cuda.get_device_capability())
            torch.ones(16,device="cuda").sum().item()
            records["torch"]["cuda_kernel_smoke"]=True
    except Exception as e:records["torch"]=dict(error=repr(e))
out=ROOT/"results/environment"/f"machine_{sys.platform}.json"
out.write_text(json.dumps(records,ensure_ascii=False,indent=2),encoding="utf-8")
print(json.dumps(records,ensure_ascii=False,indent=2))
