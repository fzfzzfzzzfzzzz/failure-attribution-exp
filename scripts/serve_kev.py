"""Native Kev server with per-request instrumentation and label read isolation.

Model loading, pointer scoring, native /v1/systemone and option probabilities
are upstream. No model, weight, question or answer logic is replaced here.
"""
import os
from pathlib import Path
import sys
import time
import hashlib
import importlib.metadata
import inspect

ROOT=Path(__file__).resolve().parents[1]
WRAPPER_SHA256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
sys.path.insert(0,str(ROOT/"src"))
os.environ["HF_HOME"]=str(ROOT/".cache/huggingface")
os.environ["HF_HUB_CACHE"]=str(ROOT/".cache/huggingface/hub")
os.environ["HF_HUB_OFFLINE"]="1"
os.environ["TRANSFORMERS_OFFLINE"]="1"
os.environ.pop("TRANSFORMERS_CACHE",None)
for key,value in {"KEV_DTYPE":"bf16","KEV_CUDA_GRAPHS":"0","KEV_FUSED":"0","KEV_PREFIX_CACHE":"0",
                  "KEV_DATE_FACTS":"0","KEV_TRUNCATE_STATES":"0","KEV_BACKEND":"torch","KEV_MERGE":"1"}.items():
    os.environ[key]=value
for key in ["KEV_TEMPERATURE","KEV_LORA_SCALE","KEV_API_KEY"]:
    os.environ.pop(key,None)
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
isolation=landlock_read_allowlist(system_read_paths()+[ROOT/"src",ROOT/"vendor/kev",ROOT/".cache",ROOT/"models"],required=False)
if not sys.platform.startswith("linux"):
    print("Windows service: Python audit guard; Linux kernel read isolation is unavailable",flush=True)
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
        "kev_commit":"2074cc44256200bb37540103fa4572901faa10f3","wrapper_sha256":WRAPPER_SHA256}
    if not hasattr(self,"fa_kernel_environment"):
        def version(name):
            try:return importlib.metadata.version(name)
            except importlib.metadata.PackageNotFoundError:return None
        env={"packages":{name:version(name) for name in ["torch","transformers","peft","triton","flash-linear-attention","causal-conv1d"]},
             "torch_build":torch.__version__,"cuda":torch.version.cuda,"dtype":self.model.dtype,
             "attention":getattr(self.model.lm.config,"_attn_implementation",None),
             "tf32_matmul":torch.backends.cuda.matmul.allow_tf32,"tf32_cudnn":torch.backends.cudnn.allow_tf32,
             "gpu":torch.cuda.get_device_name() if self.device.startswith("cuda") else None,"isolation":isolation,
             "backbone_parameters":sum(p.numel() for p in self.model.lm.parameters())}
        layer=next((m for m in self.model.lm.modules() if type(m).__name__.endswith("GatedDeltaNet")),None)
        if layer is not None:
            module=sys.modules[type(layer).__module__]
            def bound(fn):
                impl=inspect.getclosurevars(fn).nonlocals.get("implementation",fn) if inspect.isfunction(fn) else fn
                return f"{getattr(impl,'__module__',None)}.{getattr(impl,'__qualname__',type(impl).__name__)}"
            env["deltanet"]={"forward":bound(getattr(layer.forward,"__func__",layer.forward)),
                             **{name:bound(getattr(module,name)) for name in ["causal_conv1d_fn","torch_chunk_gated_delta_rule"] if hasattr(module,name)}}
        self.fa_kernel_environment=env
        from fa_exp.io import write_json
        write_json(ROOT/"results/environment/kernel_environment.json",env)
    body["provenance"]["kernel_environment"]=self.fa_kernel_environment
    return body


native.Server._run=measured_run
native.Server._body=measured_body
print("inference read isolation:",isolation,flush=True)
try:
    native.main()
except Exception as error:
    failure={"status":"startup_failed","platform":sys.platform,"error_type":type(error).__name__,"error":str(error),
             "model_revision":"6cfce5c2fa4b4bd64026336ab649c5ca78857d52","read_isolation":isolation,
             "peak_vram_mb":None,"cuda_free_bytes":None}
    try:
        if torch.cuda.is_initialized():
            failure["peak_vram_mb"]=torch.cuda.max_memory_allocated()/2**20
            failure["cuda_free_bytes"]=torch.cuda.mem_get_info()[0]
    except Exception:pass
    from fa_exp.io import write_json
    write_json(ROOT/"results/environment/native_startup_failure.json",failure)
    raise
