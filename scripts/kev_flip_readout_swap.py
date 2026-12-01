"""Measure a candidate-removal intervention at the frozen Kev pointer head."""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys


def file_hash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run(root, case_file, destination, gpu):
    directory = root/".cache/huggingface"
    os.environ.update(CUDA_VISIBLE_DEVICES=str(gpu), HF_HOME=str(directory), HF_HUB_CACHE=str(directory/"hub"),
                      TRANSFORMERS_OFFLINE="1", HF_HUB_OFFLINE="1", OMP_NUM_THREADS="4", KEV_DTYPE="bf16",
                      KEV_BACKEND="torch", KEV_FUSED="0", KEV_MERGE="0", KEV_CUDA_GRAPHS="0",
                      KEV_TEMPERATURE="1.0", KEV_PREFIX_CACHE="0", KEV_DATE_FACTS="0", KEV_MAX_BATCH="1")
    sys.path.insert(0,str(root/"vendor/kev"))
    import torch
    from kev.api import SystemOneRequest, to_record
    from kev.checkpoint import Checkpoint, LoadOptions
    from kev.model import admit

    ckdir = directory/"hub/models--jaredpalmer--kev-4b/snapshots/6cfce5c2fa4b4bd64026336ab649c5ca78857d52"
    hashes = {"head.pt":"dd633435998ecc751ac538717a3742e32149500fabf7d7276287dbf0693f347c",
              "adapter_model.safetensors":"90e817356246e7f18bfa7ca3d31794cd4fbeb3332a66a84cb51d9ceae925f2b2"}
    assert all(file_hash(ckdir/name)==expected for name,expected in hashes.items())
    torch.manual_seed(42)
    torch.set_num_threads(4)
    tok,model = Checkpoint(str(ckdir)).load("cuda",LoadOptions.from_env())
    assert model.hybrid and model.head.temperature==1 and not model.option_isolation
    captured = {}
    def capture(name):
        def hook(module, inputs, output):
            captured[name] = output.detach().float().cpu()
        return hook
    hooks = [model.head.q.register_forward_hook(capture("q")),model.head.k.register_forward_hook(capture("k"))]
    cases = [json.loads(line) for line in case_file.read_text(encoding="utf8").splitlines()]
    rows = []
    for c in cases:
        tensors = {}
        native = {}
        keys = {}
        for pool in ("full","reduced"):
            options = c[pool+"_criteria"]
            r = SystemOneRequest(model="kev-4b", state=c["state"],questions={"decisive_step":{
                "type":"choice","instructions":c["instructions"],"criteria":options}})
            record,_ = to_record(r)
            enc = admit(model,tok,record,truncate=False)
            assert enc["state_tokens"] == enc["seg"].count(0)
            captured.clear()
            with torch.inference_mode():
                probabilities,_ = model.probs_batch([enc],[None],[False])
            p = probabilities[0][0].tolist()
            keys[pool] = list(options)
            assert len(p) == len(options)
            native[pool] = dict(zip(options,p))
            q, k = captured["q"].reshape(-1), captured["k"].reshape(len(p),-1)
            assert torch.allclose(torch.softmax((k @ q)*model.head.scale,0),torch.tensor(p),atol=2e-6,rtol=2e-5)
            tensors[pool] = (q,k)
        common = keys["reduced"]
        f,r = tensors["full"],tensors["reduced"]
        fk = f[1][[keys["full"].index(key) for key in common]]
        logits = {}
        for name,q,k in (("full_full",f[0],fk),("reduced_full",r[0],fk),
                         ("full_reduced",f[0],r[1]),("reduced_reduced",r[0],r[1])):
            logits[name] = dict(zip(common,((k @ q)*model.head.scale).tolist()))
        rows.append(dict(trace_id=c["trace_id"],native=native,common_logits=logits))
        if len(rows)%15==0:
            print("processed",len(rows),"/",len(cases),flush=True)
    for hook in hooks:
        hook.remove()
    out = {"model_revision":"6cfce5c2fa4b4bd64026336ab649c5ca78857d52","weight_sha256":hashes,
           "inputs_sha256":file_hash(case_file),"source_sha256":file_hash(Path(__file__)),
           "torch":torch.__version__, "gpu":torch.cuda.get_device_name(),"rows":rows}
    tmp = destination.with_suffix(".pending")
    tmp.write_text(json.dumps(out,ensure_ascii=False),encoding="utf8")
    tmp.replace(destination)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs",type=Path)
    parser.add_argument("output",type=Path)
    parser.add_argument("--gpu",type=int,required=True)
    args=parser.parse_args()
    proj = Path.cwd()
    with (proj/f".cache/p2_gpu{args.gpu}.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        used=int(subprocess.check_output(["nvidia-smi","-i",str(args.gpu),"--query-gpu=memory.used",
                                          "--format=csv,noheader,nounits"],text=True).strip())
        if used>700:
            raise RuntimeError(f"GPU {args.gpu} already in use")
        run(proj,args.inputs,args.output,args.gpu)
