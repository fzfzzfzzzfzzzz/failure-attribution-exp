"""Resident, synchronized singleton routing and shadow full-generation control. No labels."""
import argparse
from contextlib import ExitStack
import fcntl
import json
import os
from pathlib import Path
import socket
import sys
import time

from system_one_lm_baselines import BASE, KEV, lines, parse_answer, render, sha
from system_one_recovery_native import Reader, gpu_free


def run(gpu, out, limit):
    root = Path.cwd()
    run_dir = root/"results/system_one_recovery_20261202"
    cache = root/".cache/huggingface"
    os.environ.update(CUDA_VISIBLE_DEVICES=str(gpu), HF_HOME=str(cache), HF_HUB_CACHE=str(cache/"hub"),
                      HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", TOKENIZERS_PARALLELISM="false",
                      OMP_NUM_THREADS="2")
    sys.path[:0] = [str(root/"vendor/kev"),str(root/"scripts")]
    import numpy as np
    import torch
    from kev.checkpoint import Checkpoint, LoadOptions
    from transformers import AutoModelForCausalLM, AutoTokenizer
    panel = lines(run_dir/"panel.jsonl")
    assert all(not (set(q) & {"gold","gold_id","answerKey","rationale"}) for q in panel)
    dev = [r for r in panel if r["split"]=="dev"]
    held = [r for r in panel if r["split"]=="evaluation"]
    assert len(dev)==len(held)==28
    base = cache/"hub/models--Qwen--Qwen3.5-4B-Base/snapshots"/BASE
    ckpt = cache/"hub/models--jaredpalmer--kev-4b/snapshots"/KEV
    out.mkdir(parents=True, exist_ok=True)
    with ExitStack() as stack:
        lock=stack.enter_context((root/f".cache/p2_gpu{gpu}.lock").open("a"))
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        device=gpu_free(gpu)
        torch.set_num_threads(2)
        torch.manual_seed(42)
        torch.backends.cuda.matmul.allow_tf32=False
        torch.backends.cudnn.allow_tf32=False
        ck=Checkpoint(str(ckpt))
        tk, model=ck.load("cuda", LoadOptions(dtype=torch.bfloat16,merge=False,attn="sdpa",
                          temperature=1.,backend="torch",cuda_graphs=False,fused=False))
        native=Reader(tk,model,stack)
        tok=AutoTokenizer.from_pretrained(base, local_files_only=True, padding_side="left")
        if tok.pad_token is None:
            tok.pad_token=tok.eos_token
        lm=AutoModelForCausalLM.from_pretrained(base,local_files_only=True,dtype=torch.bfloat16,
                        attn_implementation="sdpa").to("cuda").eval()
        stack.enter_context(torch.inference_mode())
        def direct(q):
            return native.measured(q,{o["id"]:o["text"] for o in q["candidates"]},"E0")
        def generation(q,n):
            torch.cuda.synchronize()
            begin=time.perf_counter()
            prompt=render(q)
            enc=tok(prompt,return_tensors="pt",add_special_tokens=False).to("cuda")
            ids=lm.generate(**enc,do_sample=False,num_beams=1,use_cache=True,pad_token_id=tok.pad_token_id,
                            max_new_tokens=n)[0,enc.input_ids.shape[1]:].tolist()
            raw=tok.decode(ids,skip_special_tokens=True)
            prediction,rule=parse_answer(raw,q)
            torch.cuda.synchronize()
            return dict(prediction=prediction,extraction=rule,completion=raw,completion_ids=ids,
                        input_tokens=int(enc.input_ids.shape[1]),output_tokens=len(ids),seconds=time.perf_counter()-begin)
        def margin(scores):
            p=sorted(scores["probabilities"].values(),reverse=True)
            return p[0]-p[1]
        def emit(stream,data):
            print(json.dumps(data,ensure_ascii=False,allow_nan=False),file=stream,flush=True)
        for _ in range(2):
            direct(dev[0])
            generation(dev[0],3)
        margins={}
        for q in dev:
            margins.setdefault(q["dataset"],[]).append(margin(direct(q)))
        thresholds={d:float(np.quantile(m,.5)) for d,m in margins.items()}
        with (out/"config.json").open("x") as f:
            emit(f,dict(thresholds=thresholds,training_split="dev public margins",policy="<= median; invalid keeps E0",
                panel_sha256=sha(run_dir/"panel.jsonl"),base=BASE,adapter=KEV,batch=1,limit=limit,
                gpu=gpu,uuid=device,hostname=socket.gethostname(),cuda=torch.version.cuda,
                torch=torch.__version__,dtype="bfloat16",execution="two resident models, two warmups, CUDA synchronized",
                code={p.name:sha(p) for p in (Path(__file__),Path(sys.modules[Reader.__module__].__file__),
                          Path(sys.modules[render.__module__].__file__))}))
        shadow=[]
        with (out/"online.jsonl").open("x",encoding="utf8") as f:
            for q in held:
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
                begin=time.perf_counter()
                e0=direct(q)
                m=margin(e0)
                route=m<=thresholds[q["dataset"]]
                extra=generation(q,limit) if route else None
                prediction=(extra["prediction"] if extra else None) or e0["prediction"]
                torch.cuda.synchronize()
                elapsed=time.perf_counter()-begin
                if not route:
                    shadow.append(q)
                emit(f,dict(dataset=q["dataset"],qid=q["qid"],split=q["split"],method="C_live50",
                    margin=m,routed=route,prediction=prediction,seconds=elapsed,e0=e0,e2=extra,
                    forwards=e0["forwards"]+(extra["output_tokens"] if extra else 0),
                    output_tokens=extra["output_tokens"] if extra else 0,
                    peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20))
                print("online",q["qid"],route,round(elapsed,3),flush=True)
        # Complete the singleton all-E2 comparator on untriggered items outside the online timer.
        with (out/"shadow.jsonl").open("x",encoding="utf8") as f:
            for q in shadow:
                extra=generation(q,limit)
                emit(f,dict(dataset=q["dataset"],qid=q["qid"],e2=extra))
                print("shadow",q["qid"],round(extra["seconds"],3),flush=True)
        with (out/"complete.json").open("x") as f:
            emit(f,dict(n=len(held),shadow=len(shadow),hashes={n:sha(out/n) for n in ("online.jsonl","shadow.jsonl","config.json")}))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--gpu",type=int,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--limit",type=int,default=640)
    args=p.parse_args()
    run(args.gpu,args.out,args.limit)
