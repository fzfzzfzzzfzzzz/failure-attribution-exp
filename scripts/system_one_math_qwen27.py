"""Qwen3.8-27B released chat checkpoint, batched single-forward option logits."""
import argparse
import hashlib
import json
import os
import socket
import string
import time
from pathlib import Path

import torch
from filelock import FileLock
from transformers import AutoModelForCausalLM,AutoTokenizer

from system_one_lm_baselines import render
from system_one_math_27b import place
from system_one_math_run import INSTRUCTION, dump, rows, sha


REV="1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0"
MODEL="Qwen3.8-27B"


def run(a):
    m=json.loads(a.manifest.read_bytes())
    if (m["id"],m["sha"])!=("Qwen/Qwen3.8-27B",REV):
        raise ValueError("Wrong source checkpoint")
    if torch.cuda.device_count()!=1:
        raise ValueError("Expose only one GPU")
    torch.manual_seed(20261203)
    torch.set_num_threads(4)
    device="cuda:0"
    proto=f"{socket.gethostname()}-GPU{os.environ['CUDA_VISIBLE_DEVICES']}-BF16-batch{a.batch_size}-CPU-offload-{a.resident}-resident"
    cfg=dict(model=MODEL,revision=REV,mode="option_logits",protocol=proto,input_sha256=sha(a.input),
             smoke_sha256=sha(a.smoke),runner_sha256=sha(__file__),placement_sha256=sha(Path(__file__).with_name("system_one_math_27b.py")),
             batch_size=a.batch_size,chat=True,enable_thinking=False,prompt=INSTRUCTION,torch=str(torch.__version__),
             release_manifest_sha256=sha(a.manifest),resident_layers=a.resident)
    cf=a.out/"config.json"
    if cf.exists() and json.loads(cf.read_bytes())!=cfg:
        raise ValueError("Resume config mismatch")
    cf.write_text(dump(cfg))
    path=a.out/"predictions.jsonl"
    panel=rows(a.input)
    if path.exists():
        with path.open("rb+") as f:
            content=f.read()
            if not content.endswith(b"\n"):
                f.truncate(content.rfind(b"\n")+1)
    prior=rows(path) if path.exists() else []
    if [r["item_id"] for r in prior]!=[r["item_id"] for r in panel[:len(prior)]]:
        raise ValueError("Unexpected prior observations")
    start=time.perf_counter()
    tok=AutoTokenizer.from_pretrained(a.weights,local_files_only=True)
    lm=AutoModelForCausalLM.from_pretrained(a.weights,dtype=torch.bfloat16,attn_implementation="sdpa",local_files_only=True).eval()
    lm.requires_grad_(False)
    lm.get_output_embeddings().to(device)
    body=lm.model
    if hasattr(body,"language_model"):
        body=body.language_model
    place(body,a.resident)
    elapsed=time.perf_counter()-start

    def measure(group):
        torch.cuda.synchronize()
        start=time.perf_counter()
        encoded=[]
        targets=[]
        hashes=[]
        for r in group:
            letters=string.ascii_uppercase[:len(r["choices"])]
            inp=dict(qid="answer",evidence=r["question"],instruction=INSTRUCTION,
                     candidates=[dict(id=k,text=v) for k,v in zip(letters,r["choices"],strict=True)])
            prompt=tok.apply_chat_template([dict(role="user",content=render(inp,cot=False))],
                        tokenize=False,add_generation_prompt=True,enable_thinking=False)
            ids=tok.encode(prompt,add_special_tokens=False)
            continuations=[tok.encode(prompt+" "+k,add_special_tokens=False) for k in letters]
            if not all(c[:-1]==ids for c in continuations) or len({c[-1] for c in continuations})!=len(letters):
                raise ValueError("Menu labels do not map to distinct single next tokens")
            encoded.append(ids)
            targets.append([c[-1] for c in continuations])
            hashes.append(hashlib.sha256(prompt.encode()).hexdigest())
        n=max(map(len,encoded))
        ids=torch.full((len(group),n),tok.pad_token_id or tok.eos_token_id,device=device,dtype=torch.long)
        mask=torch.zeros_like(ids)
        for i,seq in enumerate(encoded):
            ids[i,-len(seq):]=torch.tensor(seq,device=device)
            mask[i,-len(seq):]=1
        pos=(mask.cumsum(-1)-1).clamp_min(0)
        z=lm(input_ids=ids,attention_mask=mask,position_ids=pos,use_cache=False,logits_to_keep=1).logits[:,-1]
        scores=[z[i,indices].double().tolist() for i,indices in enumerate(targets)]
        probs=[torch.tensor(s,dtype=torch.float64).softmax(-1).tolist() for s in scores]
        torch.cuda.synchronize()
        ms=(time.perf_counter()-start)*1000
        return [dict(r, model=MODEL,revision=REV,mode="option_logits",loop=None,probs=p,pred=p.index(max(p)),
                     option_logits=s,prompt_sha256=h,input_tokens=len(seq),output_tokens=0,protocol=proto,
                     batch_id=group[0]["item_id"],batch_size=len(group),batch_wall_ms=ms,
                     latency_ms=ms if len(group)==1 else None,peak_memory_mib=torch.cuda.max_memory_allocated()/2**20)
                for r,p,s,h,seq in zip(group,probs,scores,hashes,encoded,strict=True)]
    with torch.inference_mode():
        smoke=rows(a.smoke)
        single=[measure([r])[0] for r in smoke]
        batched=[r for i in range(0,len(smoke),a.batch_size) for r in measure(smoke[i:i+a.batch_size])]
        parity=[dict(item_id=s["item_id"],singleton=s["pred"],batch=b["pred"],
                    max_probability_difference=max(abs(x-y) for x,y in zip(s["probs"],b["probs"],strict=True)))
                for s,b in zip(single,batched,strict=True)]
        (a.out/"smoke.json").write_text(dump(dict(load_seconds=elapsed,results=batched,singleton_parity=parity)))
        print("Completed smoke",flush=True)
        torch.cuda.reset_peak_memory_stats()
        with path.open("a",encoding="utf-8",newline="\n") as f:
            for i in range(len(prior),len(panel),a.batch_size):
                batch=measure(panel[i:i+a.batch_size])
                f.write("".join(dump(r)+"\n" for r in batch))
                f.flush()
                print(f"{i+len(batch)}/{len(panel)}",flush=True)
    (a.out/"complete.json").write_text(dump(dict(rows=len(panel),sha256=sha(path))))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("input","weights","manifest","smoke","out"):
        p.add_argument("--"+k,type=Path,required=True)
    p.add_argument("--batch-size",type=int,default=4)
    p.add_argument("--resident",type=int,default=4)
    args=p.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    with FileLock(str(args.out/"writer.lock"),timeout=0):
        run(args)
