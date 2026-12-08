"""Run matched Qwen chat generation with BF16 layers placed across local CUDA devices."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import socket
import string
import time

from filelock import FileLock
import torch
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer

from system_one_lm_baselines import parse_answer, render
from system_one_math_run import INSTRUCTION, dump, rows, sha


def batches(items, size):
    for start in range(0, len(items), size):
        yield items[start:start+size]


def run(args):
    model_name="Qwen3.8-27B"
    revision="1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0"
    if args.weights.name!=revision or not args.weights.is_dir():
        raise ValueError("Supply the fixed local Qwen3.8-27B snapshot")
    panel=rows(args.input)
    ndev=torch.cuda.device_count()
    cap=1024 if args.mode=="cot" else 32
    cfg=dict(model=model_name,revision=revision,mode=args.mode,chat=True,
             enable_thinking=args.mode=="cot",cap=cap,batch_size=args.batch_size,input_sha256=sha(args.input),
             smoke_sha256=sha(args.smoke),runner_sha256=sha(__file__),input_weights=str(args.weights),
             torch=str(torch.__version__),transformers=transformers.__version__,host=socket.gethostname(),
             devices=os.environ.get("CUDA_VISIBLE_DEVICES"),gpu=[torch.cuda.get_device_name(i) for i in range(ndev)],
             protocol=args.protocol,placement="balanced; GPU only",precision="bfloat16",seed=20261203)
    config=args.out/"config.json"
    if config.exists() and json.loads(config.read_bytes())!=cfg:
        raise ValueError("Run configuration changed")
    config.write_text(dump(cfg)+"\n",encoding="utf-8")
    pred=args.out/"predictions.jsonl"
    if pred.exists():
        with pred.open("rb+") as handle:
            old=handle.read()
            if old and not old.endswith(b"\n"):
                handle.truncate(old.rfind(b"\n")+1)
    prior=rows(pred) if pred.exists() else []
    if [r["item_id"] for r in prior]!=[r["item_id"] for r in panel[:len(prior)]]:
        raise ValueError("Resume prefix differs from input")
    if (args.out/"complete.json").is_file():
        if len(prior)!=len(panel) or json.loads((args.out/"complete.json").read_bytes())["sha256"]!=sha(pred):
            raise ValueError("Completed run does not match its manifest")
        return
    if len(prior)%args.batch_size and len(prior)<len(panel):
        # Timings describe the complete batch. Recompute any partially committed batch.
        cutoff=len(prior)-len(prior)%args.batch_size
        pred.write_bytes(b"".join((dump(r)+"\n").encode() for r in prior[:cutoff]))
        prior=prior[:cutoff]
    torch.manual_seed(20261203)
    torch.set_num_threads(4)
    def sync():
        for i in range(ndev):
            torch.cuda.synchronize(i)
    start=time.perf_counter()
    tok=AutoTokenizer.from_pretrained(args.weights,local_files_only=True,padding_side="left")
    if tok.pad_token_id is None:
        tok.pad_token=tok.eos_token
    model=AutoModelForCausalLM.from_pretrained(args.weights,dtype=torch.bfloat16,attn_implementation="sdpa",
        local_files_only=True,device_map="balanced",max_memory={i:"21GiB" for i in range(ndev)}).eval()
    if set(map(str,model.hf_device_map.values())) & {"cpu","disk"}:
        raise RuntimeError("Weights did not fit the specified GPU-only protocol")
    device=model.get_input_embeddings().weight.device
    sync()
    load_seconds=time.perf_counter()-start
    stop_ids=model.generation_config.eos_token_id
    stop_ids=set(stop_ids if isinstance(stop_ids,list) else [stop_ids])
    @torch.inference_mode()
    def score(items,batch_id):
        sync()
        begin=time.perf_counter()
        prompts=[]
        desc=[]
        for item in items:
            r=dict(instruction=INSTRUCTION,evidence=item["question"],candidates=[
                dict(id=letter,text=option) for letter,option in zip(string.ascii_uppercase,item["choices"])])
            prompt=tok.apply_chat_template([dict(role="user",content=render(r,cot=args.mode=="cot"))],
                tokenize=False,add_generation_prompt=True,enable_thinking=args.mode=="cot")
            prompts.append(prompt)
            desc.append(r)
        encoding=tok(prompts,return_tensors="pt",padding=True,add_special_tokens=False).to(device)
        generated=model.generate(**encoding,do_sample=False,use_cache=True,max_new_tokens=cap,pad_token_id=tok.pad_token_id)
        output=generated[:,encoding.input_ids.shape[1]:].cpu().tolist()
        lengths=encoding.attention_mask.sum(1).cpu().tolist()
        stamped=[]
        for item,r,prompt,ids,ntok in zip(items,desc,prompts,output,lengths):
            stop=next((i+1 for i,t in enumerate(ids) if t in stop_ids),len(ids))
            ids=ids[:stop]
            raw=tok.decode(ids,skip_special_tokens=False)
            visible=tok.decode(ids,skip_special_tokens=True)
            if args.mode=="cot" and prompt.rstrip().endswith("<think>"):
                visible=raw.split("</think>",1)[1] if "</think>" in raw else ""
                for special in tok.all_special_tokens:
                    visible=visible.replace(special,"")
            letter,rule=parse_answer(visible,r)
            stamped.append(dict(item,model=model_name,mode=args.mode,revision=revision,loop=None,
                protocol=args.protocol,prompt_sha256=hashlib.sha256(prompt.encode()).hexdigest(),
                input_tokens=ntok,output_tokens=len(ids),generated=raw,parse_rule=rule,
                pred=string.ascii_uppercase.index(letter) if letter else None,probs=None,
                hit_cap=len(ids)==cap,batch_id=batch_id,batch_size=len(items),latency_ms=None,peak_memory_mib=None))
        sync()
        wall=(time.perf_counter()-begin)*1000
        peaks=[torch.cuda.max_memory_allocated(i)/2**20 for i in range(ndev)]
        for r in stamped:
            r.update(batch_wall_ms=wall,peak_mib_by_gpu=peaks)
        return stamped
    smoke=[]
    for batch_id,group in enumerate(batches(rows(args.smoke),args.batch_size)):
        smoke.extend(score(group,batch_id))
    (args.out/"smoke.json").write_text(dump(dict(load_seconds=load_seconds,device_map=model.hf_device_map,
        results=smoke,input_sha256=sha(args.smoke)))+"\n",encoding="utf-8")
    for i in range(ndev):
        torch.cuda.reset_peak_memory_stats(i)
    with pred.open("a",encoding="utf-8",newline="\n") as handle:
        for i,group in enumerate(batches(panel[len(prior):],args.batch_size),len(prior)//args.batch_size):
            result=score(group,i)
            handle.write("".join(dump(r)+"\n" for r in result))
            handle.flush()
            print(args.mode,min(len(panel),(i+1)*args.batch_size),"/",len(panel),flush=True)
    (args.out/"complete.json").write_text(dump(dict(rows=len(panel),sha256=sha(pred)))+"\n",encoding="utf-8")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--weights",type=Path,required=True)
    p.add_argument("--mode",choices=["direct","cot"],required=True)
    p.add_argument("--input",type=Path,required=True)
    p.add_argument("--smoke",type=Path,required=True)
    p.add_argument("--batch-size",type=int,default=4)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--protocol",required=True)
    args=p.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    with FileLock(str(args.out/"writer.lock"),timeout=0):
        run(args)
