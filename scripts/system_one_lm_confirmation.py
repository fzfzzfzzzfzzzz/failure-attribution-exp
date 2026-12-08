"""Independent cohort: score E1, generate once at 1,536, and read nested E2 at 640."""
import argparse
import gc
import hashlib
import json
import os
from pathlib import Path
import time

from system_one_lm_baselines import BASE, codes, lines, parse_answer, render, sha
from system_one_lm_long import run as long_run


def run(args):
    args.output.parent.mkdir(parents=True, exist_ok=True)
    long_run(args)
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    gc.collect()
    torch.cuda.empty_cache()
    full = lines(args.output)
    if args.output.with_suffix(".scored.jsonl").exists():
        if len(lines(args.output.with_suffix(".scored.jsonl"))) == 2*len(full):
            return
        raise ValueError("Existing scoring file is incomplete")
    panel = {(r["dataset"],r["qid"]):r for r in lines(args.panel)}
    model_dir = args.root.resolve()/".cache/huggingface/hub/models--Qwen--Qwen3.5-4B-Base/snapshots"/BASE
    tok = AutoTokenizer.from_pretrained(model_dir, local_files_only=True, padding_side="left")
    model = AutoModelForCausalLM.from_pretrained(model_dir, local_files_only=True, dtype=torch.bfloat16,
                                                 attn_implementation="sdpa").to("cuda").eval()
    rows = []
    with torch.inference_mode():
        warm = tok("Warm-up. Answer:",return_tensors="pt",add_special_tokens=False).to("cuda")
        model(**warm,use_cache=False,logits_to_keep=1)
        for r in full:
            item = panel[r["dataset"],r["qid"]]
            prompt = render(item)
            assert hashlib.sha256(prompt.encode()).hexdigest() == r["prompt_sha256"]
            token_ids = r["completion_ids"][:640]
            shorter_text = tok.decode(token_ids, skip_special_tokens=True)
            pred, rule = parse_answer(shorter_text,item)
            short = dict(r)
            short.update(method="E2",max_new_tokens=640,output_tokens=len(token_ids),forwards=len(token_ids),
                         prediction=pred,extraction=rule,completion=shorter_text,completion_ids=token_ids,
                         ended_with_eos=r["ended_with_eos"] and len(token_ids)==r["output_tokens"],
                         seconds=None,batch_seconds=None,peak_cuda_allocated_bytes=None,
                         batch_forwards=None,provenance="prefix_of_same_1536_generation")
            rows.append(short)
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            start=time.perf_counter()
            packed=tok(prompt,return_tensors="pt",add_special_tokens=False).to("cuda")
            logits=model(**packed,use_cache=False,logits_to_keep=1).logits[0,-1].float()
            prefix=packed.input_ids[0].tolist()
            labels=codes(item)
            tids=[]
            for letter in labels:
                ext=tok.encode(prompt+" "+letter,add_special_tokens=False)
                if ext[:-1]!=prefix:
                    raise ValueError("Invalid next-token letter continuation")
                tids.append(ext[-1])
            assert len(set(tids)) == len(tids)
            menu=logits[tids]
            lp=logits.log_softmax(-1)[tids]
            score=dict(dataset=item["dataset"],qid=item["qid"],split=item["split"],method="E1",
                prediction=list(labels.values())[menu.argmax().item()],prompt_sha256=r["prompt_sha256"],prompt=prompt,
                probabilities=dict(zip(labels.values(),menu.softmax(-1).tolist())),logits=dict(zip(labels.values(),menu.tolist())),
                vocabulary_logprobs=dict(zip(labels.values(),lp.tolist())),candidate_mass=lp.exp().sum().item(),
                continuation_token_ids=dict(zip(labels,tids)),order=list(labels.values()),letter_to_id=labels,
                input_tokens=len(prefix),output_tokens=0,forwards=1,batch_forwards=1,batch_size=1,api_calls=1,
                peak_cuda_allocated_bytes=torch.cuda.max_memory_allocated(),max_new_tokens=0)
            torch.cuda.synchronize()
            score["seconds"]=score["batch_seconds"]=time.perf_counter()-start
            rows.append(score)
    path=args.output.with_suffix(".scored.jsonl")
    staging=path.with_suffix(".writing")
    with staging.open("w",encoding="utf8",newline="\n") as f:
        for r in rows:
            f.write(json.dumps(r,ensure_ascii=False,allow_nan=False)+"\n")
    os.replace(staging,path)
    audit=dict(full_sha256=sha(args.output),scored_sha256=sha(path),script_sha256=sha(Path(__file__)),
               n=len(full),short_timing="derived from full output; no separately timed 640-token run")
    with path.with_suffix(".json").open("x",encoding="utf8") as f:
        json.dump(audit,f,indent=2)


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("root","panel","weights","output"):
        p.add_argument("--"+name,type=Path,required=True)
    for name in ("gpu","shard","shards"):
        p.add_argument("--"+name,type=int,required=True)
    run(p.parse_args())
