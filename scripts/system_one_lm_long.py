"""Repeat the exact E2 batches at the historical 1,536-token budget; no labels or stopping by correctness."""
import argparse
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import socket
import sys
import time

from system_one_lm_baselines import BASE, codes, lines, parse_answer, render, sha


LIMIT = 1536


def run(a):
    os.environ.update(CUDA_VISIBLE_DEVICES=str(a.gpu), HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
                      TOKENIZERS_PARALLELISM="false", OMP_NUM_THREADS="2")
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    root = a.root.resolve()
    model_dir = root / ".cache/huggingface/hub/models--Qwen--Qwen3.5-4B-Base/snapshots" / BASE
    weights = json.loads(a.weights.read_bytes())[BASE]
    for name, digest in weights.items():
        if sha(model_dir/name) != digest:
            raise ValueError("Checkpoint digest mismatch: "+name)
    panel = lines(a.panel)
    if any(set(r) & {"gold","gold_id","rationale","answerKey"} for r in panel):
        raise ValueError("Expected only public items")
    ordered = sorted(panel, key=lambda r: len(render(r)))
    groups = [ordered[:1]] + [ordered[i:i+8] for i in range(1, len(ordered), 8)]
    assigned = [(i,g) for i,g in enumerate(groups) if i % a.shards == a.shard]
    assert assigned and all(g for _,g in assigned)
    spec = dict(panel_sha256=sha(a.panel),weight_sha256=weights,argv=sys.argv,shard=a.shard,shards=a.shards,
                gpu=a.gpu,device=torch.cuda.get_device_name(),host=socket.gethostname(),dtype="bfloat16",
                packages={p:importlib.metadata.version(p) for p in ("torch","transformers")},
                script_sha256=sha(Path(__file__)),baseline_sha256=sha(Path(__file__).with_name("system_one_lm_baselines.py")),
                seed=42,base=BASE,attn="sdpa",do_sample=False,use_cache=True,num_beams=1,max_new_tokens=LIMIT,
                selection="all panel rows in original E2 batch order/shape")
    meta_path = a.output.with_suffix(".meta.json")
    if meta_path.exists():
        if spec != json.loads(meta_path.read_bytes()):
            raise ValueError("Configuration drift")
    else:
        with meta_path.open("x",encoding="utf8") as f:
            json.dump(spec, f, indent=2)
    done = {(r["dataset"],r["qid"]) for r in lines(a.output)} if a.output.exists() else set()
    torch.set_num_threads(2)
    torch.manual_seed(42)
    tok = AutoTokenizer.from_pretrained(model_dir, local_files_only=True, padding_side="left")
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(model_dir, local_files_only=True, dtype=torch.bfloat16,
                                                 attn_implementation="sdpa").to("cuda").eval()
    eos = model.generation_config.eos_token_id
    eos_ids = set(eos if isinstance(eos, list) else [eos])
    settings = dict(do_sample=False, num_beams=1, use_cache=True, pad_token_id=tok.pad_token_id)
    with torch.inference_mode(), a.output.open("a",encoding="utf8",newline="\n") as f:
        warm = tok("Warm-up. Answer:",return_tensors="pt",add_special_tokens=False).to("cuda")
        model.generate(**warm, max_new_tokens=3, **settings)
        for index, group in assigned:
            keys = {(r["dataset"],r["qid"]) for r in group}
            if keys <= done:
                continue
            prompts = [render(r) for r in group]
            torch.cuda.reset_peak_memory_stats()
            torch.cuda.synchronize()
            start = time.perf_counter()
            packed = tok(prompts, add_special_tokens=False, padding=True, return_tensors="pt").to("cuda")
            lengths = packed.attention_mask.sum(-1).tolist()
            width = packed.input_ids.shape[1]
            gen = model.generate(**packed, max_new_tokens=LIMIT, **settings)[:,width:].tolist()
            records = []
            for row, prompt, length, ids in zip(group,prompts,lengths,gen):
                end = next((i for i,t in enumerate(ids) if t in eos_ids), None)
                ids = ids[:end+1] if end is not None else ids
                text = tok.decode(ids,skip_special_tokens=True)
                pred, rule = parse_answer(text,row)
                records.append(dict(dataset=row["dataset"],qid=row["qid"],split=row["split"],method="E2-long",
                    prediction=pred,extraction=rule,order=[c["id"] for c in row["candidates"]],letter_to_id=codes(row),
                    prompt_sha256=hashlib.sha256(prompt.encode()).hexdigest(),completion=text,completion_ids=ids,
                    input_tokens=length,output_tokens=len(ids),forwards=len(ids),ended_with_eos=end is not None,
                    max_new_tokens=LIMIT,batch_size=len(group),batch_forwards=len(gen[0]),batch_id=index,
                    padded_input_width=width,api_calls=1))
            torch.cuda.synchronize()
            elapsed = time.perf_counter()-start
            for row in records:
                if (row["dataset"],row["qid"]) not in done:
                    row.update(seconds=elapsed/len(group),batch_seconds=elapsed,
                               peak_cuda_allocated_bytes=torch.cuda.max_memory_allocated())
                    f.write(json.dumps(row,ensure_ascii=False,allow_nan=False)+"\n")
            f.flush()
            print("batch",index,len(group),round(elapsed,2),flush=True)


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("root","panel","weights","output"):
        p.add_argument("--"+name,type=Path,required=True)
    for name in ("gpu","shard","shards"):
        p.add_argument("--"+name,type=int,required=True)
    run(p.parse_args())
