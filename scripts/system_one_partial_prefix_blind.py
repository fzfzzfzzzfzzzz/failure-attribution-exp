"""Freeze an option-blind development generation panel; run bare base greedy, then merge intact traces."""
import argparse
from collections import Counter
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import socket
import sys
import time

from system_one_lm_baselines import BASE,sha


ROOT=Path.cwd()
RUN=ROOT/"results/system_one_partial_prefix_20261203/blind"
ORIGINAL=ROOT/"results/system_one_d123_20261202/real_train.jsonl"
PROTOCOL=ROOT/"configs/system_one_partial_prefix_20261203.json"
WEIGHTS=ROOT/"results/system_one_recovery_20261202/lm/weights.json"
SEED="partial-prefix-dev-v1"
TEMPLATE=("Identify the quantities or concepts in the question and explain the relationships needed to reason "
          "about it. Give only intermediate analysis. Stop before a conclusion or a final answer."
          "\n\nQuestion: {stem}\n\nIntermediate analysis:")
MENU_FORMAT=re.compile(r"(?:^|\n)\s*(?:choices\s*:|options\s*:|\([A-E]\)\s+|[A-E][.)]\s+)",re.I)


def load(p):
    return [json.loads(line) for line in p.read_text(encoding="utf8").splitlines()]


def as_lines(rows):
    return "".join(json.dumps(r,ensure_ascii=False,allow_nan=False,separators=(",",":"))+"\n" for r in rows).encode()


def frozen(p,data):
    if p.exists():
        if p.read_bytes()!=data: raise ValueError(f"Existing output differs: {p}")
        return
    with p.open("xb") as f:f.write(data)


def render(stem):
    # Deliberately accepts only the question's public evidence string.
    return TEMPLATE.format(stem=stem)


def prepare():
    RUN.mkdir(parents=True,exist_ok=True)
    config=json.loads(PROTOCOL.read_bytes())
    rows=load(ORIGINAL)
    assert all(q["split"]=="real_train" and q["variant"]=="original" for q in rows)
    assert len({(q["dataset"],q["qid"]) for q in rows})==len(rows)
    assert Counter(q["dataset"] for q in rows)=={"AQuA-RAT":96,"CommonsenseQA":96}
    assert all(not set(q).intersection({"gold","gold_id","answerKey","answer","rationale"}) for q in rows)
    chosen=[]
    for ds in config["blind"]["tasks"]:
        items=[q for q in rows if q["dataset"]==ds]
        items.sort(key=lambda q:sha256(f'{SEED}|{ds}|{q["qid"]}'.encode()).digest())
        chosen.extend(items[:24])
    assert len(chosen)==config["blind"]["n"]==48
    source_rows=[]; panel=[]
    for q in chosen:
        stem=q["evidence"]
        assert not MENU_FORMAT.search(stem)
        assert len(stem)>0 and len(q["candidates"])==5
        # Preserve native reader fields separately; the generation worker only opens source_rows.
        panel.append(dict(q,split="dev",historical_split=q["split"],panel="blind"))
        source_rows.append(dict(dataset=q["dataset"],qid=q["qid"],split="dev",evidence=stem))
    frozen(RUN/"panel.jsonl",as_lines(panel))
    frozen(RUN/"teacher_inputs.jsonl",as_lines(source_rows))
    protocol=dict(overall_protocol_sha256=sha(PROTOCOL),source="results/system_one_d123_20261202/real_train.jsonl",
        source_sha256=sha(ORIGINAL),selection=SEED+"|dataset|qid per task first 24 by ascending SHA256, no outcome filtering",
        counts=dict(Counter(q["dataset"] for q in panel)),split="dev; prior D123 real training pool; no fresh holdout",
        prompt_template=TEMPLATE,option_visibility="Only teacher_inputs.evidence reaches render; no menu rendering, task instruction, "
        "labels, reference rationale, candidate texts or identifiers appended. Legitimate symbols A-E within stems preserved.",
        stem_check="Every selected historical evidence string is a public question stem; checked for enumerated answer lines. No rows dropped or edited.",
        base_revision=BASE,base_hashes=json.loads(WEIGHTS.read_bytes())[BASE],adapter=None,precision="bfloat16",
        max_new_tokens=128,do_sample=False,num_beams=1,use_cache=True,chat_template=False,batch_size=1,seed=42,
        termination="Greedy stop at tokenizer/model EOS or cap; retain raw trajectory even if teacher ignores request to stop before the answer. "
        "Conservative shared gold-blind screening cuts explicit terminal answers before injection.",
        raw_cost="Warm single-example generation synchronized on GPU, fresh prompt tokenization to raw token IDs on CPU. Excludes model load.",
        downstream="Common archive/blind cleaning, donor matching and truncation under frozen overall protocol.",
        panel_sha256=sha(RUN/"panel.jsonl"),teacher_inputs_sha256=sha(RUN/"teacher_inputs.jsonl"),script_sha256=sha(Path(__file__)))
    frozen(RUN/"protocol.json",(json.dumps(protocol,ensure_ascii=False,indent=2)+"\n").encode())
    print("frozen",len(panel),sha(RUN/"protocol.json"),flush=True)


def generate(args):
    import fcntl
    os.environ.update(CUDA_VISIBLE_DEVICES=str(args.gpu),HF_HUB_OFFLINE="1",TRANSFORMERS_OFFLINE="1",
                      TOKENIZERS_PARALLELISM="false",OMP_NUM_THREADS="2")
    import torch
    import transformers
    from transformers import AutoModelForCausalLM,AutoTokenizer
    from system_one_recovery_native import gpu_free
    protocol=json.loads((RUN/"protocol.json").read_bytes())
    assert protocol["script_sha256"]==sha(Path(__file__)) and protocol["teacher_inputs_sha256"]==sha(RUN/"teacher_inputs.jsonl")
    assert protocol["overall_protocol_sha256"]==sha(PROTOCOL)
    base=ROOT/".cache/huggingface/hub/models--Qwen--Qwen3.5-4B-Base/snapshots"/BASE
    assert BASE==protocol["base_revision"]
    assert {k:sha(base/k) for k in protocol["base_hashes"]}==protocol["base_hashes"]
    rows=load(RUN/"teacher_inputs.jsonl")[args.shard::2]
    assert all(set(q)=={"dataset","qid","split","evidence"} for q in rows) and len(rows)==24
    dest=RUN/f"teacher_shard_{args.shard}.jsonl"
    assert not dest.exists()
    with (ROOT/f".cache/p2_gpu{args.gpu}.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        device=gpu_free(args.gpu)
        torch.manual_seed(42);torch.set_num_threads(2)
        torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
        tok=AutoTokenizer.from_pretrained(base,local_files_only=True,padding_side="left")
        model=AutoModelForCausalLM.from_pretrained(base,dtype=torch.bfloat16,local_files_only=True,
                                                    attn_implementation="sdpa").to("cuda").eval()
        eos=model.generation_config.eos_token_id
        eos=set(eos if isinstance(eos,list) else [eos])
        settings=dict(do_sample=False,num_beams=1,use_cache=True,pad_token_id=tok.pad_token_id or tok.eos_token_id)
        meta=dict(gpu=device,physical_gpu=args.gpu,device_name=torch.cuda.get_device_name(),host=socket.gethostname(),
                  torch=str(torch.__version__),transformers=transformers.__version__,cuda=torch.version.cuda,
                  revision=BASE,adapter=None,shard=args.shard,n=len(rows),protocol_sha256=sha(RUN/"protocol.json"),
                  eos_ids=sorted(eos),dtype="bfloat16",attn="sdpa",argv=sys.argv)
        stage=dest.with_suffix(".pending")
        with torch.inference_mode(),stage.open("x",encoding="utf8",newline="\n") as f:
            warm=tok("Identify a useful relation.",add_special_tokens=False,return_tensors="pt").to("cuda")
            model.generate(**warm,max_new_tokens=3,**settings)
            torch.cuda.synchronize()
            for i,q in enumerate(rows):
                prompt=render(q["evidence"])
                torch.cuda.reset_peak_memory_stats();torch.cuda.synchronize()
                start=time.perf_counter()
                x=tok(prompt,add_special_tokens=False,return_tensors="pt").to("cuda")
                inp=x.input_ids[0].tolist()
                ids=model.generate(**x,max_new_tokens=128,**settings)[0,len(inp):].tolist()
                torch.cuda.synchronize()
                elapsed=time.perf_counter()-start
                assert 0<len(ids)<=128 and not set(ids[:-1]).intersection(eos)
                assert len(ids)==128 or ids[-1] in eos
                row=dict(dataset=q["dataset"],qid=q["qid"],split="dev",prompt=prompt,prompt_sha256=sha256(prompt.encode()).hexdigest(),
                         prompt_ids=inp,input_tokens=len(inp),completion_ids=ids,completion=tok.decode(ids,skip_special_tokens=True),
                         raw_text=tok.decode(ids,skip_special_tokens=False),output_tokens=len(ids),max_new_tokens=128,
                         ended_with_eos=ids[-1] in eos,stop_reason="eos" if ids[-1] in eos else "length",
                         batch_size=1,seconds=elapsed,peak_cuda_allocated_bytes=torch.cuda.max_memory_allocated(),
                         gpu=args.gpu,device=torch.cuda.get_device_name(),base_revision=BASE)
                f.write(json.dumps(row,ensure_ascii=False,allow_nan=False)+"\n");f.flush()
                print(i+1,len(rows),q["dataset"],q["qid"],len(ids),round(elapsed,3),flush=True)
        stage.rename(dest)
        meta["output_sha256"]=sha(dest)
        frozen(dest.with_suffix(".json"),(json.dumps(meta,ensure_ascii=False,indent=2)+"\n").encode())


def merge():
    import statistics
    protocol=json.loads((RUN/"protocol.json").read_bytes())
    source=load(RUN/"teacher_inputs.jsonl")
    gathered={}; hashlog={}
    for i in range(2):
        fp=RUN/f"teacher_shard_{i}.jsonl";m=json.loads(fp.with_suffix(".json").read_bytes())
        assert m["protocol_sha256"]==sha(RUN/"protocol.json") and m["output_sha256"]==sha(fp)
        hashlog[fp.name]=m["output_sha256"]
        for q in load(fp):
            key=q["dataset"],q["qid"]
            assert key not in gathered and len(q["completion_ids"])==q["output_tokens"]
            gathered[key]=q
    raw=[gathered.pop((q["dataset"],q["qid"])) for q in source]
    assert not gathered and len(raw)==48
    for q,r in zip(source,raw,strict=True):assert r["prompt"]==render(q["evidence"])
    frozen(RUN/"teacher_raw.jsonl",as_lines(raw))
    meta=dict(rows=len(raw),source_sha256=sha(RUN/"teacher_inputs.jsonl"),panel_sha256=protocol["panel_sha256"],
              joined_sha256=sha(RUN/"teacher_raw.jsonl"),shard_hashes=hashlog,generated_tokens=sum(q["output_tokens"] for q in raw),
              stop_reason_counts=dict(Counter(q["stop_reason"] for q in raw)),total_measured_gpu_seconds=sum(q["seconds"] for q in raw),
              median_per_question_seconds=statistics.median(q["seconds"] for q in raw))
    frozen(RUN/"generation_summary.json",(json.dumps(meta,indent=2)+"\n").encode())
    print(meta,flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action",choices=["prepare","generate","merge"])
    cli.add_argument("--gpu",type=int);cli.add_argument("--shard",type=int,choices=[0,1])
    a=cli.parse_args()
    if a.action=="prepare":prepare()
    elif a.action=="generate":generate(a)
    else:merge()
