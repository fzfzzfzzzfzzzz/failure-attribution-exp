"""Paired candidate-menu intervention using the exact released Qwen base LM."""
import argparse
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import string
import subprocess
import time

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/kev_qwen_flip_20261128"
REVISION = "1001bb4d826a52d1f399e183466143f4da7b741b"
REPO = "Qwen/Qwen3.5-4B-Base"
SNAPSHOT = ROOT/".cache/huggingface/hub/models--Qwen--Qwen3.5-4B-Base/snapshots"/REVISION
SUFFIX = "\nAnswer (one letter):"


def file_hash(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda:f.read(4 << 20),b""):
            h.update(block)
    return h.hexdigest()


def rows(path):
    return [json.loads(line) for line in path.read_text(encoding="utf8").splitlines() if line]


def check_exclusive(gpu, before):
    pids = subprocess.check_output(["nvidia-smi","-i",str(gpu),"--query-compute-apps=pid",
                                    "--format=csv,noheader,nounits"],text=True)
    foreign = [s for s in pids.splitlines() if s.strip().isdigit() and int(s.strip()) != os.getpid()]
    if foreign:
        raise RuntimeError(f"GPU {gpu} has another compute process at {before}: {foreign}")


def verify():
    spec = next(row for row in json.loads((ROOT/"models/manifest.json").read_text())
                if row["repo"] == REPO and row["revision"] == REVISION)
    manifest = {}
    for row in spec["files"]:
        name = row["file"]
        if name in {"config.json","tokenizer_config.json","tokenizer.json","model.safetensors.index.json"} or name.endswith(".safetensors"):
            actual = file_hash(SNAPSHOT/name)
            if actual != row["sha256"]:
                raise ValueError("Unexpected frozen model component: "+name)
            manifest[name] = actual
    if sum(name.endswith(".safetensors") for name in manifest)!=2:
        raise ValueError("Incomplete checkpoint")
    return manifest


def render(case, menu, codes):
    opts = "\n".join(f"{codes[sid]}. {sid}: {description}" for sid,description in case[menu+"_criteria"].items())
    return case["state"]+"\n\n"+case["instructions"]+"\nChoices:\n"+opts+SUFFIX


def run(shard, nshards, gpu):
    check_exclusive(gpu,"start")
    os.environ.update(HF_HOME=str(ROOT/".cache/huggingface"),HF_HUB_OFFLINE="1",TRANSFORMERS_OFFLINE="1",
                      CUDA_VISIBLE_DEVICES=str(gpu),TOKENIZERS_PARALLELISM="false")
    import torch
    from transformers import AutoTokenizer, Qwen3_5ForConditionalGeneration
    torch.set_num_threads(2)
    torch.manual_seed(42)
    weights = verify()
    tok = AutoTokenizer.from_pretrained(SNAPSHOT,local_files_only=True)
    model = Qwen3_5ForConditionalGeneration.from_pretrained(SNAPSHOT,dtype=torch.bfloat16,attn_implementation="sdpa",
                                                             local_files_only=True).eval().to("cuda:0")
    if any("lora_" in key for key,_ in model.named_parameters()):
        raise ValueError("Expected a bare generative model")
    source = OUT/"public_cases.jsonl"
    dest = OUT/"qwen"
    dest.mkdir(exist_ok=True)
    out = dest/f"shard{shard}.jsonl"
    meta = dict(repo=REPO, revision=REVISION, model_class=type(model).__name__, dtype=str(model.dtype),
                attention="sdpa", manual_seed=42, weight_sha256=weights, gpu_name=torch.cuda.get_device_name(),
                gpu=gpu,shard=shard,num_shards=nshards,public_sha256=file_hash(source),
                script_sha256=file_hash(Path(__file__)),packages={k:importlib.metadata.version(k) for k in ("torch","transformers")})
    manifest = dest/f"manifest{shard}.json"
    if manifest.exists() and json.loads(manifest.read_text())!=meta:
        raise ValueError("Cannot combine different settings")
    manifest.write_text(json.dumps(meta,indent=2),encoding="utf8")
    complete = {(r["trace_id"],r["mapping"],r["menu"]) for r in rows(out)} if out.exists() else set()
    cases = sorted(rows(source),key=lambda c:(-len(c["state"]),c["trace_id"]))[shard::nshards]
    with torch.inference_mode(), out.open("a",encoding="utf8") as stream:
        for case in cases:
            tid = case["trace_id"]
            all_ids = list(case["full_criteria"])
            if len(all_ids)>len(string.ascii_uppercase) or not set(case["reduced_criteria"]).issubset(all_ids):
                raise ValueError("Unsupported menu "+tid)
            for name in ("forward","reverse"):
                letters = string.ascii_uppercase[:len(all_ids)]
                codes = dict(zip(all_ids,letters if name=="forward" else letters[::-1]))
                for menu in ("full","reduced"):
                    if (tid,name,menu) in complete:
                        continue
                    check_exclusive(gpu,tid)
                    given = case[menu+"_criteria"]
                    prompt = render(case,menu,codes)
                    pids = tok.encode(prompt,add_special_tokens=False)
                    suffix_ids = {}
                    for sid in given:
                        full = tok.encode(prompt+" "+codes[sid],add_special_tokens=False)
                        if len(full)!=len(pids)+1 or full[:-1]!=pids:
                            raise ValueError(f"Answer is not a verified next token: {tid}/{sid}")
                        suffix_ids[sid] = full[-1]
                    if len(set(suffix_ids.values()))!=len(suffix_ids):
                        raise ValueError("Non-distinct code tokens")
                    input_ids = torch.tensor([pids],device="cuda")
                    logits = model(input_ids=input_ids,use_cache=False,logits_to_keep=1).logits[0,-1].float()
                    selected = logits[list(suffix_ids.values())]
                    softmax = selected.softmax(-1).tolist()
                    logprobs = logits.log_softmax(-1)[list(suffix_ids.values())].tolist()
                    values = selected.tolist()
                    record = dict(trace_id=tid,mapping=name,menu=menu,step_to_code=codes,
                                  input_tokens=len(pids), native_token_ids=suffix_ids,
                                  prompt_sha256=hashlib.sha256(prompt.encode()).hexdigest(),
                                  logits=dict(zip(given,values)), vocabulary_logprobs=dict(zip(given,logprobs)),
                                  probabilities=dict(zip(given,softmax)),choice=list(given)[selected.argmax().item()])
                    stream.write(json.dumps(record,ensure_ascii=False)+"\n")
                    stream.flush()
            print(shard,tid,flush=True)
    print(f"done shard {shard}", flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shard",type=int,required=True)
    parser.add_argument("--num-shards",type=int,required=True)
    parser.add_argument("--gpu",type=int,required=True)
    args=parser.parse_args()
    run(args.shard,args.num_shards,args.gpu)
