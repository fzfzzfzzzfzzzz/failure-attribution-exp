"""Post hoc precision audit of all three D tree B→C changes.

Run each precision in a fresh process, BF16 first. Uses standalone full-context
forwards for both menus. Never writes to D's frozen inputs or main predictions.
"""
import argparse
import collections
import fcntl
import os
from pathlib import Path
import subprocess
import sys
import json
from importlib.metadata import version

from abcd_d_run import BASE, REVISION, WEIGHTS, digest, measure, read_jsonl, write_json

CASES = [("ww-algorithm_generated-0064","dependency"),
         ("ww-algorithm_generated-0027","masprism_top3"),
         ("ww-algorithm_generated-0097","triage")]


def run(args):
    root = args.root
    cache = root/".cache/huggingface"
    uuid, used = subprocess.check_output(["nvidia-smi","-i",str(args.gpu),"--query-gpu=uuid,memory.used",
                                          "--format=csv,noheader,nounits"], text=True).strip().split(", ")
    assert int(used)<700
    os.environ.update(CUDA_VISIBLE_DEVICES=uuid, HF_HOME=str(cache), HF_HUB_CACHE=str(cache/"hub"),
                      HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", OMP_NUM_THREADS="2", MKL_NUM_THREADS="2",
                      KEV_BACKEND="torch",KEV_ATTN="sdpa",KEV_FUSED="0",KEV_MERGE="0",KEV_CUDA_GRAPHS="0",
                      KEV_TRUNCATE_STATES="0",KEV_MAX_BATCH="1",KEV_PREFIX_CACHE="0",KEV_TEMPERATURE="1.0",
                      KEV_DATE_FACTS="0",KEV_LORA_SCALE="1",TOKENIZERS_PARALLELISM="false",
                      NVIDIA_TF32_OVERRIDE="0",PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True")
    sys.path.insert(0,str(root/"vendor/kev"))
    import torch
    from kev.checkpoint import Checkpoint, LoadOptions
    from kev_liu_tree import TreeScorer
    torch.manual_seed(42)
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    dtype = torch.float32 if args.precision=="fp32" else torch.bfloat16
    ckdir = cache/"hub/models--jaredpalmer--kev-4b/snapshots"/REVISION
    assert all(digest(ckdir/k)==v for k,v in WEIGHTS.items())
    ck = Checkpoint(str(ckdir))
    assert ck.meta.base_revision == BASE
    options = LoadOptions(dtype=dtype,merge=False,attn="sdpa",temperature=1.,backend="torch",cuda_graphs=False,fused=False)
    tok, model = ck.load("cuda", options)
    model.eval().requires_grad_(False)
    tree = TreeScorer(tok,model)
    params = collections.Counter()
    for p in model.parameters():
        assert p.device.type=="cuda"
        if p.is_floating_point():
            params[str(p.dtype)] += p.numel()
    assert next(model.lm.parameters()).dtype==dtype and model.head.q.weight.dtype==torch.float32
    if args.precision=="fp32":
        assert set(params)=={"torch.float32"}
    assert not torch.backends.cuda.matmul.allow_tf32 and not torch.backends.cudnn.allow_tf32
    assert not torch.is_autocast_enabled() and torch.get_float32_matmul_precision()=="highest"
    inputs = Path("inputs.jsonl")
    assert digest(inputs)==json.loads(Path("freeze.json").read_bytes())["inputs_sha256"]
    rows = {r["qid"]:r for r in read_jsonl(inputs)}
    previous = {x["qid"]:x for f in Path.cwd().glob("shard??.jsonl") for x in read_jsonl(f)}
    assert len(rows)==len(previous)==134
    identity = dict(precision=args.precision, device=uuid, weights=WEIGHTS, base=BASE, revision=REVISION,
                    inputs_sha256=digest(inputs), params=params, matmul=torch.get_float32_matmul_precision(),
                    tf32_matmul=torch.backends.cuda.matmul.allow_tf32, tf32_cudnn=torch.backends.cudnn.allow_tf32,
                    autocast=torch.is_autocast_enabled(), gpu=torch.cuda.get_device_name(), native_sdpa=True,
                    versions={k:version(k) for k in ("torch","transformers","peft")},
                    scripts={s:digest(Path(__file__).with_name(s)) for s in
                             ("abcd_d_precision.py","abcd_d_run.py","kev_liu_tree.py","kev_liu_tree_who_run.py")})
    print("loaded",args.precision,params,flush=True)
    with torch.inference_mode():
        for qid, arm in CASES[args.index::2]:
            row = rows[qid]
            views = {}
            for key,order in [("full",list(row["menu"])),(arm,row["short"][arm])]:
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats()
                score = measure(row,order,tok,model,tree,torch.cuda.synchronize,False)
                ref = previous[qid]["views"][key]
                assert score["order"]==ref["order"] and score["input_ids_sha256"]==ref["input_ids_sha256"]
                if args.precision=="bf16":
                    for m in ("native","tree"):
                        assert score[m]["logits"]==ref[m]["logits"],(qid,key,m)
                score["peak_mib"] = torch.cuda.max_memory_allocated()/2**20
                views[key] = score
                print(qid,key,score["tree"]["choice"],score["peak_mib"],flush=True)
            dest = Path("precision")/(args.precision+"_"+qid+".json")
            write_json(dest,dict(identity=identity,qid=qid,arm=arm,views=views))


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,required=True)
    p.add_argument("--gpu",type=int,required=True)
    p.add_argument("--index",type=int,choices=[0,1],required=True)
    p.add_argument("--precision",choices=["bf16","fp32"],required=True)
    args = p.parse_args()
    with (args.root/f".cache/p2_gpu{args.gpu}.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        run(args)
