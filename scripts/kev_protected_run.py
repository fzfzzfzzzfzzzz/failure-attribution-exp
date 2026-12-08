"""Fresh model-conditioned interventions with the original menu as each model's baseline."""
import argparse
from contextlib import ExitStack
import fcntl
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import time

from kev_menu_paired_infer import pack, sha, write_json, setup_amit
from kev_protected_menus import menus


ROOT = Path.cwd()
OUT = ROOT/"results/kev_protected_menu_20261201"


def trials(row, evaluate):
    labels = list(row["menu"])
    full = evaluate(labels)
    schedule = menus(row,full)
    reduced = pack({k:v for k,v in schedule.items() if k!="original"}, evaluate)
    return dict(original=full, **reduced)


def load_kev(stack):
    import torch
    from kev.api import SystemOneRequest, to_record
    from kev.checkpoint import Checkpoint, LoadOptions
    from kev.model import SERVE_MAX_STATE, SERVE_MAX_BRANCH, encode
    from kev_deletion_pilot_infer import BASE_REVISION, REVISION, WEIGHTS, native_evaluator
    from kev_liu_tree import TreeScorer
    from kev_liu_tree_who_run import prep_tree
    path = Path(os.environ["HF_HUB_CACHE"])/"models--jaredpalmer--kev-4b/snapshots"/REVISION
    assert all(sha(path/k)==v for k,v in WEIGHTS.items())
    ck = Checkpoint(str(path))
    assert ck.meta.base_revision == BASE_REVISION
    tok, model = ck.load("cuda",LoadOptions.from_env())
    assert not model.training and not model.option_isolation and model.head.temperature==1
    assert next(model.lm.parameters()).dtype==torch.bfloat16 and model.head.q.weight.dtype==torch.float32
    native = native_evaluator(tok,model,stack)
    tree = TreeScorer(tok,model)

    def score(row):
        item = dict(instructions=row["instruction"],state=row["state"],question_id=row["question_id"])
        def plain(labels):
            result, enc = native(item,{k:row["menu"][k] for k in labels})
            assert enc["opt_idx"][0] == sorted(enc["opt_idx"][0]) and enc["opt_idx"][0][-1] < enc["decide_idx"][0]
            return result
        baseline = trials(row,plain)
        question = dict(type="choice",instructions=row["instruction"],criteria=row["menu"])
        rec,md = to_record(SystemOneRequest(model="kev-4b",state=row["state"],questions={row["question_id"]:question}))
        enc = encode(tok,rec,max_state=SERVE_MAX_STATE,max_branch=SERVE_MAX_BRANCH,strict=True,option_isolation=True)
        assert not enc["state_truncated"] and md[0]["keys"]==list(row["menu"])
        prepared=prep_tree(tree,enc,list(row["menu"]))
        def branched(labels):
            reading, = tree.evaluate(prepared,[labels])
            return reading["logits"]
        return dict(native=baseline,tree=trials(row,branched))
    return score,dict(revision=REVISION,base_revision=BASE_REVISION,weights=WEIGHTS)


def load_amit():
    score, identity = setup_amit()
    def run(row):
        # Only these fields are serialized by the released model adapter.
        request = {k:row[k] for k in ("id","menu","state","instruction")}
        def evaluate(labels):
            return score(dict(**request,variants={"single":labels}))["amit"]["single"]
        return dict(amit=trials(row,evaluate))
    return run,identity


def replay(rows, args):
    from who_dev_menu_amit import SOURCE, Scorer
    import torch
    sys.path.insert(0,str(SOURCE))
    part = OUT/f"amit_{args.index:02}.jsonl"
    meta = json.loads(part.with_suffix(".json").read_text())
    assert meta["sha256"]==sha(part) and meta["identity"]["inputs"]==sha(OUT/"inputs.jsonl")
    cases = []
    for row,line in zip(rows,part.read_text().splitlines(),strict=True):
        observed=json.loads(line)
        assert (row["dataset"],row["id"])==(observed["dataset"],observed["id"])
        z=observed["scores"]["amit"]
        b=max(z["original"],key=z["original"].get)
        changed=[a for a,v in z.items() if max(v,key=v.get)!=b]
        if changed:
            cases.append((row,{a:z[a] for a in ["original",*changed]}))
    evidence=[]
    if cases:
        scorer=Scorer()
        def rescore(row,reference):
            def one(labels):
                request=dict(sample_id=row["id"],state=row["state"],instruction=row["instruction"],
                             menu={k:row["menu"][k] for k in labels})
                return scorer.score(request)["amit"]["logits"]
            return pack({a:list(v) for a,v in reference.items()},one)
        for row,z in cases:
            assert rescore(row,z)==z
        scorer.model.backbone.float()
        torch.cuda.empty_cache()
        assert all(p.dtype==torch.float32 for p in scorer.model.parameters())
        for row,z in cases:
            evidence.append(dict(dataset=row["dataset"],id=row["id"],bf16=z,fp32=rescore(row,z)))
    write_json(OUT/f"precision_{args.index:02}.json",dict(cases=evidence,source=sha(part),runner=sha(__file__)))


def main(args):
    assert 0<=args.index<args.shards
    cache=ROOT/".cache/huggingface"
    os.environ.update(CUDA_VISIBLE_DEVICES=str(args.gpu),OMP_NUM_THREADS="2",HF_HOME=str(cache),HF_HUB_CACHE=str(cache/"hub"),
                      HF_HUB_OFFLINE="1",TRANSFORMERS_OFFLINE="1",KEV_DTYPE="bf16",KEV_BACKEND="torch",KEV_ATTN="sdpa",
                      KEV_FUSED="0",KEV_MERGE="0",KEV_CUDA_GRAPHS="0",KEV_TEMPERATURE="1.0",KEV_PREFIX_CACHE="0",
                      KEV_DATE_FACTS="0",KEV_MAX_BATCH="1",KEV_TRUNCATE_STATES="0",KEV_LORA_SCALE="1")
    sys.path.insert(0,str(ROOT/"vendor/kev"))
    import torch
    import transformers
    torch.set_num_threads(2)
    torch.manual_seed(42)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    inputs=OUT/"inputs.jsonl"
    assert sha(inputs)==args.input_hash
    rows=sorted((json.loads(s) for s in inputs.read_text().splitlines()),key=lambda r:-len(r["state"]))[args.index::args.shards]
    with ExitStack() as stack, torch.inference_mode():
        lock=stack.enter_context((ROOT/f".cache/p2_gpu{args.gpu}.lock").open("a"))
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        mode,used=subprocess.check_output(["nvidia-smi","-i",str(args.gpu),"--query-gpu=compute_mode,memory.used",
                                            "--format=csv,noheader,nounits"],text=True).strip().split(", ")
        assert mode!="Prohibited" and int(used)<700,(args.gpu,mode,used)
        if args.method=="precision":
            replay(rows,args)
            return
        score,model=load_kev(stack) if args.method=="kev" else load_amit()
        part=OUT/f"{args.method}_{args.index:02}.jsonl"
        lock=stack.enter_context(part.with_suffix(".lock").open("a"))
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        deps=["kev_menu_paired_infer.py","kev_protected_menus.py","kev_menu_paired_prepare.py"]
        deps+=["kev_deletion_pilot_infer.py","kev_liu_tree.py","kev_liu_tree_who_run.py","kev_mcq_deletion_run.py"] if args.method=="kev" else ["who_dev_menu_amit.py"]
        identity=dict(method=args.method,index=args.index,shards=args.shards,inputs=sha(inputs),runner=sha(__file__),
                      deps={n:sha(Path(__file__).with_name(n)) for n in deps}, model=model,torch=str(torch.__version__),
                      transformers=transformers.__version__,precision="bf16_backbone_fp32_head",tf32=False)
        head=part.with_suffix(".json")
        if head.exists():
            assert json.loads(head.read_text())["identity"]==identity
        else:
            assert not part.exists()
            write_json(head,dict(identity=identity))
        saved=[json.loads(s) for s in part.read_text().splitlines()] if part.exists() else []
        assert [(r["dataset"],r["id"]) for r in saved]==[(r["dataset"],r["id"]) for r in rows[:len(saved)]]
        start=time.monotonic()
        with part.open("a",encoding="utf8") as f:
            for i,row in enumerate(rows[len(saved):],len(saved)+1):
                z=score(row)
                f.write(json.dumps(dict(dataset=row["dataset"],id=row["id"],scores=z),allow_nan=False)+"\n")
                f.flush()
                if i<=2 or i%10==0:
                    print(i,len(rows),row["dataset"],round(time.monotonic()-start,1),flush=True)
        write_json(head,dict(identity=identity,rows=len(rows),sha256=sha(part),host=socket.gethostname(),
                             gpu=torch.cuda.get_device_name()))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("method",choices=("kev","amit","precision"))
    for name in ("index","shards","gpu"):
        p.add_argument("--"+name,type=int,required=True)
    p.add_argument("--input-hash",required=True)
    main(p.parse_args())
