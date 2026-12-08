"""Recheck Amit top-choice changes with the old winner retained, using FP32."""
import argparse
import fcntl
import json
import os
import subprocess
import sys

from kev_menu_paired_infer import OUT, ROOT, sha, write_json


def main(index, gpu):
    os.environ.update(CUDA_VISIBLE_DEVICES=str(gpu), HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", OMP_NUM_THREADS="2")
    from who_dev_menu_amit import SOURCE, Scorer
    sys.path.insert(0,str(SOURCE))
    import torch
    torch.manual_seed(42)
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    part = OUT/f"amit_{index:02}.jsonl"
    manifest = json.loads(part.with_suffix(".json").read_text())
    assert sha(part)==manifest["sha256"] and sha(OUT/"inputs.jsonl")==manifest["identity"]["inputs_sha256"]
    rows = {(r["dataset"],r["id"]):r for s in (OUT/"inputs.jsonl").read_text().splitlines() if (r:=json.loads(s))}
    cases = []
    for s in part.read_text().splitlines():
        r=json.loads(s)
        base=r["scores"]["amit"]["original"]
        old=max(base,key=base.get)
        affected=[a for a,v in r["scores"]["amit"].items() if old in v and max(v,key=v.get)!=old]
        if affected:
            cases.append((rows[r["dataset"],r["id"]],r["scores"]["amit"],["original",*affected]))
    records=[]
    if cases:
        with (ROOT/f".cache/p2_gpu{gpu}.lock").open("a") as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            mode, used = subprocess.check_output(["nvidia-smi","-i",str(gpu),"--query-gpu=compute_mode,memory.used",
                "--format=csv,noheader,nounits"],text=True).strip().split(", ")
            assert mode != "Prohibited" and int(used)<700
            scorer=Scorer()
            def run(row,arm):
                menu={k:row["menu"][k] for k in row["variants"][arm]}
                request=dict(sample_id=row["id"],state=row["state"],instruction=row["instruction"],menu=menu)
                return scorer.score(request)["amit"]["logits"]
            for row,old,arms in cases:
                for arm in arms:
                    assert run(row,arm)==old[arm]
            scorer.model.backbone.float()
            torch.cuda.empty_cache()
            assert all(p.dtype==torch.float32 for p in scorer.model.parameters())
            for row,old,arms in cases:
                values = {a:run(row,a) for a in arms}
                records.append(dict(dataset=row["dataset"],id=row["id"],bf16={a:old[a] for a in arms},fp32=values))
                print(row["id"],len(arms),flush=True)
    write_json(OUT/f"precision_{index:02}.json", dict(source_sha256=sha(part),runner_sha256=sha(__file__),
               inputs_sha256=sha(OUT/"inputs.jsonl"), bf16_reproduction="exact", tf32=False, cases=records))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--index",type=int,required=True)
    p.add_argument("--gpu",type=int,required=True)
    args=p.parse_args()
    main(args.index,args.gpu)
