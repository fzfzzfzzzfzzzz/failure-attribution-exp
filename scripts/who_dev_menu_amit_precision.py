"""Replay every observed within-model survivor flip under FP32, deduplicating menus."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import sys

from who_dev_menu_amit import OUT, ROOT, SOURCE, Scorer, digest, metadata, read
from who_dev_menu_amit_replay import visible_branch_digests


def inputs():
    req = {r["sample_id"]:r for r in read(OUT/"requests.jsonl")}
    scores = {r["sample_id"]:r for r in read(OUT/"amit_predictions.jsonl")}
    observed = []
    for o in read(OUT/"operations.jsonl"):
        if o["op"] == "original":
            continue
        x,y=(scores[o[k]]["amit"] for k in ("base_id","request_id"))
        if x["choice"] != y["choice"] and x["choice"] in y["logits"]:
            observed.append(o)
    existing_path = OUT/"amit_replay.json"
    previous = json.loads(existing_path.read_text())
    assert previous["source_sha256"] == digest(OUT/"amit_predictions.jsonl")
    cases = {k:dict(bf16_repeat=v["bf16_repeat"],fp32=v["fp32"],visible_inputs=v["visible_inputs"])
             for k,v in previous["cases"].items()}
    first = json.loads((OUT/"amit_0061_precision.json").read_text())
    for k, row in first["cases"].items():
        enriched = dict(bf16_repeat=row["bf16_repeat"]["amit"], fp32=row["fp32"]["amit"], visible_inputs=row["canonical"])
        if k in cases:
            assert enriched == cases[k]
        cases[k] = enriched
    needed={o[k] for k in ("base_id","request_id") for o in observed}
    assert set(cases) <= needed
    return req, scores, observed, cases, needed


def run(args):
    req,scores,obs,prev,needed = inputs()
    groups=[[] for i in range(args.shards)]
    loads=[0.0]*args.shards
    for k in sorted(needed-prev.keys(),key=lambda k:(-scores[k]["tokens"],k)):
        b=min(range(len(groups)),key=lambda i:loads[i])
        groups[b].append(k)
        loads[b] += scores[k]["tokens"]**1.35
    keys=groups[args.index]
    os.environ.update(CUDA_VISIBLE_DEVICES=str(args.gpu), OMP_NUM_THREADS="2", TRANSFORMERS_OFFLINE="1", HF_HUB_OFFLINE="1")
    sys.path.insert(0,str(SOURCE))
    import torch
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    audits={}
    with (ROOT/f".cache/p2_gpu{args.gpu}.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        scorer = Scorer()
        for k in keys:
            bf=scorer.score(req[k])["amit"]
            assert bf == scores[k]["amit"]
            audits[k]=dict(bf16_repeat=bf,visible_inputs=visible_branch_digests(scorer,req[k]))
        scorer.model.backbone.float()
        torch.cuda.empty_cache()
        for k in keys:
            print(args.index,k,scores[k]["tokens"],flush=True)
            audits[k]["fp32"]=scorer.score(req[k])["amit"]
    out=OUT/"amit_shards"/f"fp32_{args.index}.json"
    metadata(out,audits)


def merge(args):
    _,scores,events,cases,needed=inputs()
    for ix in range(args.shards):
        add=json.loads((OUT/"amit_shards"/f"fp32_{ix}.json").read_text())
        assert not set(add).intersection(cases)
        cases.update(add)
    assert set(cases) == needed
    details=[]
    for e in events:
        left,right=cases[e["base_id"]],cases[e["request_id"]]
        assert left["visible_inputs"]["shared"] == right["visible_inputs"]["shared"]
        keep = right["bf16_repeat"]["logits"]
        assert all(left["visible_inputs"]["branches"][k]==right["visible_inputs"]["branches"][k] for k in keep)
        x,y=left["bf16_repeat"]["choice"],right["bf16_repeat"]["choice"]
        out=dict(**e)
        for name in ("bf16_repeat","fp32"):
            a,b=left[name],right[name]
            out[name]=dict(full=a["choice"],changed=b["choice"],full_ties=a["tied"],changed_ties=b["tied"],
                old_winner_minus_rival_before=a["logits"][x]-a["logits"][y],
                old_winner_minus_rival_after=b["logits"][x]-b["logits"][y],
                max_abs_survivor_drift=max(abs(a["logits"][k]-b["logits"][k]) for k in keep))
        details.append(out)
    metadata(OUT/"amit_fp32_all_observed_flips.json",dict(predictions_sha256=digest(OUT/"amit_predictions.jsonl"),
             exclusions="Only observed BF16 order flips and deletion flips with the original winner retained are replayed here.",
             script_sha256=digest(Path(__file__)), pairs=details, cases=cases))


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu",type=int,default=1)
    parser.add_argument("--index",type=int,default=0)
    parser.add_argument("--shards",type=int,default=6)
    parser.add_argument("--merge",action="store_true")
    args=parser.parse_args()
    (merge if args.merge else run)(args)
