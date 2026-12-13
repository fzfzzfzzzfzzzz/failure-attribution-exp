"""Step identification with release-native decision heads. No images, answers or error labels in model input."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE / "results/pruning_abcd_20261213/C"
ARCHIVE = HERE / "results/kev_scale_stability_20261203"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def rows(path):
    with path.open(encoding="utf-8-sig") as f:
        return [json.loads(line) for line in f if line.strip()]


def write(path, x):
    path.write_text(json.dumps(x, indent=2, ensure_ascii=False, allow_nan=False)+"\n",encoding="utf-8")


def prepare():
    manifest = json.loads((ARCHIVE/"manifest.json").read_bytes())
    for name in ("questions","labels"):
        assert sha(ARCHIVE/(name+".jsonl")) == manifest[name+"_sha256"]
    labels = {r["qid"]:r["gold"] for r in rows(ARCHIVE/"labels.jsonl") if r["dataset"]=="Who&When"}
    out = []
    for r in rows(ARCHIVE/"questions.jsonl"):
        if r["dataset"]!="Who&When":
            continue
        q = r["qid"]
        gold, = labels[q]
        opts = {item["id"]:item["text"] for item in r["candidates"]}
        s = list(opts)
        # The predetermined ring is independent of the architecture and predictions.
        single = next(v["order"] for v in r["views"] if v["arm"]=="single" and gold in v["order"])
        assert gold in single and 4<=len(s)<=20 and len(single)==len(s)-1
        assert [i for i in s if i in single] == single
        out.append(dict(qid=q,group=r["group"],state=r["evidence"],instruction=r["instruction"],
                        options={i:i+" | "+v for i,v in opts.items()},
                        views=dict(original=s,reverse=s[::-1],single=single)))
    assert len(out)==len(labels)==134 and len({r["group"] for r in out})==124
    ROOT.mkdir(parents=True,exist_ok=True)
    inputs = ROOT/"inputs.jsonl"
    content="".join(json.dumps(x,ensure_ascii=False)+"\n" for x in out).encode()
    if inputs.exists():
        assert inputs.read_bytes()==content
    else:
        inputs.write_bytes(content)
    write(ROOT/"protocol.json",dict(date="2026-12-13",source="kev_scale_stability_20261203",
          questions_sha256=manifest["questions_sha256"],labels_sha256=manifest["labels_sha256"],
          inputs_sha256=sha(inputs),models=["jeva-4b","clef-flash","sansi-2.6b"],
          population="All 134 original Who&When traces, 124 groups. Report common non-truncated intersection only.",
          arms="Original, reverse, first precommitted single on the published hash ring retaining gold. One each per trace.",
          inputs="Identical evidence, instruction, step IDs and action snippets, no relabeling of step names. "
                 "Each release formats the choices natively. SanSi uses loop 8. Reject truncation or invalid distributions.",
          metrics="Accuracy and transitions per trace. For deletion report switch given original winner survives, "
                  "plus common survivor intersection. Distinguish A->C from B->C. Ties use official first-max.",
          reference="Archived Kev-4B, same menus and public text, native original step IDs as keys, not repeated in text.",
          runner_sha256=sha(Path(__file__))))
    print(len(out),sha(inputs))


def run(a):
    import torch
    import platform
    import transformers
    from system_one_math_models import load_adapter,RELEASES
    items=rows(a.inputs)
    assert len(items)==134
    cfg=dict(model=a.model,revision=RELEASES[a.model][1],device=a.device,
             gpu=torch.cuda.get_device_name() if a.device.startswith("cuda") else None,
             torch=torch.__version__,transformers=transformers.__version__,host=platform.node(),
             shard=a.shard, shards=a.shards, inputs_sha256=sha(a.inputs),runner_sha256=sha(Path(__file__)),
             adapter_sha256=sha(Path(__file__).with_name("system_one_math_models.py")),
             model_dir=str(a.weights),backbone=str(a.backbone),loops=8 if a.model.startswith("sansi") else None)
    assert cfg['inputs_sha256']==json.loads(a.inputs.with_name('protocol.json').read_bytes())['inputs_sha256']
    torch.manual_seed(20261213)
    a.out.mkdir(parents=True,exist_ok=True)
    setup=a.out/"setup.json"
    if setup.exists():
        assert json.loads(setup.read_bytes())==cfg
    else:
        write(setup,cfg)
    print(cfg,flush=True)
    adapter=load_adapter(a.model,a.device,model_dir=a.weights,backbone_dir=a.backbone)
    pred=a.out/"predictions.jsonl"
    done={(r["qid"],r["arm"]):r for r in rows(pred)} if pred.exists() else {}
    planned=sorted(items,key=lambda r:(len(r["state"]),r["qid"]))[a.shard::a.shards]
    sync = torch.cuda.synchronize if a.device.startswith("cuda") else lambda:None
    print("Ready",len(planned),len(done),flush=True)
    with pred.open("a",encoding="utf-8") as f:
        for idx,r in enumerate(planned):
            for arm,ids in r["views"].items():
                k=r["qid"],arm
                if k in done:
                    assert done[k]["order"]==ids
                    continue
                t0=time.perf_counter()
                with torch.inference_mode():
                    p=adapter.predict(r["state"],r["instruction"],[r["options"][i] for i in ids],loops=cfg["loops"])
                sync()
                sec=time.perf_counter()-t0
                assert p["output_tokens"]==0 and len(p["probabilities"])==len(ids)
                assert p["probabilities"][p["choice_index"]]==max(p["probabilities"])
                row=dict(qid=k[0],arm=arm,model=a.model,order=ids,choice=ids[p["choice_index"]],
                         elapsed_sec=sec,**p)
                f.write(json.dumps(row,ensure_ascii=False,allow_nan=False)+"\n")
                f.flush()
                done[k]=row
                if idx<2 or len(done)%15==0:
                    print(len(done),k,round(sec,3),p["input_tokens"],flush=True)
                if a.limit and len(done)>=a.limit:
                    return
    assert len(done)==len(planned)*3==len(rows(pred))
    write(a.out/"complete.json",dict(rows=len(done),setup_sha256=sha(setup),predictions_sha256=sha(pred)))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument('action',choices=['prepare','run'])
    p.add_argument('--inputs',type=Path,default=ROOT/"inputs.jsonl")
    p.add_argument('--out',type=Path)
    p.add_argument('--model')
    p.add_argument('--device',default='cuda:0')
    p.add_argument('--weights',type=Path)
    p.add_argument('--backbone')
    p.add_argument('--shard',type=int,default=0)
    p.add_argument('--shards',type=int,default=1)
    p.add_argument('--limit',type=int,default=0)
    args=p.parse_args()
    if args.action=="prepare":
        prepare()
    else:
        run(args)
