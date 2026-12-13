"""Experiment H. Competing temporal assumptions over the same three-pass message reader."""
import json,time
import torch
import numpy as np
from torch.nn import functional as F
from features import HERE,DATA,sha,dump,lines,Bank,inputs,SPLITS
from readout import Reader,SEEDS
from train import train_head,predict,BS,EPOCHS,LR
HOUT=HERE/"timeline"
NAMES=("forward","reverse","direct_joint","forward_joint")

class Timeline(Reader):
    def __init__(self,name):
        super().__init__("trace3")
        assert name in NAMES
        self.name=name

    def forward(self,steps,opts,shared,context,valid,indices):
        # Compute the same original time axis for every candidate selection.
        axis=torch.arange(steps.shape[1],device=steps.device).expand_as(valid)
        u=super().forward(steps,None,None,context,valid,axis)
        if self.name.startswith("direct"):
            return u.gather(1,indices)
        a=u-2
        logs=F.logsigmoid(-a).masked_fill(~valid,0.)
        reverse=self.name.startswith("reverse")
        if reverse: logs=logs.flip(1)
        prior=F.pad(logs.cumsum(1)[:,:-1],(1,0))
        if reverse: prior=prior.flip(1)
        return (F.logsigmoid(a)+prior).gather(1,indices)

def strict_targets(train):
    path=HERE/"pro/train/labels.jsonl"
    assert sha(path)==json.loads((HERE/"pro/manifest.json").read_bytes())["partitions"]["train"]["labels_sha256"]
    gold={x["qid"]:set(x["strict_gold"]) for x in lines(path)}
    strict=torch.zeros_like(train.gold,device="cpu")
    for i,r in enumerate(train.rows):
        steps=gold[r["qid"]]
        assert steps and steps<=set(r["order"])
        strict[i,[r["order"].index(k) for k in steps]]=True
    strict=strict.to(train.device)
    assert (strict<=train.gold).all() and (strict!=train.gold).any()
    return strict

def train(device):
    t=time.perf_counter()
    rec=inputs()
    banks={s:Bank(rec,s,device) for s in ("train",*SPLITS)}
    tr=banks["train"]
    targets={"strict":strict_targets(tr),"official":tr.gold}
    weights=HOUT/"weights"
    weights.mkdir(parents=True,exist_ok=True)
    cfg=dict(seeds=SEEDS,heads=NAMES,epochs=EPOCHS,batch=BS,lr=LR["reader"],device=device,
        accelerator=torch.cuda.get_device_name() if device=="cuda" else "cpu",torch=str(torch.__version__),
        protocol=sha(DATA/"protocol.json"),parts={p.name:sha(p) for p in DATA.glob("part??.jsonl")},
        scripts={p:sha(HERE/p) for p in ("train.py","readout.py","features.py","timeline.py","实验H约定.md")})
    conf=HOUT/"config.json"
    if conf.exists(): assert json.loads(conf.read_bytes())==json.loads(json.dumps(cfg))
    else: dump(conf,cfg)
    cfg["models"]={}
    out={x["qid"]:dict(qid=x["qid"],split=s,order=x["order"],scores={m:[] for m in NAMES})
         for s in SPLITS for x in banks[s].rows}
    for m in NAMES:
        tr.gold=targets["strict" if m.endswith("_joint") else "official"]
        for seed in SEEDS:
            name=f"{m}_{seed}"
            pt=weights/(name+".pt")
            audit=weights/(name+".json")
            if audit.exists():
                info=json.loads(audit.read_bytes())
                assert info["config"]==sha(conf) and sha(pt)==info["sha256"]
                model=Timeline(m).to(device)
                model.load_state_dict(torch.load(pt,map_location=device,weights_only=True))
            else:
                model,info=train_head(m,seed,tr,banks["dev"],factory=Timeline)
                torch.save(model.state_dict(),pt)
                info.update(sha256=sha(pt),config=sha(conf))
                dump(audit,info)
            cfg["models"][name]=info
            assert info["parameters"]==398209
            print(name,info["epochs"][-1],round(time.perf_counter()-t,2),flush=True)
            for s in SPLITS:
                for r,p in zip(banks[s].rows,predict(model,banks[s]),strict=True):
                    out[r["qid"]]["scores"][m].append(p)
    f=HOUT/"predictions.jsonl"
    f.write_bytes(b"".join((json.dumps(x,allow_nan=False)+"\n").encode() for x in out.values()))
    cfg.update(predictions_sha256=sha(f),seconds=time.perf_counter()-t)
    if device=="cuda": cfg["peak_mib"]=torch.cuda.max_memory_allocated()/2**20
    dump(HOUT/"manifest.json",cfg)
    print("sealed",len(out),cfg["predictions_sha256"],flush=True)

if __name__=="__main__":
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    train("cuda" if torch.cuda.is_available() else "cpu")
