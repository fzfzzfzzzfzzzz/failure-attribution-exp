"""Post-hoc independent pointer and train-only familiarity gate. Seal before extra scoring."""
import json,time
from pathlib import Path
from unittest.mock import patch
import numpy as np
import torch
from torch.nn import functional as F
import features
from features import HERE,OUT,DATA,SPLITS,sha,dump,lines,inputs,Bank
from readout import Pointer,create,METHODS,SEEDS
from timeline import Timeline,NAMES,HOUT
from train import train_head,predict

EX=HERE/"extra"
RD=HERE/"routing"

class IndependentPointer(Pointer):
    def forward(self,steps,opts,shared,context,valid,indices,**kw):
        return super().forward(steps,opts,context,context,valid,indices)

def extra_bank(device):
    spec=json.loads((EX/"protocol.json").read_bytes())
    assert spec["parent"]==sha(DATA/"protocol.json")
    assert spec["inputs"]==sha(EX/"inputs.jsonl") and spec["extract"]==sha(EX/"extract_long.py")
    xs=lines(EX/"inputs.jsonl")
    rr=[]
    for i in range(3):
        log=EX/f"part{i:02}.jsonl"
        seal=json.loads(log.with_suffix(".json").read_bytes())
        ident=seal["identity"]
        assert ident["index"]==i and ident["shards"]==3 and ident["protocol"]==sha(EX/"protocol.json")
        assert all(ident["meta"][k]==v for k,v in spec["checkpoint"].items())
        assert seal["sha256"]==sha(log) and seal["rows"]==ident["n"]==6
        for j,(r,x) in enumerate(zip(lines(log),xs[i::3],strict=True)):
            assert x["qid"]==r["qid"] and list(x["menu"])==r["order"]==sorted(x["menu"])
            assert r["file"]==f"{j:05}.npy" and x["split"]==r["split"]=="extra"
            r["key"]=f"hidden{i:02}/"+r["file"]
            rr.append(r)
    assert len(rr)==len(set(r["qid"] for r in rr))==18
    with patch.object(features,"DATA",EX):
        return Bank({"extra":sorted(rr,key=lambda x:x["qid"])},"extra",device)

def recover(m,seed,device,independent=False):
    path=HOUT if m in NAMES else OUT
    key=f"{m}_{seed}"
    model=IndependentPointer() if independent else (create(m) if m in METHODS else Timeline(m))
    weights=path/"weights"/(key+".pt")
    assert sha(weights)==json.loads((path/"manifest.json").read_bytes())["models"][key]["sha256"]
    model.load_state_dict(torch.load(weights,map_location="cpu",weights_only=True))
    return model.to(device).eval()

def signature(bank):
    # The time axis is fixed before any selector. Do not pool candidate branches.
    step=bank.x[:,:bank.valid.shape[1]].cpu()
    return F.normalize(F.normalize(step,dim=-1).sum(dim=1),dim=-1)

def threshold(train):
    x=signature(train)
    y={r["qid"]:r["group"] for r in lines(HERE/"pro/train/labels.jsonl")}
    names=np.array([y[r["qid"]] for r in train.rows])
    mask=torch.from_numpy(names[:,None]==names[None,:])
    d=(1-(x@x.T)).masked_fill(mask,torch.inf).amin(1)
    assert d.isfinite().all()
    return x,d,float(np.quantile(d.numpy().astype(float),.95))

def execute(device):
    t=time.perf_counter()
    torch.set_num_threads(3)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    records=inputs()
    train=Bank(records,"train",device)
    panels={s:Bank(records,s,device) for s in SPLITS}
    panels["extra"]=extra_bank(device)
    x,calib,limit=threshold(train)
    path=RD/"weights"
    path.mkdir(parents=True,exist_ok=True)
    cfg=dict(sha256={p:sha(HERE/p) for p in ("train.py","features.py","readout.py","route.py","实验I约定.md",
              "learned/manifest.json","timeline/manifest.json","extra/protocol.json","frozen/protocol.json")},
              device=device,seeds=SEEDS,threshold=limit,calibration=calib.tolist())
    conf=RD/"config.json"
    if conf.exists(): assert json.loads(conf.read_bytes())==json.loads(json.dumps(cfg))
    else: dump(conf,cfg)
    torch.save(x,path/"memory.pt")
    cfg.update(memory_sha256=sha(path/"memory.pt"),models={})
    rows={}
    for split,bank in panels.items():
        d=(1-signature(bank)@x.T).amin(1)
        print(split,"pointer",int((d>limit).sum()),"/",bank.n,flush=True)
        for r,v in zip(bank.rows,d.tolist(),strict=True):
            rows[r["qid"]]=dict(qid=r["qid"],split=split,order=r["order"],distance=v,
                 use_pointer=bool(v>limit),scores=dict(context_swap=[],isolated=[]))
    for directory in (OUT,HOUT):
        f=directory/"predictions.jsonl"
        assert sha(f)==json.loads((directory/"manifest.json").read_bytes())["predictions_sha256"]
        for r in lines(f):
            y=rows[r["qid"]]
            assert y["split"]==r["split"] and y["order"]==r["order"]
            y["scores"].update(r["scores"])
    for seed in SEEDS:
        key=f"isolated_{seed}"
        pt=path/(key+".pt")
        log=path/(key+".json")
        if log.exists():
            info=json.loads(log.read_bytes())
            assert info["config"]==sha(conf) and info["sha256"]==sha(pt)
            model=IndependentPointer()
            model.load_state_dict(torch.load(pt,map_location="cpu",weights_only=True))
            model.to(device)
        else:
            model,info=train_head("pointer",seed,train,panels["dev"],factory=lambda _:IndependentPointer())
            torch.save(model.state_dict(),pt)
            info.update(config=sha(conf),sha256=sha(pt))
            dump(log,info)
        cfg["models"][key]=info
        print(key,info["epochs"][-1],flush=True)
        old=recover("pointer",seed,device,True)
        for m,reader in (("context_swap",old),("isolated",model)):
            for s,b in panels.items():
                for r,v in zip(b.rows,predict(reader,b),strict=True):
                    rows[r["qid"]]["scores"][m].append(v)
        for m in (*METHODS,*NAMES):
            reader=recover(m,seed,device)
            for r,v in zip(panels["extra"].rows,predict(reader,panels["extra"]),strict=True):
                rows[r["qid"]]["scores"].setdefault(m,[]).append(v)
    for r in rows.values():
        z=r["scores"]
        for name,a,b in [("gate3","isolated","ind3"),("gate1","isolated","ind1"),
                          ("gate_shared","pointer","shared3")]:
            z[name]=z[a] if r["use_pointer"] else z[b]
        values=np.asarray(list(z.values()))
        assert values.shape==(18,3,len(r["order"])) and np.isfinite(values).all()
    pred=RD/"predictions.jsonl"
    pred.write_bytes(b"".join((json.dumps(x,allow_nan=False)+"\n").encode() for x in rows.values()))
    cfg.update(predictions_sha256=sha(pred),seconds=time.perf_counter()-t,rows=len(rows))
    dump(RD/"manifest.json",cfg)
    print("sealed",len(rows),limit,cfg["predictions_sha256"],flush=True)

if __name__=="__main__": execute("cuda" if torch.cuda.is_available() else "cpu")
