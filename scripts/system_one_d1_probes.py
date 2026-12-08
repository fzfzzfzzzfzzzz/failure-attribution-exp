"""Train independent state probes on frozen KEV features and apply them without labels."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import re
import sys
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


LAYERS = (0, 8, 16, 24, 32)
SLOTS = (1, 4, 7, 8)
TARGETS = ("early_op1", "middle_op4", "late_op7", "final_op8")
SEED = 20261202
EPOCHS = 20
BATCH = 128
WIDTH = 32
DIM = 2560
LEX = re.compile(r"[A-Za-z_]+|\d+|[^\w\s]")


def lines(path):
    return [json.loads(l) for l in path.read_bytes().splitlines() if l.strip()]


def digest(path):
    h=hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda:f.read(4<<20),b""):
            h.update(block)
    return h.hexdigest()


def dumps(data):
    return json.dumps(data,ensure_ascii=False,allow_nan=False,indent=2)+"\n"


def feature_names():
    return ([(p,l) for p in ("operation","decision","option_mean") for l in LAYERS]
            + [("surface_prefix",None),("surface_full",None)])


def sparse_surface(row, whole):
    # No interpreter, dependency traversal, execution values, qid, gold, or depth metadata.
    ops = row["operation_lines"]
    assert len(ops) == 9
    words = [LEX.findall(s) for s in ops]
    x = torch.zeros(len(SLOTS),DIM)
    def add(terms,j):
        for term in terms:
            key = int.from_bytes(hashlib.blake2b(term.encode(),digest_size=8).digest(),"big")
            x[j,key%DIM] += 1. if key>>63 else -1.
    for j,slot in enumerate(SLOTS):
        upto = len(ops) if whole else slot+1
        for i in range(upto):
            add((f"line{i}|{k}|{t}" for k,t in enumerate(words[i])),j)
        add((f"focus|{k}|{t}" for k,t in enumerate(words[slot])),j)
        if whole:
            add((f"choice|{k}|{option['text']}" for k,option in enumerate(row["candidates"])),j)
    return x


def load_split(data,cache,split):
    public_path=data/(split+".jsonl")
    public={(r["dataset"],r["qid"]):r for r in lines(public_path)}
    path=cache/split
    if not (path/"complete.json").is_file():
        raise ValueError(f"Feature cache incomplete: {split}")
    records={}
    file_hashes={}
    for file in sorted(path.glob("*.pt")):
        file_hashes[file.name]=digest(file)
        for r in torch.load(file,map_location="cpu",weights_only=True):
            key=(r["dataset"],r["qid"])
            assert key not in records and key in public
            p=public[key]
            assert list(r["layers"])==list(LAYERS) and r["memory"].shape==(5,9,DIM)
            assert list(r["order"])==[c["id"] for c in p["candidates"]]
            assert list(r["memory_lines"])==list(p["operation_lines"])
            meta=dict(dataset=key[0],qid=key[1],base_id=p["base_id"],split=p["split"],
                      variant=p.get("variant","original"),depth=p.get("depth"),order=r["order"],
                      native_logits=r["native_logits"].float().tolist(),
                      native_prediction=r["order"][int(r["native_logits"].argmax())])
            records[key]=(meta,r["memory"][:,SLOTS,:].to(torch.bfloat16).clone(),
                          r["decision"].to(torch.bfloat16).clone(),r["candidates"].float().mean(1).to(torch.bfloat16),
                          sparse_surface(p,False).to(torch.bfloat16),sparse_surface(p,True).to(torch.bfloat16))
    assert set(records)==set(public)
    vals=[records[key] for key in public]
    meta=[r[0] for r in vals]
    features={k:torch.stack([r[n] for r in vals]) for n,k in enumerate(
        ("operation","decision","option_mean","surface_prefix","surface_full"),1)}
    return meta,features,dict(public_sha256=digest(public_path),features=file_hashes,
                              cache_complete_sha256=digest(path/"complete.json"),n=len(vals))


def select(features,location,layer,device):
    x=features[location]
    if layer is not None:
        x=x[:,LAYERS.index(layer)]
    if x.ndim==2:
        x=x[:,None,:].expand(-1,len(SLOTS),-1)
    return x.to(device=device,dtype=torch.float32)


class Probe(nn.Module):
    """Each of four targets has a separate classifier and receives only its assigned location."""
    def __init__(self,architecture):
        super().__init__()
        h=10 if architecture=="linear" else WIDTH
        self.w=nn.Parameter(torch.empty(4,DIM,h).uniform_(-1/math.sqrt(DIM),1/math.sqrt(DIM)))
        self.b=nn.Parameter(torch.zeros(4,h))
        if architecture=="mlp":
            self.v=nn.Parameter(torch.empty(4,h,10).uniform_(-1/math.sqrt(h),1/math.sqrt(h)))
            self.c=nn.Parameter(torch.zeros(4,10))

    def forward(self,x):
        z=torch.bmm(x.transpose(0,1),self.w)+self.b[:,None,:]
        if hasattr(self,"v"):
            z=torch.bmm(F.gelu(z),self.v)+self.c[:,None,:]
        return z.transpose(0,1)


def make_configs():
    configs=[]
    for location,layer in feature_names():
        for architecture in ("linear","mlp"):
            for supervision in ("true","shuffled"):
                name="_".join(map(str,(location,layer,architecture,supervision)))
                configs.append(dict(name=name,location=location,layer=layer,architecture=architecture,
                                    supervision=supervision))
    return configs


def train(args):
    train_meta,features,data_meta=load_split(args.data,args.cache,"train")
    labels_path=args.data/"labels/train.jsonl"
    labels={(r["dataset"],r["qid"]):r for r in lines(labels_path)}
    table=[]
    for r in train_meta:
        label=labels[r["dataset"],r["qid"]]
        assert label["state_op_indices"]==list(SLOTS[:-1])
        table.append([*label["state_values"],label["final_value"]])
    y=torch.tensor(table,device=args.device,dtype=torch.long)
    assert y.shape==(len(train_meta),4) and y.min()>=0 and y.max()<10 and len(labels)==len(table)
    perm_rng=np.random.default_rng(SEED)
    shuffled=torch.stack([y[perm_rng.permutation(len(y)),j] for j in range(4)],dim=1)
    cfgs=make_configs()
    args.out.mkdir(exist_ok=True,parents=True)
    (args.out/"models").mkdir(exist_ok=True)
    spec=dict(seed=SEED,epochs=EPOCHS,batch_size=BATCH,lr=.001,weight_decay=.05,mlp_width=WIDTH,
              training_data=data_meta,training_labels_sha256=digest(labels_path),
              script_sha256=digest(Path(__file__)),layers=LAYERS,slots=SLOTS,targets=TARGETS,
              configs=cfgs,shuffle="permute each target column independently once on train only",
              norm="per-target train mean vector and single root mean square over samples and dimensions",
              optimizer="AdamW",torch=str(torch.__version__),device_name=torch.cuda.get_device_name() if args.device=="cuda" else "CPU")
    plan=args.out/"fit_protocol.json"
    if plan.exists():
        if json.loads(plan.read_bytes())!=json.loads(dumps(spec)):
            raise ValueError("Fit configuration changed; use a new output directory")
    else:
        plan.write_text(dumps(spec),encoding="utf8")
    start=time.perf_counter()
    log=[]
    for location,layer in feature_names():
        x=select(features,location,layer,args.device)
        mu=x.mean(0)
        scale=(x-mu).square().mean((0,2)).sqrt().clamp_min(1e-4).reshape(4,1)
        x=(x-mu)/scale
        for cfg in [c for c in cfgs if c["location"]==location and c["layer"]==layer]:
            dest=args.out/"models"/(cfg["name"]+".pt")
            if dest.exists():
                log.append(torch.load(dest,map_location="cpu",weights_only=True)["training"])
                continue
            torch.manual_seed(SEED)
            m=Probe(cfg["architecture"]).to(args.device)
            opt=torch.optim.AdamW(m.parameters(),lr=.001,weight_decay=.05)
            target=y if cfg["supervision"]=="true" else shuffled
            gen=torch.Generator().manual_seed(SEED+1)
            with torch.no_grad():
                initial=F.cross_entropy(m(x).reshape(-1,10),target.reshape(-1)).item()
            for _ in range(EPOCHS):
                for idx in torch.randperm(len(y),generator=gen).split(BATCH):
                    logits=m(x[idx])
                    loss=F.cross_entropy(logits.reshape(-1,10),target[idx].reshape(-1))
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    opt.step()
            with torch.no_grad():
                z=m(x)
                audit=dict(**cfg,parameters=sum(p.numel() for p in m.parameters()),
                           initial_nll=initial,final_nll=F.cross_entropy(z.reshape(-1,10),target.reshape(-1)).item(),
                           train_exact=(z.argmax(-1)==target).float().mean(0).tolist())
            temp=dest.with_suffix(".tmp")
            torch.save(dict(weights={k:v.detach().cpu() for k,v in m.state_dict().items()},
                            mu=mu.cpu(),scale=scale.cpu(),training=audit),temp)
            os.replace(temp,dest)
            log.append(audit)
        print(location,layer,"training",round(time.perf_counter()-start,2),flush=True)
    (args.out/"training.json").write_text(dumps(log),encoding="utf8")


@torch.inference_mode()
def predict(args):
    cfgs=make_configs()
    protocol=json.loads((args.out/"fit_protocol.json").read_bytes())
    assert protocol["script_sha256"]==digest(Path(__file__)) and protocol["configs"]==cfgs
    dest=args.out/"predictions"
    dest.mkdir(exist_ok=True)
    for split in args.splits:
        rows,features,meta=load_split(args.data,args.cache,split)
        z=np.empty((len(rows),len(cfgs),4,10),dtype=np.float32)
        current=None
        for i,cfg in enumerate(cfgs):
            key=cfg["location"],cfg["layer"]
            if current!=key:
                x=select(features,*key,args.device)
                current=key
            ck=torch.load(args.out/"models"/(cfg["name"]+".pt"),map_location=args.device,weights_only=True)
            model=Probe(cfg["architecture"]).to(args.device).eval()
            model.load_state_dict(ck["weights"])
            z[:,i]=model((x-ck["mu"])/ck["scale"]).cpu().numpy()
        assert np.isfinite(z).all()
        pred_file=dest/(split+".npz")
        np.savez_compressed(pred_file,logits=z)
        for row,answers in zip(rows,z.argmax(-1)):
            row["predicted_values"]=answers.tolist()
        (dest/(split+".jsonl")).write_text("".join(json.dumps(r,ensure_ascii=False,allow_nan=False)+"\n" for r in rows),encoding="utf8")
        meta.update(logits_sha256=digest(pred_file),labels_read=False,n_models=len(cfgs),targets=TARGETS)
        (dest/(split+".audit.json")).write_text(dumps(meta),encoding="utf8")
        print(split,len(rows),len(cfgs),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=("train","predict"))
    for name in ("data","cache","out"):
        p.add_argument("--"+name,type=Path,required=True)
    p.add_argument("--device",choices=("cuda","cpu"),default="cuda")
    p.add_argument("--splits",nargs="+",default=["dev"])
    a=p.parse_args()
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    (train if a.action=="train" else predict)(a)
