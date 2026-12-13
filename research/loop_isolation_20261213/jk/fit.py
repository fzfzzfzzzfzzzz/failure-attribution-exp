"""J/K head training on cached Pro train vectors. No evaluation labels are read."""
import hashlib,json,time
from methods import JK,HEADS,K,SHARED,RANK,RANK_SCALE,make,objective,get_pairs
from features import inputs,Bank,HERE,DATA,sha,dump
from train import EPOCHS,BS,LR,score,predict
from readout import SEEDS
from route import IndependentPointer
import torch
import numpy as np

WEIGHTS=JK/"weights"
def setup():
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False

def write_rows(path,items):
    path.write_bytes(b"".join((json.dumps(x,allow_nan=False)+"\n").encode() for x in items))
    return sha(path)

def fit_one(name,seed,train,dev,pairs,selection=None):
    torch.manual_seed(seed)
    rng=np.random.default_rng(seed)
    net=make(name).to(train.device)
    if name in K:
        adjust=[p for k,p in net.named_parameters() if not k.startswith("base.")]
        params=[dict(params=net.base.parameters(),lr=LR["pointer"]),
                dict(params=adjust,lr=LR["reader"])]
    else:
        params=net.parameters()
    opt=torch.optim.AdamW(params,lr=LR["pointer"],weight_decay=.01)
    weights=pairs.get(RANK[name])
    history=[]
    for epoch in range(1,EPOCHS+1):
        net.train()
        agg=torch.zeros(3,device=train.device)
        ix=rng.permutation(train.n if selection is None else selection)
        for start in range(0,len(ix),BS):
            ii=ix[start:start+BS]
            args,gold=train.batch(ii)
            w=None
            if weights is not None:
                l=gold.shape[1]
                w=weights.index_select(0,torch.as_tensor(ii,device=train.device))[:,:l,:l]
            opt.zero_grad(set_to_none=True)
            z=score(net,args)
            loss,hits,rank=objective(z,gold,args[-2],w)
            loss.mean().backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),1.)
            opt.step()
            agg+=torch.stack((loss.detach().sum(),hits,rank.detach().sum()))
        avg,correct,penalty=agg.tolist()
        assert np.isfinite(avg) and np.isfinite(penalty)
        info=dict(epoch=epoch,train=dict(n=len(ix),hits=int(correct),
                   loss=avg/len(ix),ranking=penalty/len(ix)))
        net.eval()
        if dev is not None:
            metrics=torch.zeros(2,device=train.device)
            with torch.no_grad():
                for ii,args,gold in dev.batches(BS):
                    z=score(net,args)
                    loss,hits,_=objective(z,gold,args[-2])
                    metrics+=torch.stack((loss.sum(),hits))
            a,b=metrics.tolist()
            assert np.isfinite(a)
            info["dev"]=dict(n=dev.n,hits=int(b),loss=a/dev.n)
        history.append(info)
    return net,dict(parameters=sum(p.numel() for p in net.parameters()),objective=RANK[name],epochs=history)

def restore(name,seed,device,info):
    pt=WEIGHTS/f"{name}_{seed}.pt"
    assert sha(pt)==info["sha256"] and info["config"]==sha(JK/"config.json")
    net=make(name)
    net.load_state_dict(torch.load(pt,weights_only=True,map_location="cpu"))
    return net.to(device).eval()

def run(device):
    t=time.perf_counter()
    records=inputs()
    tr=Bank(records,"train",device)
    dev=Bank(records,"dev",device)
    assert tr.n==1068 and dev.n==134
    WEIGHTS.mkdir(exist_ok=True)
    miner=IndependentPointer().to(device)
    frozen=predict(miner,tr)
    dev_z=predict(miner,dev)
    dev_hash=write_rows(JK/"dev_miner.jsonl",[dict(qid=r["qid"],order=r["order"],logits=z)
              for r,z in zip(dev.rows,dev_z,strict=True)])
    cfg=dict(heads=HEADS,seeds=SEEDS,batch=BS,epochs=EPOCHS,lr=LR,rank_scale=RANK_SCALE,
          device=device,accelerator=torch.cuda.get_device_name() if device=="cuda" else "cpu",
          torch=str(torch.__version__),numpy=np.__version__,data=sha(DATA/"protocol.json"),
          train_sha256=sha(HERE/"pro/train/labels.jsonl"),dev_miner_sha256=dev_hash,
          scripts={p:sha(JK/p) for p in ("methods.py","fit.py","试验约定.md","test_methods.py",
              "../features.py","../readout.py","../route.py","../train.py")},
          part_shas={f.name:sha(f) for f in DATA.glob("part??.jsonl")})
    path=JK/"config.json"
    if path.exists(): assert json.loads(path.read_bytes())==json.loads(json.dumps(cfg))
    else: dump(path,cfg)
    cfg.update(models={},mining={})
    for seed in SEEDS:
        pairs,stats=get_pairs(frozen,tr,seed)
        for m,p in pairs.items():
            stats[m+"_sha256"]=hashlib.sha256(p.cpu().numpy().tobytes()).hexdigest()
        cfg["mining"][seed]=stats
        print("mining",seed,stats,flush=True)
        for name in HEADS:
            key=f"{name}_{seed}"
            log=WEIGHTS/(key+".json")
            pt=WEIGHTS/(key+".pt")
            if log.exists():
                info=json.loads(log.read_bytes())
                net=restore(name,seed,device,info)
            else:
                net,info=fit_one(name,seed,tr,dev,pairs)
                torch.save(net.state_dict(),pt)
                info.update(config=sha(path),sha256=sha(pt))
                dump(log,info)
            cfg["models"][key]=info
            print(key,info["parameters"],info["epochs"][-1],round(time.perf_counter()-t,2),flush=True)
        dump(JK/"partial.json",cfg)
    assert len(cfg["models"])==len(HEADS)*3
    cfg.update(seconds=time.perf_counter()-t)
    if device=="cuda": cfg["peak_mib"]=torch.cuda.max_memory_allocated()/2**20
    dump(JK/"trained.json",cfg)
    print("sealed",len(cfg["models"]),sha(JK/"trained.json"),flush=True)

if __name__=="__main__":
    setup()
    run("cuda" if torch.cuda.is_available() else "cpu")
