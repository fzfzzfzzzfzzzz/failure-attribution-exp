"""Train frozen-backbone controls under one fixed seed and epoch schedule."""
import argparse,json,time
import numpy as np
import torch
from readout import create,METHODS,SEEDS
from features import HERE,OUT,DATA,sha,dump,Bank,inputs,SPLITS
BS=48
EPOCHS=10
LR={"pointer":3e-5,"reader":5e-4}

def loss_stats(z,gold):
    nll=z.logsumexp(1)-z.masked_fill(~gold,-torch.inf).logsumexp(1)
    correct=gold.gather(1,z.argmax(-1,keepdim=True)).sum()
    return nll,correct

def score(model,args,**kw):
    return model(*args,**kw).masked_fill(~args[-2],-torch.inf)

@torch.no_grad()
def predict(model,bank,**kw):
    model.eval()
    results=[]
    for ii,args,_ in bank.batches(BS):
        a=score(model,args,**kw).cpu().numpy()
        results.extend([x[:bank.k[i]].tolist() for x,i in zip(a,ii)])
    assert len(results)==bank.n and all(np.isfinite(x).all() for x in results)
    return results

def pointer_check(bank):
    model=create("pointer").to(bank.device)
    z=predict(model,bank)
    ref=[r["logits"]["tree"] for r in bank.rows]
    errors=[float(np.abs(np.subtract(a,b)).max()) for a,b in zip(z,ref)]
    same=sum(int(np.argmax(a)==np.argmax(b)) for a,b in zip(z,ref))
    print("Pointer recovery",bank.n,same,max(errors),flush=True)
    assert same>=bank.n-1 and max(errors)<.10
    return dict(n=bank.n,matched=same,max_delta=max(errors))

def smoke(device):
    bank=Bank(inputs(final=False),"dev",device)
    pointer_check(bank)
    ii,args,gold=next(bank.batches(12))
    for m in METHODS:
        torch.manual_seed(41)
        model=create(m).to(device)
        nll,_=loss_stats(score(model,args),gold)
        nll.mean().backward()
        assert nll.isfinite().all()
        assert all(p.grad is not None and p.grad.isfinite().all() for p in model.parameters())
        print(m,sum(p.numel() for p in model.parameters()),float(nll.mean().detach()))
    print("Smoke OK",flush=True)

def train_head(name,seed,train,dev,factory=create,objective=loss_stats):
    torch.manual_seed(seed)
    rng=np.random.default_rng(seed)
    model=factory(name).to(train.device)
    lr=LR["pointer" if name=="pointer" else "reader"]
    opt=torch.optim.AdamW(model.parameters(),lr=lr,weight_decay=.01)
    stats=[]
    for epoch in range(1,EPOCHS+1):
        metrics={}
        for split,bank in (("train",train),("dev",dev)):
            training=split=="train"
            model.train(training)
            running=torch.zeros(2,device=train.device)
            with torch.set_grad_enabled(training):
                for ii,args,gold in bank.batches(BS,rng if training else None):
                    if training: opt.zero_grad(set_to_none=True)
                    z=score(model,args)
                    nll,correct=objective(z,gold)
                    if training:
                        nll.mean().backward()
                        torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
                        opt.step()
                    running+=torch.stack((nll.detach().sum(),correct))
            loss,hits=running.tolist()
            assert np.isfinite(loss)
            metrics[split]={"loss":loss/bank.n,"hits":int(hits),"n":bank.n}
        stats.append(dict(epoch=epoch,**metrics))
    return model,dict(epochs=stats,parameters=sum(p.numel() for p in model.parameters()),lr=lr)

def execute(device):
    started=time.perf_counter()
    records=inputs()
    banks={s:Bank(records,s,device) for s in ("train",*SPLITS)}
    print("Verified", {s:b.n for s,b in banks.items()},flush=True)
    weights=OUT/"weights"
    weights.mkdir(parents=True,exist_ok=True)
    manifest=dict(seeds=SEEDS,epochs=EPOCHS,batch=BS,lr=LR,device=device,
            accelerator=torch.cuda.get_device_name() if device=="cuda" else "cpu",torch=str(torch.__version__),
            protocol_sha256=sha(DATA/"protocol.json"),
            scripts={p:sha(HERE/p) for p in ("train.py","readout.py","features.py","实验约定.md")},
            parts={p.name:sha(p) for p in DATA.glob("part??.jsonl")},
            pointer_parity=pointer_check(banks["dev"]),heads=list(METHODS))
    config=OUT/"config.json"
    if config.exists():
        assert json.loads(config.read_bytes())==json.loads(json.dumps(manifest))
    else: dump(config,manifest)
    rows={r["qid"]:dict(qid=r["qid"],split=s,order=r["order"],scores={m:[] for m in METHODS})
          for s in SPLITS for r in banks[s].rows}
    manifest["models"]={}
    for name in METHODS:
        for seed in SEEDS:
            key=f"{name}_{seed}"
            pt=weights/(key+".pt")
            info=weights/(key+".json")
            if info.exists():
                log=json.loads(info.read_bytes())
                assert log["sha256"]==sha(pt) and log["config"]==sha(config)
                model=create(name).to(device)
                model.load_state_dict(torch.load(pt,map_location=device,weights_only=True))
            else:
                model,log=train_head(name,seed,banks["train"],banks["dev"])
                torch.save(model.state_dict(),pt)
                log.update(sha256=sha(pt),config=sha(config))
                dump(info,log)
            manifest["models"][key]=log
            for s in SPLITS:
                for r,v in zip(banks[s].rows,predict(model,banks[s]),strict=True):
                    rows[r["qid"]]["scores"][name].append(v)
            print(key,log["parameters"],log["epochs"][-1],round(time.perf_counter()-started,2),flush=True)
    out=OUT/"predictions.jsonl"
    out.write_bytes(b"".join((json.dumps(r,allow_nan=False)+"\n").encode() for r in rows.values()))
    manifest.update(predictions_sha256=sha(out),seconds=time.perf_counter()-started)
    if device=="cuda": manifest["peak_mib"]=torch.cuda.max_memory_allocated()/2**20
    dump(OUT/"manifest.json",manifest)
    print("sealed",len(rows),manifest["predictions_sha256"],flush=True)

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--smoke",action="store_true")
    p.add_argument("--device",default="cuda" if torch.cuda.is_available() else "cpu")
    a=p.parse_args()
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    (smoke if a.smoke else execute)(a.device)
