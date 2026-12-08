"""Train and validate the frozen-encoder D2/D3 factorial and export blind predictions."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time


METHODS={
    "M1":(1,True,0.), "M2":(1,True,.5), "M3":(2,True,0.),
    "M4":(2,True,.5), "M5":(2,False,.5)
}
SEEDS=(101,211,307)
BATCH=64
SYNTH_EPOCHS=16
ADAPT_EPOCHS=4


def read_jsonl(p):
    return [json.loads(s) for s in p.read_bytes().splitlines() if s]


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def save(path,obj):
    value=json.dumps(obj,ensure_ascii=False,allow_nan=False,indent=2)+"\n"
    if path.exists():
        if path.read_text(encoding="utf-8")!=value:
            raise ValueError(f"Existing artifact differs: {path}")
    else:
        path.parent.mkdir(parents=True,exist_ok=True)
        with path.open("x",encoding="utf-8") as f:
            f.write(value)


def atomic_save(path,obj):
    import torch

    if path.exists():
        raise FileExistsError(path)
    tmp=path.with_name(path.name+".pending")
    with tmp.open("xb") as f:
        torch.save(obj,f)
    tmp.replace(path)


def key(x):
    return x["dataset"],x["qid"]


def load_features(cache,public,split):
    import torch

    shard_dir=cache/split
    if not (shard_dir/"complete.json").is_file():
        raise FileNotFoundError(f"Feature split incomplete: {shard_dir}")
    pub=read_jsonl(public/(split+".jsonl"))
    raw={}
    for path in sorted(shard_dir.glob("*.pt")):
        for r in torch.load(path,map_location="cpu",weights_only=True):
            k=key(r)
            if k in raw or (set(r)&{"gold","state_values","final_value","answerKey"}):
                raise ValueError("Duplicate or labeled public feature record")
            if list(r["layers"])!=[0,8,16,24,32]:
                raise ValueError("Wrong hidden layer")
            raw[k]=dict(decision=r["decision"][-1].clone().to(torch.bfloat16),
                        options=r["candidates"][-1].clone().to(torch.bfloat16),
                        memory=r["memory"][-1].clone().to(torch.bfloat16),
                        native=torch.as_tensor(r["native_logits"]).float().clone(), order=list(r["order"]),
                        tokens=int(r["tokens"]))
    if len(raw)!=len(pub) or set(raw)!={key(r) for r in pub}:
        raise ValueError(f"Feature rows do not cover {split}")
    result=[]
    for r in pub:
        item=raw[key(r)]
        order=[c["id"] for c in r["candidates"]]
        if (not item["memory"].shape[0] or order!=item["order"] or len(order)!=len(item["native"])
                or tuple(item["decision"].shape)!=(2560,) or len(item["options"])!=len(order)):
            raise ValueError("Bad candidate or memory alignment")
        result.append(dict(**item,**{k:r.get(k) for k in ("dataset","qid","split","variant","base_id","depth")}))
    return result


class Corpus:
    def __init__(self,rows,device,labels=None):
        import torch
        from torch.nn.utils.rnn import pad_sequence

        self.rows=rows
        self.device=device
        memory=pad_sequence([r["memory"] for r in rows],batch_first=True)
        opts=pad_sequence([r["options"] for r in rows],batch_first=True)
        self.values={"memory":memory,"options":opts,"decision":torch.stack([r["decision"] for r in rows]),
            "native_logits":pad_sequence([r["native"] for r in rows],batch_first=True,padding_value=float("-inf")),
            "memory_mask":torch.arange(memory.size(1))[None,:]<torch.tensor([len(r["memory"]) for r in rows])[:,None],
            "option_mask":torch.arange(opts.size(1))[None,:]<torch.tensor([len(r["options"]) for r in rows])[:,None]}
        self.values={k:v.to(device) for k,v in self.values.items()}
        self.targets=None
        if labels is not None:
            ys=torch.zeros(len(rows),opts.size(1),dtype=torch.bool)
            zs=torch.full((len(rows),3),-100)
            for i,row in enumerate(rows):
                label=labels[key(row)]
                for c in label["gold"]:
                    ys[i,row["order"].index(c)]=True
                state=label.get("state_values") or [None]*3
                if len(state)!=3 or (any(v is not None for v in state) and label.get("state_op_indices")!=[1,4,7]):
                    raise ValueError("Unexpected state targets")
                for j,v in enumerate(state):
                    if v is not None:
                        if isinstance(v,bool) or not 0<=v<10:
                            raise ValueError("Invalid state digit")
                        zs[i,j]=v
            if not ys.any(1).all():
                raise ValueError("No gold option")
            self.targets=(ys.to(device),zs.to(device))

    def batch(self,ix):
        return {k:t[ix] for k,t in self.values.items()}


def config(args):
    from system_one_d123_model import Spec
    from dataclasses import asdict

    obj=dict(spec=asdict(Spec()),methods=METHODS,seeds=SEEDS,optimizer="AdamW",
          lr=.001,weight_decay=.01,grad_clip=1.0,batch=BATCH,synth_epochs=SYNTH_EPOCHS,real_adapt_epochs=ADAPT_EPOCHS,
          adaptation="Per epoch 192 real labels plus 192 uniformly without replacement train-synthetic samples; state targets only on synthetic. Separate checkpoint per seed/arm starting from its synth checkpoint.",
          shared="Same static memory K/V projection under every arm. M5 unshares only update blocks.",
          objective="Marginal multi-gold cross-entropy plus 0 or .5 times cross-entropy averaged over valid state labels. Final K only.",
          state_slots=dict(positions=[1,4,7],initialization="learned + projected decision + public memory anchor"),
          all_inputs="Final-layer postnorm from one direct unpadded native serialization; real memory up to eight evidence positions. No state/answer labels at model forward.",
          predeclared_primary="All 15 synth checkpoint predictions and their 15 matched real adaptations reported. Recommended synth arm from arithmetic mean development accuracy over seeds; ties prefer lower K then method ID. Timing representative first seed per distinct architecture.",
          budget=dict(mean_ratio=1.5,p95_ratio=1.5,synthetic_min_pp=5,csqa_min_pp=-5,other_latency_tiers=[1.25,1.5,2.0]),
          hashes={file.name:digest(file) for file in (Path(__file__),Path(__file__).with_name("system_one_d123_model.py"))})
    save(args.out/"design.json",obj)


def objective(logits,aux,gold,states,state_weight):
    import torch
    from torch.nn import functional as F

    ans=(torch.logsumexp(logits,dim=-1)-torch.logsumexp(logits.masked_fill(~gold,float("-inf")),dim=-1)).mean()
    # Mask before reduction; no NaN on answer-only real tasks.
    aux_loss=F.cross_entropy(aux.reshape(-1,10),states.flatten(),ignore_index=-100,reduction="sum")/(states!=-100).sum().clamp_min(1)
    return ans+state_weight*aux_loss,ans,aux_loss


def check(model,corpus):
    import torch

    model.eval()
    ix=torch.arange(min(12,len(corpus.rows)),device=corpus.device)
    batch=corpus.batch(ix)
    with torch.no_grad():
        z0,_=model(**batch,enabled=False)
        if not torch.equal(z0,batch["native_logits"]):
            raise AssertionError("Disabled branch differs")
        calls=[]
        hooks=[b.register_forward_hook(lambda *a:calls.append(1)) for b in model.updates]
        logits,state,trace=model(**batch,auxiliary=True,diagnose=True)
        for h in hooks:
            h.remove()
        if len(calls)!=model.spec.iterations or len(trace)!=len(calls):
            raise AssertionError("Wrong number of block calls")
        z_reset,_=model(**batch,reset_each_round=True)
        mask=batch["option_mask"]
        reset_change=float((logits-z_reset)[mask].abs().max())
        if model.spec.iterations>1 and reset_change<1e-7:
            raise AssertionError("Loop ignores prior state")
        # Pad memory/candidates with deliberately nonzero garbage; masked positions must have no effect.
        extra=dict(batch)
        for k,m in (("options","option_mask"),("memory","memory_mask")):
            extra[k]=torch.cat((batch[k],torch.ones_like(batch[k][:,:1])*9),dim=1)
            extra[m]=torch.cat((batch[m],torch.zeros_like(batch[m][:,:1])),dim=1)
        extra["native_logits"]=torch.cat((batch["native_logits"],torch.zeros_like(batch["native_logits"][:,:1])),dim=1)
        z_pad,_=model(**extra)
        error=float((z_pad[:,:-1]-logits)[mask].abs().max())
        if error>2e-4 or not torch.isneginf(z_pad[:,-1]).all():
            raise AssertionError("Padding changed predictions")
    return dict(disabled_max_error=0.,observed_iterations=len(calls),reset_delta=reset_change,
                padding_max_error=error)


def train_model(model,corpus,epochs,order_fn,weight):
    import torch

    optimizer=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.01)
    model.train()
    history=[]
    torch.cuda.synchronize()
    start=time.perf_counter()
    initial={k:v.detach().clone() for k,v in model.named_parameters()}
    first_grad={}
    steps=0
    for epoch in range(epochs):
        order=order_fn(epoch)
        metrics=[0.,0.,0.,0.,0.,0.]
        for off in range(0,len(order),BATCH):
            ix=order[off:off+BATCH].to(corpus.device)
            pred,z=model(**corpus.batch(ix),auxiliary=True)
            gold,states=[t[ix] for t in corpus.targets]
            loss,ans,aux=objective(pred,z,gold,states,weight)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            norm=torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
            if not steps:
                for family,module in (("projection",model.project),("loop",model.updates),("answer",model.read_query),("state",model.aux_head)):
                    first_grad[family]=float(sum((p.grad.detach().square().sum() for p in module.parameters() if p.grad is not None),start=pred.new_zeros(())).sqrt())
                if min(first_grad["projection"],first_grad["loop"],first_grad["answer"])<=0 or (weight>0 and first_grad["state"]<=0):
                    raise AssertionError("Broken gradient path")
            optimizer.step()
            steps+=1
            n=len(ix)
            used=(states!=-100)
            metrics[0]+=float(ans.detach())*n
            metrics[1]+=float(aux.detach())*float(used.sum())
            metrics[2]+=int(gold.gather(1,pred.argmax(1,keepdim=True)).sum())
            metrics[3]+=int(((z.argmax(-1)==states)&used).sum());metrics[4]+=int(used.sum())
            metrics[5]+=float(norm)
        history.append(dict(epoch=epoch+1,mean_answer_loss=metrics[0]/len(order),state_loss=metrics[1]/max(1,metrics[4]),
                            answer_accuracy=metrics[2]/len(order),state_accuracy=metrics[3]/max(1,metrics[4]),state_targets=int(metrics[4]),
                            examples=len(order),mean_grad_norm=metrics[5]/math.ceil(len(order)/BATCH)))
    torch.cuda.synchronize()
    delta={name:float((p.detach()-initial[name]).norm()) for name,p in model.named_parameters()}
    return dict(steps=steps,history=history,first_grad=first_grad,parameter_update_norm=delta,
                train_seconds=time.perf_counter()-start)


def fit(args,stage,methods,seeds):
    import torch
    from dataclasses import asdict
    from system_one_d123_model import RecoveryHead,Spec

    splits=["train"] if stage=="synth" else ["train","real_train"]
    feature_parts=[load_features(args.cache,args.public,s) for s in splits]
    labels={key(r):r for s in splits for r in read_jsonl(args.public/"labels"/(s+".jsonl"))}
    rows=sum(feature_parts,[])
    if set(map(key,rows))!=set(labels) or len(rows)!=len(labels):
        raise ValueError("Incomplete or overlapping training data")
    size=len(feature_parts[0]); real_n=len(rows)-size
    assert size==960 and (stage=="synth" or real_n==192)
    corpus=Corpus(rows,"cuda",labels)
    for seed in seeds:
        for arm in methods:
            k,share,weight=METHODS[arm]
            spec=Spec(iterations=k,shared=share)
            run_name=f"{stage}_{arm}_s{seed}"
            dst=args.out/"checkpoints"/(run_name+".pt")
            log=args.out/"logs"/(run_name+".json")
            if dst.exists() and log.exists():
                stored=json.loads(log.read_bytes())
                if stored["checkpoint_sha256"]!=digest(dst) or stored["design_sha256"]!=digest(args.out/"design.json"):
                    raise ValueError("Different existing checkpoint")
                continue
            torch.manual_seed(seed)
            model=RecoveryHead(spec).to("cuda")
            parent=None
            if stage=="adapt":
                parent=args.out/"checkpoints"/f"synth_{arm}_s{seed}.pt"
                model.load_state_dict(torch.load(parent,map_location="cpu",weights_only=True)["weights"])
            checks=check(model,corpus)
            def order(epoch):
                gen=torch.Generator().manual_seed(seed+1009*epoch)
                if stage=="synth":
                    return torch.randperm(size,generator=gen)
                ids=torch.cat((torch.randperm(size,generator=gen)[:real_n],torch.arange(size,len(rows))))
                return ids[torch.randperm(len(ids),generator=gen)]
            training=train_model(model,corpus,SYNTH_EPOCHS if stage=="synth" else ADAPT_EPOCHS,order,weight)
            checks["post_training"]=check(model,corpus)
            obj=dict(spec=asdict(spec),weights={n:p.detach().cpu() for n,p in model.state_dict().items()},
                     seed=seed,arm=arm,stage=stage)
            dst.parent.mkdir(parents=True,exist_ok=True)
            atomic_save(dst,obj)
            save(log,dict(**training,checks=checks,checkpoint_sha256=digest(dst),design_sha256=digest(args.out/"design.json"),
                 source_features={s:digest(args.cache/s/"complete.json") for s in splits},
                 train_labels_sha={s:digest(args.public/"labels"/(s+".jsonl")) for s in splits},parent_sha256=digest(parent) if parent else None,
                 params=sum(p.numel() for p in model.parameters()),aux_only_params=sum(p.numel() for module in (model.s_norm,model.aux_head) for p in module.parameters()),
                 frozen_backbone=True,train_mode="detached frozen KEV features; no dropout"))
            print(run_name,training["steps"],training["history"][-1],round(training["train_seconds"],2),flush=True)


def overfit(args):
    import torch
    from system_one_d123_model import RecoveryHead,Spec

    dest=args.out/"overfit.json"
    if dest.exists():
        return
    rows=load_features(args.cache,args.public,"train")[:12]
    lookup={key(r):r for r in read_jsonl(args.public/"labels/train.jsonl")}
    corpus=Corpus(rows,"cuda",lookup)
    torch.manual_seed(999)
    model=RecoveryHead(Spec(iterations=2)).cuda()
    ix=torch.arange(len(rows),device="cuda")
    with torch.no_grad():
        original,state=model(**corpus.batch(ix),auxiliary=True)
    initial={"answer":int(corpus.targets[0].gather(1,original.argmax(-1)[:,None]).sum()),
             "state":int((state.argmax(-1)==corpus.targets[1]).sum())}
    # A bounded memorization check. These weights never contribute to scored predictions.
    log=train_model(model,corpus,160,lambda epoch:ix,.5)
    z,a=model(**corpus.batch(ix),auxiliary=True)
    final={"answer":int(corpus.targets[0].gather(1,z.argmax(-1)[:,None]).sum()),
           "state":int((a.argmax(-1)==corpus.targets[1]).sum())}
    info=dict(initial=initial,final=final,n=12,state_labels=36,history=log["history"],
              first_grad=log["first_grad"],checks=check(model,corpus),max_logit_shift=float((z-original).abs().max().detach()))
    save(dest,info)
    if final["answer"]<11 or final["state"]<34:
        raise RuntimeError(f"Memorization check failed: {final}")
    print("overfit",initial,final,flush=True)


def predict(args,split):
    import torch
    from system_one_d123_model import RecoveryHead,Spec

    if split not in ("dev","variants_dev") and not (args.out/"freeze.json").exists():
        raise ValueError("Seal development nomination before confirm, OOD, variants or real evaluation")
    rows=load_features(args.cache,args.public,split)
    corpus=Corpus(rows,"cuda")
    out=args.out/"predictions"/split
    out.mkdir(parents=True,exist_ok=True)
    for stage in args.stages:
        names=([(stage,"M0",0,None)] if stage=="synth" else [])+[(stage,a,s,args.out/"checkpoints"/f"{stage}_{a}_s{s}.pt") for a in args.methods for s in args.seeds]
        for stage,arm,seed,path in names:
            dst=out/f"{stage}_{arm}_s{seed}.jsonl"
            if dst.exists():
                ss=read_jsonl(dst)
                if len(ss)!=len(rows) or ss[0]["checkpoint_sha256"] != (digest(path) if path else None):
                    raise ValueError("Incomplete or stale predictions")
                continue
            model=None
            sha=None
            if path:
                checkpoint=torch.load(path,map_location="cpu",weights_only=True)
                model=RecoveryHead(Spec(**checkpoint["spec"])).cuda().eval()
                model.load_state_dict(checkpoint["weights"])
                sha=digest(path)
            tmp=dst.with_suffix(".pending")
            with torch.no_grad(),tmp.open("x",encoding="utf-8") as f:
                for offset in range(0,len(rows),BATCH):
                    ix=torch.arange(offset,min(offset+BATCH,len(rows)),device="cuda")
                    batch=corpus.batch(ix)
                    scores,states=model(**batch,auxiliary=True) if model else (batch["native_logits"],None)
                    logits=scores.cpu().tolist()
                    zz=states.argmax(-1).cpu().tolist() if states is not None else [None]*len(ix)
                    for j,(v,state) in enumerate(zip(logits,zz)):
                        row=rows[offset+j]; labels=row["order"];v=v[:len(labels)]
                        base=row["native"].tolist()
                        if not all(math.isfinite(x) for x in v):
                            raise ValueError("Nonfinite score")
                        result={k:row[k] for k in ("dataset","qid","base_id","variant","depth","split","order","tokens")}
                        result.update(method=arm,training=stage,seed=seed,K_train=METHODS[arm][0] if model else 0,
                            K_test=METHODS[arm][0] if model else 0,native_logits=base,logits=v,prediction=labels[v.index(max(v))],
                            native_prediction=labels[base.index(max(base))],state_prediction=state,
                            state_head_supervised=bool(METHODS[arm][2]) if model else False,
                            checkpoint_sha256=sha,backbone_calls=1,memory_length=len(row["memory"]),state_slots=3 if model else 0)
                        f.write(json.dumps(result,ensure_ascii=False,allow_nan=False)+"\n")
            tmp.replace(dst)
    print("predictions",split,len(rows),flush=True)


def freeze(args):
    dev_labels={key(r):r["gold"] for r in read_jsonl(args.public/"labels/dev.jsonl")}
    results={}
    for stage in ("synth","adapt"):
        results[stage]={}
        for arm in METHODS:
            accuracies=[]
            for seed in SEEDS:
                data=read_jsonl(args.out/"predictions/dev"/f"{stage}_{arm}_s{seed}.jsonl")
                if len(data)!=len(dev_labels) or set(map(key,data))!=set(dev_labels):
                    raise ValueError("Incomplete dev predictions")
                accuracies.append(sum(r["prediction"] in dev_labels[key(r)] for r in data)/len(data))
            results[stage][arm]=sum(accuracies)/len(SEEDS)
    choices={stage:min(METHODS,key=lambda m:(-results[stage][m],METHODS[m][0],m)) for stage in results}
    manifest={p.name:digest(p) for p in sorted((args.out/"checkpoints").glob("*.pt"))}
    if len(manifest)!=30:
        raise ValueError("Expected 15 synthetic and 15 adapted checkpoints")
    save(args.out/"freeze.json",dict(design_sha=digest(args.out/"design.json"),nomination=choices,
         development_accuracy=results,checkpoint_hashes=manifest,ranking="mean development accuracy; ties lower K then method ID",
         adoption="Mean and P95 <=1.5 x matched M0, at least +5 pp confirmation synthetic and no worse than -5 pp CSQA. Also report 1.25/1.5/2 tiers; no confirm selection."))
    print("freeze",choices,results,flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=["design","overfit","fit","predict","freeze"])
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--cache",type=Path,required=True)
    p.add_argument("--public",type=Path,required=True)
    p.add_argument("--gpu",type=int,default=3)
    p.add_argument("--stages",nargs="+",choices=("synth","adapt"),default=["synth","adapt"])
    p.add_argument("--methods",nargs="+",choices=METHODS,default=list(METHODS))
    p.add_argument("--seeds",type=int,nargs="+",default=list(SEEDS))
    p.add_argument("--splits",nargs="+",default=["dev"])
    args=p.parse_args()
    os.environ["CUDA_VISIBLE_DEVICES"]=str(args.gpu)
    import torch
    import fcntl

    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    args.out.mkdir(parents=True,exist_ok=True)
    config(args)
    if args.action=="design":
        return
    if args.action=="freeze":
        return freeze(args)
    with (Path.cwd()/".cache"/f"p2_gpu{args.gpu}.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if args.action=="overfit":
            overfit(args)
        elif args.action=="fit":
            for stage in args.stages:
                fit(args,stage,args.methods,args.seeds)
        else:
            for split in args.splits:
                predict(args,split)


if __name__=="__main__":
    main()
