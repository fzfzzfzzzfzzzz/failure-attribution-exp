"""Frozen K=4 supplement and a development-only intervention on M4's final slots."""
import argparse
from collections import defaultdict
from dataclasses import asdict
import hashlib
import json
import math
import os
from pathlib import Path
import time

from system_one_d123_train import BATCH, SEEDS, SYNTH_EPOCHS, Corpus, atomic_save, check, digest, key, load_features, read_jsonl, save, train_model


def design(args):
    from system_one_d123_model import Spec

    return dict(arms={"M3k4":0., "M4k4":.5}, K_train=4, K_test=4, shared=True, seeds=SEEDS,
                prep="supplemental and fixed before confirmation outcome inspection, excluded from primary nomination",
                spec=asdict(Spec(iterations=4)), optim="16 full train epochs, batch64 AdamW .001 wd=.01 clip1; identical seed-specific epoch shuffle to primary",
                primary_design_sha=digest(args.primary/"design.json"),hashes={p.name:digest(p) for p in
                  (Path(__file__),Path(__file__).with_name("system_one_d123_model.py"),Path(__file__).with_name("system_one_d123_train.py"))})


def fit(args):
    import torch
    from system_one_d123_model import RecoveryHead,Spec

    rows=load_features(args.cache,args.public,"train")
    target={key(i):i for i in read_jsonl(args.public/"labels/train.jsonl")}
    assert len(rows)==960 and set(target)==set(map(key,rows))
    corpus=Corpus(rows,"cuda",target)
    for seed in SEEDS:
        for arm,weight in (("M3k4",0.),("M4k4",.5)):
            ck=args.out/"checkpoints"/f"synth_{arm}_s{seed}.pt"
            lp=args.out/"logs"/f"synth_{arm}_s{seed}.json"
            if ck.exists() and lp.exists():
                assert json.loads(lp.read_bytes())["checkpoint_sha256"]==digest(ck)
                continue
            torch.manual_seed(seed)
            spec=Spec(iterations=4)
            model=RecoveryHead(spec).cuda()
            chk=check(model,corpus)
            def order(epoch):
                return torch.randperm(len(rows),generator=torch.Generator().manual_seed(seed+1009*epoch))
            train=train_model(model,corpus,SYNTH_EPOCHS,order,weight)
            ck.parent.mkdir(parents=True,exist_ok=True)
            atomic_save(ck,dict(spec=asdict(spec),weights={n:p.detach().cpu() for n,p in model.state_dict().items()},
                               seed=seed,arm=arm,stage="synth"))
            save(lp,dict(**train,checks=chk,post=check(model,corpus),checkpoint_sha256=digest(ck),
                         design_sha256=digest(args.out/"design.json"),parameters=sum(p.numel() for p in model.parameters()),
                         labels_sha=digest(args.public/"labels/train.jsonl"),feature_manifest_sha=digest(args.cache/"train/complete.json")))
            print("fit",arm,seed,round(train["train_seconds"],2),flush=True)
    save(args.out/"freeze.json",dict(ck={p.name:digest(p) for p in sorted((args.out/"checkpoints").glob("*.pt"))},
                     design_sha=digest(args.out/"design.json"),selection="all six reported; no model selection"))


def predictions(args,split):
    import torch
    from system_one_d123_model import RecoveryHead,Spec

    assert (args.out/"freeze.json").exists() and (args.primary/"freeze.json").exists()
    rows=load_features(args.cache,args.public,split)
    c=Corpus(rows,"cuda")
    dest=args.out/"predictions"/split
    dest.mkdir(parents=True,exist_ok=True)
    for ck in sorted((args.out/"checkpoints").glob("*.pt")):
        obj=torch.load(ck,weights_only=True,map_location="cpu")
        sha=digest(ck)
        path=dest/(ck.stem+".jsonl")
        if path.exists():
            existing=read_jsonl(path)
            assert len(existing)==len(rows) and existing[0]["checkpoint_sha256"]==sha
            continue
        model=RecoveryHead(Spec(**obj["spec"])).cuda().eval()
        model.load_state_dict(obj["weights"])
        tmp=path.with_suffix(".pending")
        with torch.no_grad(),tmp.open("x",encoding="utf-8") as f:
            for off in range(0,len(rows),BATCH):
                ix=torch.arange(off,min(off+BATCH,len(rows)),device="cuda")
                z,aux=model(**c.batch(ix),auxiliary=True)
                vals=z.tolist(); states=aux.argmax(-1).tolist()
                for j,r in enumerate(rows[off:off+BATCH]):
                    labels=r["order"]; l=vals[j][:len(labels)]; orig=r["native"].tolist()
                    data={k:r[k] for k in ("dataset","qid","base_id","variant","depth","split","order","tokens")}
                    data.update(method=obj["arm"],training="synth",seed=obj["seed"],K_train=4,K_test=4,native_logits=orig,
                        logits=l,prediction=labels[l.index(max(l))],native_prediction=labels[orig.index(max(orig))],
                        state_prediction=states[j],state_head_supervised=obj["arm"]=="M4k4",
                        checkpoint_sha256=sha,backbone_calls=1,memory_length=len(r["memory"]),state_slots=3)
                    f.write(json.dumps(data,ensure_ascii=False,allow_nan=False)+"\n")
        tmp.replace(path)
    print("K4",split,len(rows),flush=True)


def intervene(args):
    import torch
    from system_one_d123_model import RecoveryHead,Spec

    rows=load_features(args.cache,args.public,"dev")
    c=Corpus(rows,"cuda")
    groups=defaultdict(list)
    for i,r in enumerate(rows):
        groups[r["depth"]].append(i)
    perm=list(range(len(rows)))
    for depth,g in groups.items():
        g=sorted(g,key=lambda i:hashlib.sha256(("state-swap-v1|"+rows[i]["qid"]).encode()).hexdigest())
        assert len(g)>1
        for i,j in zip(g,g[1:]+g[:1]):
            perm[i]=j
    for seed in SEEDS:
        ck=args.primary/"checkpoints"/f"synth_M4_s{seed}.pt"
        obj=torch.load(ck,map_location="cpu",weights_only=True)
        model=RecoveryHead(Spec(**obj["spec"])).cuda().eval()
        model.load_state_dict(obj["weights"])
        with torch.inference_mode():
            ix=torch.arange(len(rows),device="cuda")
            batch=c.batch(ix)
            clean,_,trajectory=model(**batch,auxiliary=True,diagnose=True)
            final=trajectory[-1]
            option_view=model.k_norm(model.project(batch["options"].float()))
            keys=model.read_candidate(option_view)
            bias=model.option_bias(option_view).squeeze(-1)
            def score(zz):
                q=model.read_query(model.q_norm(zz.mean(1)))
                return (batch["native_logits"]+(keys*q[:,None,:]).sum(-1)/math.sqrt(model.spec.width)+bias).masked_fill(~batch["option_mask"],float("-inf"))
            replay=score(final)
            err=(replay-clean)[batch["option_mask"]].abs().max().item()
            assert err<2e-5 and not any(i==v for i,v in enumerate(perm))
            alt=score(final[perm])
            off,_=model(**batch,enabled=False)
            assert torch.equal(off,batch["native_logits"])
            p=args.out/"intervention"/f"dev_M4_s{seed}.jsonl"
            p.parent.mkdir(parents=True,exist_ok=True)
            with p.open("x",encoding="utf-8") as f:
                for j,row in enumerate(rows):
                    scalar={}
                    for kind,t in (("own",clean),("same_depth_donor",alt),("residual_off",off)):
                        l=t[j,:len(row["order"])].tolist()
                        scalar[kind]=dict(prediction=row["order"][l.index(max(l))],logits=l)
                    rec=dict(dataset=row["dataset"],qid=row["qid"],seed=seed,depth=row["depth"],
                             donor_qid=rows[perm[j]]["qid"], outcomes=scalar,source_sha=digest(ck),
                             faithful_reconstruction_max_delta=err)
                    f.write(json.dumps(rec,ensure_ascii=False,allow_nan=False)+"\n")
    print("Dev state swap complete",flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=["design","fit","predict","intervene"])
    for n in ("out","primary","cache","public"):
        p.add_argument("--"+n,type=Path,required=True)
    p.add_argument("--gpu",type=int,default=3)
    p.add_argument("--splits",nargs="+",default=["dev","confirm","ood","real_confirm","who_regression","variants_dev","variants_confirm"])
    args=p.parse_args()
    os.environ["CUDA_VISIBLE_DEVICES"]=str(args.gpu)
    import fcntl
    import torch

    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    save(args.out/"design.json",design(args))
    if args.action!="design":
        with (Path.cwd()/".cache"/f"p2_gpu{args.gpu}.lock").open("a") as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            if args.action=="fit":
                fit(args)
            elif args.action=="intervene":
                intervene(args)
            else:
                for split in args.splits:
                    predictions(args,split)
