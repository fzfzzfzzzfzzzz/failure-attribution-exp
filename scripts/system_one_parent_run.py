"""Matched parent-state supervision on frozen one-encoding KEV features."""
import argparse
from dataclasses import asdict
import hashlib
import inspect
import json
import math
import os
from pathlib import Path
import sys
import time

from system_one_d123_train import Corpus, atomic_save, digest, key, load_features, read_jsonl, save

BRANCHES=("answer","fixed","parent")
SEEDS=(101,211,307)
BATCH=64
EPOCHS=16
INPUTS={"memory","memory_mask","options","option_mask","decision","native_logits","parent_index"}


def init_hash(model):
    h=hashlib.sha256()
    for name,t in sorted(model.state_dict().items()):
        h.update(name.encode())
        h.update(t.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def source_specs():
    import system_one_d123_train,system_one_d123_model,system_one_parent_model

    paths=[Path(__file__),*(Path(m.__file__) for m in (system_one_parent_model,system_one_d123_train,system_one_d123_model))]
    return {p.name:digest(p) for p in paths}


def load_data(args,split):
    import torch

    rows=load_features(args.cache,args.public,split)
    route=read_jsonl(args.metadata/(split+".jsonl"))
    public_keys={"dataset","qid","split","base_id","depth","parent_index","fixed_indices","donor_qid"}
    if any(set(r)!=public_keys for r in route):
        raise ValueError("Routing file must contain only the expected public fields")
    m={key(r):r for r in route}
    if len(m)!=len(rows) or set(m)!=set(map(key,rows)):
        raise ValueError("Public metadata and frozen feature row keys differ")
    routes=[m[key(r)] for r in rows]
    for r,meta in zip(rows,routes,strict=True):
        donor=m[(r["dataset"],meta["donor_qid"])]
        if (meta["depth"]!=r["depth"] or meta["base_id"]!=r["base_id"] or meta["fixed_indices"]!=[1,4,7] or
            len(r["memory"])!=9 or not 0<=meta["parent_index"]<8 or donor["depth"]!=r["depth"] or donor["qid"]==r["qid"]):
            raise ValueError("Invalid target index, donor or feature alignment")
    dataset=Corpus(rows,"cuda")
    dataset.values["parent_index"]=torch.tensor([r["parent_index"] for r in routes],device="cuda")
    if set(dataset.values)!=INPUTS or any(t.requires_grad for t in dataset.values.values()):
        raise ValueError("Only detached public frozen features may enter forward")
    return dataset,routes


def train_labels(args,ds,routes):
    import torch

    # This is the only label-file read in this runner. There is no label IO in the export path.
    lab=read_jsonl(args.metadata/"labels/train.jsonl")
    lookup={key(r):r for r in lab}
    if len(lookup)!=960 or set(lookup)!=set(map(key,ds.rows)):
        raise ValueError("Training labels do not cover exactly the scheduled training IDs")
    choices=[]; fixed=[]; parents=[]
    for row,route in zip(ds.rows,routes,strict=True):
        l=lookup[key(row)]
        if len(l["gold"])!=1 or l["split"]!="train":
            raise ValueError("This study requires one answer label on each training row")
        choices.append(row["order"].index(l["gold"][0]))
        fixed.append(l["fixed_values"]); parents.append(l["parent_value"])
        if (l["fixed_values"]!=[l["state_values"][i] for i in route["fixed_indices"]] or
            l["parent_value"]!=l["state_values"][route["parent_index"]]):
            raise ValueError("Target alignment mismatch")
    return tuple(torch.tensor(x,device="cuda",dtype=torch.long) for x in (choices,fixed,parents))


def masked_answer_loss(pred,targets):
    from torch.nn import functional as F
    return F.cross_entropy(pred,targets)


def check_readout(model,ds):
    import torch

    batch=ds.batch(torch.arange(12,device="cuda"))
    with torch.no_grad():
        direct,w,p,line=model.encode(**batch)
        z,logits,parent=model(**batch)
        ident=model.read(direct,w,p.clone())
        masked=model.read(direct,w,torch.full_like(p,.1))
        strict=sorted(inspect.signature(model.forward).parameters)==sorted(INPUTS)
        assert torch.equal(p,parent) and torch.equal(line,logits) and torch.equal(z,ident) and torch.equal(masked,direct)
        assert torch.allclose(p.sum(-1),torch.ones_like(p[:,0]),atol=2e-6) and strict
        moved=model.read(direct,w,p.roll(1,-1))
        return dict(identity_bit_equal=True,uniform_equals_direct=True,
            max_shift_logit_change=float((z-moved)[batch["option_mask"]].abs().max()),forward_args=sorted(INPUTS))


def fit(args,protocol,device):
    import torch
    from torch.nn import functional as F
    from system_one_parent_model import ParentReadout,ParentSpec

    ds,routes=load_data(args,"train")
    answer,fixed,parent=train_labels(args,ds,routes)
    n=len(ds.rows)
    assert n==960
    setup=dict(protocol_sha256=digest(args.protocol),train_features=digest(args.cache/"train/complete.json"),
        train_rows=digest(args.public/"train.jsonl"),public_routing=digest(args.metadata/"train.jsonl"),
        train_labels=digest(args.metadata/"labels/train.jsonl"),source=source_specs(),gpu=args.gpu,
        torch=str(torch.__version__),cuda=torch.version.cuda,device=device,
        encoding="KEV frozen; cached final postnorm BF16. Head FP32, AdamW, TF32 off, no dropout.",
        architecture="Width 64, one previous state update on all nine public line states. Same decoder on every line. Final operation hidden and candidate hidden modulate a learned ten-digit compatibility; centered self-predicted parent distribution adds a separate logit correction. Native scores and direct contextual correction retained.",
        supervision="answer CE identical; fixed mean three CE, parent one CE, both lambda .5. No target values are arguments to module forward.",
        argv=sys.argv)
    save(args.out/"fit_setup.json",setup)
    args.out.joinpath("checkpoints").mkdir(parents=True,exist_ok=True)
    for seed in SEEDS:
        matched=[]
        for branch in BRANCHES:
            name=f"{branch}_s{seed}"
            ck=args.out/"checkpoints"/(name+".pt"); lp=args.out/"logs"/(name+".json")
            if ck.exists() or lp.exists():
                old=json.loads(lp.read_bytes())
                if not ck.exists() or old["checkpoint_sha256"]!=digest(ck) or old["setup_sha256"]!=digest(args.out/"fit_setup.json"):
                    raise RuntimeError("Partial or divergent checkpoint")
                matched.append((old["initial_sha256"],old["realized_order_sha256"]))
                continue
            torch.manual_seed(seed)
            spec=ParentSpec()
            model=ParentReadout(spec).cuda().train()
            initial=init_hash(model)
            initial_parameters={k:p.detach().clone() for k,p in model.named_parameters()}
            before=check_readout(model,ds)
            optim=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.01)
            digest_order=hashlib.sha256(); losses=[]; first_grad={}; epoch_order=[]
            elapsed=time.perf_counter();torch.cuda.reset_peak_memory_stats()
            for ep in range(EPOCHS):
                draw=torch.randperm(n,generator=torch.Generator().manual_seed(seed+1009*ep))
                hh=hashlib.sha256(); sums=[0.,0.,0.,0.,0.,0.]
                for off in range(0,n,BATCH):
                    selected=draw[off:off+BATCH]
                    for i in selected.tolist():hh.update((ds.rows[i]["qid"]+"\n").encode())
                    ix=selected.to("cuda")
                    batch=ds.batch(ix)
                    z,lines,p=model(**batch)
                    ans=masked_answer_loss(z,answer[ix])
                    if branch=="parent":
                        aux=F.cross_entropy(lines[torch.arange(len(ix),device="cuda"),batch["parent_index"]],parent[ix])
                    elif branch=="fixed":
                        aux=F.cross_entropy(lines[:,[1,4,7]].reshape(-1,10),fixed[ix].reshape(-1))
                    else:
                        aux=ans.new_zeros(())
                    loss=ans+.5*aux
                    optim.zero_grad(set_to_none=True);loss.backward()
                    if ep==0 and off==0:
                        for group,m in (("project",model.project),("line_update",model.update),("digit_decoder",model.state_decoder),
                                       ("channel",model.digit_compatibility),("direct",model.direct_query)):
                            first_grad[group]=float(sum((p.grad.square().sum() for p in m.parameters() if p.grad is not None),start=z.new_zeros(())).sqrt())
                        if min(first_grad.values())<=0: raise RuntimeError("An intended training path received no gradient")
                    norm=torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
                    optim.step()
                    sums[0]+=float(ans.detach())*len(ix); sums[1]+=float(aux.detach())*len(ix)
                    sums[2]+=int((z.argmax(-1)==answer[ix]).sum()); sums[3]+=int((p.argmax(-1)==parent[ix]).sum())
                    sums[4]+=float(norm); sums[5]+=int((lines[:,[1,4,7]].argmax(-1)==fixed[ix]).sum())
                order_id=hh.hexdigest(); epoch_order.append(order_id);digest_order.update(bytes.fromhex(order_id))
                losses.append(dict(epoch=ep+1,answer_ce=sums[0]/n,supervised_aux_ce=sums[1]/n,
                    answer_accuracy=sums[2]/n,parent_accuracy=sums[3]/n,fixed_accuracy=sums[5]/(3*n),
                    mean_gradient_before_clip=sums[4]/math.ceil(n/BATCH),training_rows=n))
            torch.cuda.synchronize()
            spent=time.perf_counter()-elapsed
            post=check_readout(model,ds)
            updates={k:float((x-initial_parameters[k]).detach().norm()) for k,x in model.named_parameters()}
            atomic_save(ck,dict(spec=asdict(spec),weights={k:v.detach().cpu() for k,v in model.state_dict().items()},
                branch=branch,seed=seed,protocol_sha256=digest(args.protocol),model_sha=source_specs()["system_one_parent_model.py"]))
            mat=(initial,digest_order.hexdigest());matched.append(mat)
            save(lp,dict(seed=seed,branch=branch,initial_sha256=initial,realized_order_sha256=mat[1],epoch_order_sha256=epoch_order,
                  setup_sha256=digest(args.out/"fit_setup.json"),checkpoint_sha256=digest(ck),updates=EPOCHS*math.ceil(n/BATCH),
                  trainable_params=sum(v.numel() for v in model.parameters()),peak_mib=torch.cuda.max_memory_allocated()/2**20,
                  first_gradient=first_grad,parameter_change_l2=updates,history=losses,train_seconds=spent,
                  readout_precheck=before,readout_postcheck=post))
            print(name,round(spent,3),losses[-1],flush=True)
        if len(set(matched))!=1: raise RuntimeError("Seed-matched arms diverged before optimization or in realized batches")
    save(args.out/"training_complete.json",dict(protocol_sha256=digest(args.protocol),matched_initialization_and_orders=True,
          checkpoints={p.name:digest(p) for p in sorted((args.out/"checkpoints").glob("*.pt"))},
          seeds=SEEDS,branches=BRANCHES,epochs=EPOCHS,examples_per_epoch=n,total_updates_per_arm=EPOCHS*(n//BATCH)))


def predict(args,split):
    import torch
    from system_one_parent_model import load_deployment

    complete=json.loads((args.out/"training_complete.json").read_bytes())
    assert complete["protocol_sha256"]==digest(args.protocol)
    ds,routes=load_data(args,split)
    public_ix={key(row):i for i,row in enumerate(ds.rows)}
    donors=torch.tensor([public_ix[(r["dataset"],r["donor_qid"])] for r in routes],device="cuda")
    out=args.out/"predictions"/split;out.mkdir(parents=True,exist_ok=True)
    products={}
    for seed in SEEDS:
        for branch in BRANCHES:
            ck=args.out/"checkpoints"/f"{branch}_s{seed}.pt"
            sh=digest(ck)
            assert complete["checkpoints"][ck.name]==sh
            dest=out/(ck.stem+".jsonl")
            if dest.exists():
                exist=read_jsonl(dest)
                assert len(exist)==len(ds.rows) and set(map(key,exist))==set(map(key,ds.rows)) and all(r["checkpoint_sha256"]==sh for r in exist)
                products[dest.name]=digest(dest)
                continue
            model=load_deployment(ck,"cuda")
            with torch.inference_mode():
                batches=[]
                for off in range(0,len(ds.rows),BATCH):
                    ix=torch.arange(off,min(off+BATCH,len(ds.rows)),device="cuda")
                    batches.append(model.encode(**ds.batch(ix)))
                direct,w,own,state=[torch.cat([b[j] for b in batches]) for j in range(4)]
                all_states=state.softmax(-1)
                interventions=dict(own=own,mask=torch.full_like(own,.1),same_depth_donor=own[donors],
                    self_argmax_shift=own.roll(1,-1),identity=own.clone())
                scores={k:model.read(direct,w,p) for k,p in interventions.items()}
                assert torch.equal(scores["own"],scores["identity"]) and torch.equal(scores["mask"],direct)
                assert torch.equal(own,all_states[torch.arange(len(ds.rows),device="cuda"),ds.values["parent_index"]])
                tmp=dest.with_suffix(".pending")
                with tmp.open("x",encoding="utf-8") as f:
                    for i,(r,route) in enumerate(zip(ds.rows,routes,strict=True)):
                        orders=r["order"]
                        cond={}
                        for m,p in interventions.items():
                            z=scores[m][i,:len(orders)].tolist()
                            if not all(map(math.isfinite,z)):raise ValueError("Invalid class scores")
                            cond[m]=dict(prediction=orders[z.index(max(z))],logits=z,channel_probability=p[i].tolist())
                        record={k:r[k] for k in ("dataset","qid","split","base_id","depth","order","tokens")}
                        record.update(branch=branch,seed=seed,parent_index=route["parent_index"],donor_qid=route["donor_qid"],
                            checkpoint_sha256=sh,parent_probability=own[i].tolist(),line_probabilities=all_states[i].tolist(),
                            native_logits=r["native"].tolist(),direct_logits=direct[i,:len(orders)].tolist(),
                            channel_coefficients=w[i,:len(orders)].tolist(),conditions=cond)
                        f.write(json.dumps(record,ensure_ascii=False,allow_nan=False)+"\n")
                tmp.replace(dest)
            products[dest.name]=digest(dest)
    save(out/"complete.json",dict(n=len(ds.rows),files=products,metadata_sha256=digest(args.metadata/(split+".jsonl")),
         data_sha256=digest(args.public/(split+".jsonl")),features_complete_sha256=digest(args.cache/split/"complete.json"),
         command=sys.argv,diagnostic_donor_source="same model/seed, same split, fixed same-depth permutation of own probabilities",
         no_label_file_opened=True))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=("fit","predict"))
    p.add_argument("--public",type=Path,required=True)
    p.add_argument("--metadata",type=Path,required=True)
    p.add_argument("--cache",type=Path,required=True)
    p.add_argument("--protocol",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--split",default="dev",help="Public split for blind predictions; training always uses train.")
    p.add_argument("--gpu",type=int,default=3)
    args=p.parse_args()
    os.environ["CUDA_VISIBLE_DEVICES"]=str(args.gpu)
    protocol=json.loads(args.protocol.read_bytes())
    cfg=protocol["common_design"]
    if (cfg["seed"]!=list(SEEDS) or cfg["epochs"]!=EPOCHS or cfg["batch"]!=BATCH or cfg["width"]!=64
        or cfg["iterations"]!=1 or cfg["lr"]!=.001 or cfg["weight_decay"]!=.01 or set(protocol["arms"])!=set(BRANCHES)):
        raise ValueError("Frozen protocol mismatch")
    import torch
    import fcntl
    from system_one_recovery_native import gpu_free

    with (Path.cwd()/".cache"/f"p2_gpu{args.gpu}.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        gpu_free(args.gpu)
        torch.set_num_threads(2);torch.set_float32_matmul_precision("highest")
        torch.backends.cuda.matmul.allow_tf32=False
        torch.backends.cudnn.allow_tf32=False
        if args.action=="fit":
            fit(args,protocol,torch.cuda.get_device_name())
        else:
            predict(args,args.split)


if __name__=="__main__":
    main()
