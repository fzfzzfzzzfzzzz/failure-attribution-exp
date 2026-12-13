"""Label-free KEV feature and frozen-loop extraction. Use experiment D's loader and public checkpoint."""
from pathlib import Path
from collections import defaultdict
from contextlib import ExitStack
import json
import argparse
import time
import copy
import subprocess
import hashlib
import os
import re
import fcntl

from abcd_d_run import load_model, encode_view, digest, read_jsonl

ANCHOR="other: A different step in the record is the earliest decisive error."
HEADER=re.compile(r"(?m)^(s\d{4}) \| .*?\n")


def step_pool(row,tok,enc,h):
    """Pool tokens from immutable, chronologically encoded messages before the option list."""
    import torch
    spans=list(HEADER.finditer(row["state"]))
    state=re.sub(r"<\|([A-Za-z0-9_]+)\|>",r"<¦\1¦>",row["state"])
    assert len(row["state"])==len(state)
    token=tok(state,add_special_tokens=False,return_offsets_mapping=True)
    assert token.input_ids==enc["ids"][1:1+len(token.input_ids)]
    import bisect
    lefts=[s for s,e in token.offset_mapping]
    assert lefts==sorted(lefts)
    lookup={}
    for i,head in enumerate(spans):
        end=spans[i+1].start() if i+1<len(spans) else len(state)
        start=bisect.bisect_left(lefts,head.start())+1
        stop=bisect.bisect_left(lefts,end)+1
        assert stop>start
        lookup[head[1]]=h[start:stop].float().mean(0)
    return torch.stack([lookup[k] for k in row["menu"]])


def prepare(tree,iso,order,initial,P,spans):
    # Same-length continuations keep recurrent states free of padding.
    import torch
    from kev_liu_tree import Prepared
    states=[None]*len(spans)
    layers=tree.trunk.layers
    groups=defaultdict(list)
    for j,span in enumerate(spans):
        groups[len(span)].append(j)
    banks=[([None]*len(spans),[None]*len(spans)) for _ in layers]
    for group in groups.values():
        for start in range(0,len(group),6):
            batch=group[start:start+6]
            cache=copy.deepcopy(initial)
            cache.reorder_cache(torch.zeros(len(batch),device=tree.device,dtype=torch.long))
            x=torch.tensor([iso["ids"][spans[j].start:spans[j].stop] for j in batch],device=tree.device)
            out=tree.model.lm(input_ids=x,past_key_values=cache,use_cache=True)
            for u,j in enumerate(batch):
                states[j]=out.last_hidden_state[u,-1].float().clone()
            for i,layer in enumerate(layers):
                if layer.block_type=="full_attention":
                    a,b=cache.layers[i].keys[:,:,P:],cache.layers[i].values[:,:,P:]
                else:
                    a,b=cache.get_conv_state(i,state_idx=0),cache.get_recurrent_state(i,state_idx=0)
                for u,j in enumerate(batch):
                    banks[i][0][j]=a[u:u+1].clone()
                    banks[i][1][j]=b[u:u+1].clone()
            del out,cache,a,b
    merged=[]
    for i,(a,b) in enumerate(banks):
        if layers[i].block_type=="full_attention":
            merged.append((torch.cat([initial.layers[i].keys,*a],2),torch.cat([initial.layers[i].values,*b],2)))
        else:
            merged.append((torch.cat(a),torch.cat(b)))
        a.clear()
        b.clear()
    return Prepared(tuple(order),P,spans,iso["ids"][-1],torch.stack(states),merged)


def read_decision(tree,prepared,indices,repeat=1,damped=True):
    # Only the readout state recurs. Source banks are frozen at their original layers.
    import torch
    from kev_liu_tree import BranchState,MenuKV
    p=prepared
    device=tree.device
    slots=torch.tensor(indices,device=device)
    visible=list(range(p.prefix_length))
    for j in indices:
        visible.extend(p.token_ranges[j])
    visible=torch.tensor(visible,device=device)
    pos=p.prefix_length+max(len(p.token_ranges[j]) for j in indices)
    position=torch.full((3,1,1),pos,device=device,dtype=torch.long)
    h=tree.trunk.embed_tokens(torch.tensor([[p.decide_id]],device=device))
    rope=tree.trunk.rotary_emb(h,position)
    mask=h.new_zeros((1,1,1,len(visible)+1))
    assert len(tree.trunk.layers)==32
    def block(h,lo,hi):
        for i in range(lo,hi):
            layer=tree.trunk.layers[i]
            a,b=p.layer_banks[i]
            v=layer.input_layernorm(h)
            if layer.block_type=="full_attention":
                bank=MenuKV(a.index_select(2,visible),b.index_select(2,visible))
                mixed,_=layer.self_attn(hidden_states=v,position_embeddings=rope,attention_mask=mask,past_key_values=bank)
            else:
                state=BranchState(a.index_select(0,slots),b.index_select(0,slots))
                m=layer.linear_attn(hidden_states=v.repeat_interleave(len(slots),0),cache_params=state,attention_mask=None)
                mixed=m.reshape(1,len(slots),1,h.shape[-1]).mean(1)
            h=h+mixed
            h=h+layer.mlp(layer.post_attention_layernorm(h))
        return h
    h=block(h,0,12)
    for _ in range(repeat):
        out=block(h,12,20)
        h=(h.float()+(out.float()-h.float())/repeat).to(h.dtype) if repeat>1 and damped else out
    return tree.trunk.norm(block(h,20,32))[0,0].float()


def independent(model,tok,iso,P,initial,spans):
    """Separate one-step pointer, a fixed 'other' alternative and a no-option query."""
    import torch
    from kev.model import user_tokens
    decide=iso["ids"][-1]
    s=spans[0]
    anchor=[iso["ids"][s.start]]+user_tokens(tok,ANCHOR)+[iso["ids"][s.stop-1]]
    rows=[[decide]]
    for s in spans:
        ids=iso["ids"][s.start:s.stop]
        rows.extend([ids+[decide],ids+anchor+[decide]])
    outputs=[]
    # Cap transient cache copies on a 24GB card.
    for batch in range(0,len(rows),6):
        part=rows[batch:batch+6]
        outputs.extend(model._rows_hidden([(r,list(range(P,P+len(r)))) for r in part],cache=initial,prefix_len=P))
    context=outputs[0][-1]
    opts=torch.stack([o[-2] for o in outputs[1::2]])
    scores=model.head(context,opts)
    single=torch.stack([model.head(o[-1],o[-2:-1])[0] for o in outputs[1::2]])
    paired=[]
    for o in outputs[2::2]:
        z=model.head(o[-1],torch.stack([o[-2-len(anchor)],o[-2]]))
        paired.append(z[0]-z[1])
    return dict(context=scores,singleton=single,anchor=torch.stack(paired)),context


def example(row,model,tok,tree,check=False):
    import torch
    import numpy as np
    clock=time.perf_counter
    order=list(row["menu"])
    native,iso=encode_view(row,order,tok,model)
    P=iso["opt"].index(0)
    spans=[]
    start=P
    for end in iso["opt_idx"][0]:
        spans.append(range(start,end+1))
        assert iso["pos"][start:end+1]==list(range(P,P+end+1-start))
        start=end+1
    assert iso["decide_idx"]==[start] and len(spans)==len(order)
    torch.cuda.synchronize()
    t0=clock()
    run=model.lm(input_ids=torch.tensor([iso["ids"][:P]],device=tree.device),use_cache=True)
    init=run.past_key_values
    step=step_pool(row,tok,iso,run.last_hidden_state[0])
    assert init.get_seq_length()==P
    del run
    torch.cuda.synchronize()
    t1=clock()
    prep=prepare(tree,iso,order,init,P,spans)
    torch.cuda.synchronize()
    t2=clock()
    full=list(range(len(order)))
    query=read_decision(tree,prep,full)
    hs=prep.hidden_options
    logits=dict(tree=model.head(query,hs))
    torch.cuda.synchronize()
    t3=clock()
    other,context=independent(model,tok,iso,P,init,spans)
    logits.update(other)
    torch.cuda.synchronize()
    t4=clock()
    if row["split"]!="train":
        for name,k,damp in (("loop2",2,True),("loop4",4,True),("raw2",2,False)):
            logits[name]=model.head(read_decision(tree,prep,full,k,damp),hs)
    torch.cuda.synchronize()
    t5=clock()
    extra={}
    if check:
        ref,=tree.evaluate(prep,[order])
        delta=max(abs(x-y) for x,y in zip(ref["logits"].values(),logits["tree"].tolist(),strict=True))
        assert delta < 1e-5,delta
        extra["reference_max"]=delta
        again=read_decision(tree,prep,full)
        assert torch.equal(query,again)
        rev=read_decision(tree,prep,full[::-1],2)
        d=(model.head(rev,hs)-logits.get("loop2",model.head(read_decision(tree,prep,full,2),hs))).abs().max()
        extra["reverse_loop2_max"]=d.item()
        # Reconstruct a shorter input, recompute independent scores in reverse physical order.
        keep=full[1:][::-1]
        _,sub=encode_view(row,[order[i] for i in keep],tok,model)
        assert sub["ids"][:P]==iso["ids"][:P]
        sub_sp=[]
        s=P
        for j,end in zip(keep,sub["opt_idx"][0],strict=True):
            sub_sp.append(range(s,end+1))
            assert sub["ids"][s:end+1]==iso["ids"][spans[j].start:spans[j].stop]
            s=end+1
        rescored,_=independent(model,tok,sub,P,init,sub_sp)
        extra["delete_reverse_max"]={k:(z-other[k][keep]).abs().max().item() for k,z in rescored.items()}
    assert init.get_seq_length()==P
    values={name:z.float().tolist() for name,z in logits.items()}
    assert all(len(v)==len(order) for v in values.values())
    r=dict(qid=row["qid"],split=row["split"],order=order,logits=values,
        tokens=len(native["ids"]),hash=hashlib.sha256(json.dumps(native["ids"],separators=(",",":")).encode()).hexdigest(),
        seconds=[t1-t0,t2-t1,t3-t2,t4-t3,t5-t4],checks=extra)
    # Fixed trace memory and candidate endpoint representations. Never use labels here.
    features=torch.cat([step,hs,query[None],context[None]],0).cpu().half().numpy()
    assert np.isfinite(features).all()
    return r,features


def execute(a):
    from pathlib import Path
    path=Path(".")
    manifest=json.loads(Path("protocol.json").read_bytes())
    assert digest(Path(__file__))==manifest["extract"]
    assert digest(Path("inputs.jsonl"))==manifest["inputs"]
    inputs=read_jsonl(Path("inputs.jsonl"))
    assert len(inputs)==manifest["n"] and all(set(r)=={"qid","split","menu","instruction","state","question_id"} for r in inputs)
    rows=inputs[a.index::a.shards]
    print("loading",len(rows),flush=True)
    tok,model,tree,meta=load_model(a)
    import torch
    import numpy as np
    for k,v in manifest["checkpoint"].items():
        assert meta[k]==v,k
    suffix=f"{a.index:02}"
    output=path/f"part{suffix}.jsonl"
    features=path/f"hidden{suffix}"
    features.mkdir(exist_ok=True)
    signature=dict(n=len(rows),shards=a.shards,index=a.index,protocol=digest(Path("protocol.json")),meta=meta)
    head=output.with_suffix(".json")
    if head.exists():
        previous=json.loads(head.read_bytes())["identity"]
        for key in ("uuid","physical"):
            previous["meta"][key]=meta[key]
        assert previous==signature
    else:
        assert not output.exists()
        head.write_text(json.dumps(dict(identity=signature),indent=2))
    old=read_jsonl(output) if output.exists() else []
    for j,item in enumerate(old):
        assert item["qid"]==rows[j]["qid"] and item["feature_sha256"]==digest(features/item["file"])
    start=time.perf_counter()
    with torch.inference_mode(),output.open("a") as log:
        for j,row in enumerate(rows[len(old):],len(old)):
            result,values=example(row,model,tok,tree,check=(j in (0,1,9,24,39) or j%100==99))
            name=features/f"{j:05}.npy"
            np.save(name,values,allow_pickle=False)
            result.update(file=name.name,feature_sha256=digest(name))
            print(json.dumps(result,allow_nan=False),file=log,flush=True)
            if j<2 or j%10==9 or j+1==len(rows):
                print(j+1,len(rows),row["split"],row["qid"],round(time.perf_counter()-start,1),result["checks"],flush=True)
            if a.smoke: return
    head.write_text(json.dumps(dict(identity=signature,sha256=digest(output),rows=len(rows),
              peak_mib=torch.cuda.max_memory_allocated()/2**20),indent=2))
    print("complete",flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--root",required=True,type=Path)
    parser.add_argument("--gpu",required=True,type=int)
    parser.add_argument("--shards",type=int,default=3)
    parser.add_argument("--index",type=int,required=True)
    parser.add_argument("--smoke",action="store_true")
    parser.set_defaults(cpu=False,threads=2)
    a=parser.parse_args()
    assert 0<=a.index<a.shards
    with ExitStack() as stack:
        for name in (Path(f"part{a.index:02}.lock"),a.root/f".cache/p2_gpu{a.gpu}.lock"):
            f=stack.enter_context(name.open("a"))
            fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        assert not subprocess.check_output(["nvidia-smi","-i",str(a.gpu),"--query-compute-apps=pid","--format=csv,noheader"],text=True).strip()
        execute(a)
