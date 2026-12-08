"""Single frozen KEV encoding with optional layer taps for D1 and final memory for D2/D3.

Run from the original KEV project on lab158. No label file is opened.
"""
import argparse
from collections import Counter
from contextlib import ExitStack
from dataclasses import dataclass
import fcntl
import hashlib
import json
import os
from pathlib import Path
import socket
import sys
import time

from system_one_recovery_native import gpu_free, native_question, serialize

ROOT=Path.cwd()
RUN=ROOT/"results/system_one_d123_20261202"
CACHE=Path("/data/fangc/outputs/system_one_d123_20261202/cache")
LAYERS=[0,8,16,24,32]


def sha(p):
    h=hashlib.sha256()
    with p.open("rb") as f:
        while block:=f.read(1048576): h.update(block)
    return h.hexdigest()


def jsonline(r):
    return json.dumps(r,ensure_ascii=False,allow_nan=False)


def immutable_json(p,r):
    s=jsonline(r)+"\n"
    if p.exists():
        assert p.read_text()==s
        return
    with p.open("x",encoding="utf8") as f: f.write(s)


def read(path):
    return [json.loads(s) for s in path.read_text(encoding="utf8").splitlines()]


def load(gpu,stack):
    from system_one_recovery_native import ROOT as resident
    assert resident==ROOT
    hf=ROOT/".cache/huggingface"
    os.environ.update(CUDA_VISIBLE_DEVICES=str(gpu),HF_HOME=str(hf),HF_HUB_CACHE=str(hf/"hub"),
                      HF_HUB_OFFLINE="1",TRANSFORMERS_OFFLINE="1",OMP_NUM_THREADS="2")
    sys.path[:0]=[str(ROOT/"vendor/kev"),str(ROOT/"scripts")]
    import torch
    from kev.checkpoint import Checkpoint,LoadOptions
    from kev_mcq_deletion_run import REVISION,WEIGHTS
    ckdir=hf/"hub/models--jaredpalmer--kev-4b/snapshots"/REVISION
    assert {k:sha(ckdir/k) for k in WEIGHTS}==WEIGHTS
    f=stack.enter_context((ROOT/f".cache/p2_gpu{gpu}.lock").open("a"))
    fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
    phys=gpu_free(gpu)
    ck=Checkpoint(str(ckdir))
    torch.set_num_threads(2)
    torch.manual_seed(42)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    tok,model=ck.load("cuda",LoadOptions(dtype=torch.bfloat16,merge=False,attn="sdpa",temperature=1.,
                                         backend="torch",cuda_graphs=False,fused=False))
    model.eval().requires_grad_(False)
    assert model.hybrid and not model.option_isolation and len(model.lm.get_base_model().layers)==32
    stack.enter_context(torch.inference_mode())
    return tok,model,dict(gpu=phys,host=socket.gethostname(),dtype=model.dtype,head_dtype=str(model.head.q.weight.dtype),
                          layers=LAYERS,base=ck.meta.base,base_revision=ck.meta.base_revision,kev_revision=REVISION,
                          weights=WEIGHTS,torch=str(torch.__version__),cuda=torch.version.cuda,source_sha256=sha(Path(__file__)))


@dataclass
class Input:
    q:dict
    enc:dict
    order:list
    spans:list
    lines:list


def prepare(q,tok,model):
    from kev.model import _SPECIAL_RE
    assert not (set(q)&{"gold","gold_id","gold_ids","answer","answerKey","target_states","state_values","rationale"})
    menu={r["id"]:r["text"] for r in q["candidates"]}
    assert len(menu)==len(q["candidates"])
    enc=serialize(tok,model,q,native_question(q,menu))
    assert enc["decide_idx"]==[len(enc["ids"])-1] and len(enc["opt_idx"])==1
    evidence=_SPECIAL_RE.sub(r"<¦\1¦>",q["evidence"])
    S=enc["state_tokens"]
    if q.get("operation_lines"):
        lines=q["operation_lines"]
        assert len(lines)==9 and len(set(lines))==len(lines)
        tokenized=tok(evidence,add_special_tokens=False,return_offsets_mapping=True)
        assert enc["ids"][1:S]==tokenized.input_ids
        char_cursor=0
        spans=[]
        for line in lines:
            start=evidence.index(line,char_cursor)
            end=start+len(line)
            js=[j+1 for j,(a,b) in enumerate(tokenized.offset_mapping) if a<end and b>start]
            assert js and not evidence[end:tokenized.offset_mapping[js[-1]-1][1]].strip()
            assert not spans or spans[-1][1]<js[0]
            spans.append((js[0],js[-1]))
            char_cursor=end
    else:
        n=min(8,S-1)
        assert n>=1
        ends=[((i+1)*(S-1)+n-1)//n for i in range(n)]
        spans=list(zip([1]+[j+1 for j in ends[:-1]],ends,strict=True))
        lines=[]
    assert all(0<a<=b<S for a,b in spans)
    return Input(q,enc,list(menu),spans,lines)


class Extractor:
    """Attach read-only taps; retain selected token rows only, and score by the unchanged model head."""
    def __init__(self,model):
        self.model=model
        self.trunk=model.lm.get_base_model()

    def run(self,items,mode="all"):
        import torch
        assert mode in ("all","last","native")
        # The native forward_batch may divide rows into chunks above its 16k-token admission budget.
        # The outer chunker guarantees a single backbone call, regardless of padding.
        assert len(items)*max(len(i.enc["ids"]) for i in items)<=16384 or len(items)==1
        # Native-only deployment needs no endpoint schedule or logit transformation.
        if mode=="native":
            result=self.model.forward_batch([i.enc for i in items])
            return [v[0] for v in result], [],1
        selected=[[i.enc["decide_idx"][0],*i.enc["opt_idx"][0],*[hi for _,hi in i.spans]] for i in items]
        flat_batch=torch.tensor([b for b,row in enumerate(selected) for _ in row],device="cuda")
        flat_pos=torch.tensor([p for row in selected for p in row],device="cuda")
        taps={}
        calls=[]
        def collect(h,idx):
            taps[idx]=h[flat_batch,flat_pos].to(torch.bfloat16)
        def source(mod,args,h):
            collect(h,0)
            offset=0
            for idx,it in enumerate(items):
                mem=offset+1+len(it.order)
                for j,(a,b) in enumerate(it.spans):
                    taps[0][mem+j]=h[idx,a:b+1].float().mean(0).to(h.dtype)
                offset+=len(selected[idx])
        def block(idx):
            def hook(mod,args,out):
                collect(out[0] if isinstance(out,tuple) else out,idx)
            return hook
        def final(mod,args,kw,out):
            calls.append(list(kw["input_ids"].shape))
            collect(out.last_hidden_state,32)
        with ExitStack() as stack:
            if mode=="all":
                stack.callback(self.trunk.embed_tokens.register_forward_hook(source).remove)
                for idx in LAYERS[1:-1]:
                    stack.callback(self.trunk.layers[idx-1].register_forward_hook(block(idx)).remove)
            stack.callback(self.model.lm.register_forward_hook(final,with_kwargs=True).remove)
            result=self.model.forward_batch([i.enc for i in items])
        assert len(calls)==1 and calls[0]==[len(items),max(len(i.enc["ids"]) for i in items)]
        levels=LAYERS if mode=="all" else [32]
        flat=torch.stack([taps[idx] for idx in levels])
        offset=0
        feats=[]
        for idx,it in enumerate(items):
            k=len(it.order)
            stop=offset+len(selected[idx])
            m=flat[:,offset+1+k:stop,:]
            c=flat[:,offset+1:offset+1+k,:]
            d=flat[:,offset,:]
            assert (len(levels),len(it.spans),2560)==m.shape
            z=result[idx][0]
            feats.append(dict(memory=m,candidates=c,decision=d,native_logits=z))
            offset=stop
        return [v[0] for v in result],feats,len(calls)


def batches(items,n,max_tokens):
    batch=[]
    longest=0
    for it in items:
        size=max(longest,len(it.enc["ids"]))
        if batch and (len(batch)>=n or (len(batch)+1)*size>max_tokens):
            yield batch
            batch=[]
            longest=0
        batch.append(it)
        longest=max(longest,len(it.enc["ids"]))
    if batch: yield batch


def describe(it):
    q=it.q
    return dict(dataset=q["dataset"],qid=q["qid"],split=q["split"],base_id=q.get("base_id",q["qid"]),
                variant=q.get("variant","original"),group=q.get("group",q.get("base_id",q["qid"])),depth=q.get("depth"),
                order=it.order,tokens=len(it.enc["ids"]),decision_position=it.enc["decide_idx"][0],
                candidate_positions=it.enc["opt_idx"][0],memory_positions=[b for a,b in it.spans],
                memory_spans=it.spans,memory_lines=it.lines,memory_line_numbers=list(range(len(it.spans))),
                layers=LAYERS)


def finish_split(out,input_path,shards):
    name=out.name
    # Shared immutable finalization by the last worker; nonblocking if another finalizer is running.
    with (out/"merge.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        parts=[out/f"worker_{i}.json" for i in range(shards)]
        if any(not p.is_file() for p in parts): return
        expected={(q["dataset"],q["qid"]) for q in read(input_path)}
        sources=set()
        found=set()
        manifests=[]
        for p in parts:
            m=json.loads(p.read_text())
            assert m["inputs_sha256"]==sha(input_path)
            sources.add(m["identity"]["source_sha256"])
            summary=out/m["row_index"]
            assert sha(summary)==m["index_sha256"]
            for row in read(summary):
                key=row["dataset"],row["qid"]
                assert key not in found
                found.add(key)
            manifests.extend(m["chunks"])
        assert found==expected and len(sources)==1
        immutable_json(out/"complete.json",dict(split=name,n_rows=len(found),inputs_sha256=sha(input_path),
                       chunks=manifests,code=next(iter(sources)),workers=shards))


def worker(args):
    import importlib.metadata
    with ExitStack() as stack:
        tok,model,identity=load(args.gpu,stack)
        import torch
        identity.update(transformers=importlib.metadata.version("transformers"),peft=importlib.metadata.version("peft"))
        extractor=Extractor(model)
        for split in args.splits:
            path=args.public/f"{split}.jsonl"
            out=args.cache/split
            out.mkdir(exist_ok=True,parents=True)
            if (out/f"worker_{args.index}.json").exists():
                finish_split(out,path,args.shards)
                continue
            rows=read(path)[args.index::args.shards]
            items=[prepare(q,tok,model) for q in rows]
            items.sort(key=lambda i:(len(i.enc["ids"]),i.q["dataset"],i.q["qid"]))
            index=out/f"rows_{args.index}.jsonl"
            data=[]
            sizes=[]
            ids=[]
            records=[]
            start=time.perf_counter()
            def flush():
                if not data: return
                output=out/f"w{args.index}_{len(ids):04}.pt"
                if output.exists(): raise FileExistsError(output)
                temp=output.with_suffix(".pending")
                with temp.open("xb") as f: torch.save(data,f)
                temp.rename(output)
                ids.append(dict(name=output.name,n=len(data),bytes=output.stat().st_size,sha256=sha(output)))
                data.clear()
            for group in batches(items,args.batch,args.max_tokens):
                logits,features,actual=extractor.run(group)
                assert actual==1
                sizes.append([len(group),max(len(i.enc["ids"]) for i in group)])
                for it,z,feat in zip(group,logits,features,strict=True):
                    row=describe(it)
                    data.append(dict(row,**{k:v.contiguous().cpu() for k,v in feat.items()}))
                    native=z.tolist()
                    records.append(dict(dataset=row["dataset"],qid=row["qid"],base_id=row["base_id"],
                                   split=row["split"],variant=row["variant"],tokens=row["tokens"],order=row["order"],
                                   memory_positions=row["memory_positions"],native_logits=native,
                                   prediction=row["order"][native.index(max(native))],batch_shape=sizes[-1]))
                if len(data)>=32: flush()
            flush()
            with index.open("x",encoding="utf8") as f:
                for row in records: f.write(jsonline(row)+"\n")
            immutable_json(out/f"worker_{args.index}.json",dict(identity=identity,inputs_sha256=sha(path),
                    chunks=ids,row_index=index.name,index_sha256=sha(index),shapes=sizes,rows=len(records),
                    seconds=time.perf_counter()-start,argv=sys.argv))
            finish_split(out,path,args.shards)
            print(split,len(records),round(time.perf_counter()-start,2),out,flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--gpu",type=int,required=True)
    cli.add_argument("--index",type=int,required=True)
    cli.add_argument("--shards",type=int,default=2)
    cli.add_argument("--batch",type=int,default=8)
    cli.add_argument("--max-tokens",type=int,default=4096)
    cli.add_argument("--public",type=Path,default=RUN)
    cli.add_argument("--cache",type=Path,default=CACHE)
    cli.add_argument("--splits",nargs="+",required=True)
    worker(cli.parse_args())
