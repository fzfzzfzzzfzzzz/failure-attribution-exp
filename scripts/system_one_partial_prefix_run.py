"""Score fixed, gold-blind token continuations before KEV's unchanged decision marker."""
import argparse
from collections import Counter
from contextlib import ExitStack
import hashlib
import json
import os
from pathlib import Path
import random
import sys
import time

from choice_response_models import open_model,sha
from system_one_recovery_native import gpu_free,insert,native_question,serialize


def lines(path):
    return list(map(json.loads,path.read_bytes().splitlines()))


def dump(path,obj):
    with path.open("x",encoding="utf8") as f:
        json.dump(obj,f,ensure_ascii=False,indent=2,allow_nan=False)


def ids_hash(ids):
    return hashlib.sha256(json.dumps(ids,separators=(",",":")).encode()).hexdigest()


def tensor_hash(t):
    return hashlib.sha256(t.detach().contiguous().cpu().float().numpy().tobytes()).hexdigest()


def key(row):
    return row["dataset"],row["qid"]


def validate(folder,protocol,panel_name):
    qs=lines(folder/"panel.jsonl")
    interventions=lines(folder/"interventions.jsonl")
    n=28 if panel_name=="archived" else 48
    if len(qs)!=n or len({key(q) for q in qs})!=n or len(interventions)!=2*n:
        raise ValueError("Wrong panel size")
    index={(key(r),r["budget"]):r for r in interventions}
    panel={key(q):q for q in qs}
    assert len(index)==2*n and set(index)=={(k,b) for k in panel for b in (32,96)}
    if protocol["conditions"]!=["none","own","donor","filler"] or protocol["budgets"]["primary_KEV_tokens"]!=96:
        raise ValueError("Frozen contract mismatch")
    for q in qs:
        if set(q)&{"gold","label","answerKey","state_values","rationale"}:
            raise ValueError("Answer-bearing public panel")
        for b in (32,96):
            r=index[key(q),b]
            if set(r)&{"gold","label","answerKey","state_values","rationale"}:
                raise ValueError("Answer-bearing intervention metadata")
            if (type(r["realized_tokens"])!=int or len(r["own_ids"])!=len(r["donor_ids"]) or
                    len(r["own_ids"])!=r["realized_tokens"] or not 0<=r["realized_tokens"]<=b):
                raise ValueError("Length mismatch")
            if r["donor_qid"]==q["qid"] or (q["dataset"],r["donor_qid"]) not in panel:
                raise ValueError("Expected another question from the same task")
    return qs,index


def make_native(q,tok,model):
    menu={c["id"]:c["text"] for c in q["candidates"]}
    enc=serialize(tok,model,q,native_question(q,menu))
    d,=enc["decide_idx"]
    assert enc["pos"]==list(range(d+1)) and enc["opt_idx"][0][-1]==d-1 and not enc["state_truncated"]
    return list(menu),enc


def amended(enc,ids):
    from kev.model import SERVE_MAX_BRANCH
    d,=enc["decide_idx"]
    r=insert(enc,len(ids),0)
    r["ids"][d:d+len(ids)]=ids
    if len(r["ids"])>SERVE_MAX_BRANCH:
        raise ValueError("Inserted prefix exceeds serving row limit")
    assert r["opt_idx"]==enc["opt_idx"] and r["ids"][:d]==enc["ids"][:d] and r["ids"][r["decide_idx"][0]:]==[enc["ids"][-1]]
    return r


def cached(model,enc,extra):
    import torch

    d,=enc["decide_idx"]
    it=amended(enc,extra)
    dev=next(model.lm.parameters()).device
    prefix=torch.tensor([enc["ids"][:d]],device=dev)
    tail=torch.tensor([it["ids"][d:]],device=dev)
    pref=model.lm(input_ids=prefix,position_ids=torch.arange(d,device=dev)[None],use_cache=True)
    opts=pref.last_hidden_state[0,enc["opt_idx"][0]].float()
    out=model.lm(input_ids=tail,position_ids=torch.arange(d,d+tail.shape[1],device=dev)[None],
                 past_key_values=pref.past_key_values,use_cache=True)
    if out.past_key_values.get_seq_length()!=len(it["ids"]):
        raise ValueError("Wrong mixed-cache length")
    state=out.last_hidden_state[0,-1].float()
    z=model.head(state,opts)
    return z,opts,state,it


def reference(model,enc,extra):
    """Independent direct concatenated native forward with no split cache."""
    import torch

    it=amended(enc,extra)
    dev=next(model.lm.parameters()).device
    ids=torch.tensor([it["ids"]],device=dev)
    pos=torch.tensor([it["pos"]],device=dev)
    state=model.lm(input_ids=ids,position_ids=pos,attention_mask=torch.ones_like(ids),use_cache=False).last_hidden_state[0]
    h=state[it["opt_idx"][0]].float(); q=state[it["decide_idx"][0]].float()
    z=model.head(q,h)
    official,=model.forward(it)
    return z,h,q,official


def compare(model,enc,extra):
    torch=__import__("torch")
    z,h,q,_=cached(model,enc,extra)
    ref,rh,rq,native=reference(model,enc,extra)
    def diff(x,y):return float((x-y).abs().max())
    return dict(logits_max_delta=diff(z,ref),same_argmax=bool(z.argmax()==ref.argmax()),
                key_hidden_max_delta=diff(h,rh),projected_key_max_delta=diff(model.head.k(h),model.head.k(rh)),
                query_hidden_max_delta=diff(q,rq),normalized_query_cosine=torch.nn.functional.cosine_similarity(q,rq,dim=0).item(),
                manual_to_official_full_forward_delta=diff(ref,native),cached_logits=z.tolist(),full_native_logits=native.tolist())


def audit_case_selection(qs,index):
    selected=[]
    for ds in sorted(set(q["dataset"] for q in qs)):
        pool=sorted((q for q in qs if q["dataset"]==ds),key=lambda q:(-index[key(q),96]["realized_tokens"],q["qid"]))
        selected.append(pool[0])
    return selected


def execute(args):
    protocol=json.loads(args.protocol.read_bytes())
    qs,index=validate(args.inputs,protocol,args.panel)
    args.out.mkdir(parents=True,exist_ok=False)
    inputs={"panel":sha(args.inputs/"panel.jsonl"),"interventions":sha(args.inputs/"interventions.jsonl")}
    import torch

    subset=audit_case_selection(qs,index)
    # Validate full-state mixed-cache continuation beyond a single token on the exact architecture in FP32.
    fp32_checks=[]
    gpu_free(args.gpu)
    with open_model("tree",root=Path.cwd(),gpu=args.gpu,dtype="fp32") as ref,torch.inference_mode():
        for q in subset:
            order,enc=make_native(q,ref.tok,ref.tree.model)
            for condition,extra in (("none",[]),("own",index[key(q),96]["own_ids"])):
                x=compare(ref.tree.model,enc,extra)
                fp32_checks.append(dict(dataset=q["dataset"],qid=q["qid"],condition=condition,length=len(extra),**x))
    del ref
    import gc
    gc.collect()
    torch.cuda.empty_cache()
    dump(args.out/"fp32_parity.json",fp32_checks)
    if any(x["logits_max_delta"]>=.01 or x["manual_to_official_full_forward_delta"]>=1e-5 for x in fp32_checks):
        raise RuntimeError("Reference FP32 cache or native head parity failed")
    with open_model("tree",root=Path.cwd(),gpu=args.gpu,dtype="bf16") as runner,torch.inference_mode(),ExitStack() as stack:
        model=runner.tree.model; tok=runner.tok
        period=tok.encode(".",add_special_tokens=False)
        if len(period)!=1:
            raise ValueError("Expected a single neutral filler token")
        forbidden=set(tok.all_special_ids)
        for r in index.values():
            for ids in (r["own_ids"],r["donor_ids"]):
                if any(type(i)!=int or i<0 or i>=model.lm.config.vocab_size or i in forbidden for i in ids):
                    raise ValueError("Out-of-range or special ID in visible prefix")
        bf16_checks=[]
        for q in subset:
            _,enc=make_native(q,tok,model)
            r=index[key(q),96]
            for cond,extra in (("none",[]),("own",r["own_ids"]),("donor",r["donor_ids"]),("filler",period*len(r["own_ids"]))):
                bf16_checks.append(dict(dataset=q["dataset"],qid=q["qid"],condition=cond,length=len(extra),
                                        **compare(model,enc,extra)))
        dump(args.out/"bf16_parity.json",bf16_checks)
        source={p.name:sha(p) for p in (Path(__file__),Path(sys.modules[serialize.__module__].__file__),Path(sys.modules[open_model.__module__].__file__))}
        dump(args.out/"settings.json",dict(inputs=inputs,protocol_sha256=sha(args.protocol),code=source,
            memory="Every individual condition independently prefills the exact same native IDs through the last option. Keys from this prefill. Native decision runs on the supplied IDs plus its marker, sharing that hybrid cache. No gold IDs passed to model.",
            latency="Warm GPU, singleton per condition; synchronized clock from serialization through resident reader score and CPU logits/probabilities. Includes prefix prefill and suffix computation in every record, excludes cached external teacher production, disk IO, hashing and parity instrumentation.",
            precision=runner.metadata,physical_gpu=args.gpu,budget_conditions=protocol["conditions"],period_id=period[0],argv=sys.argv))
        calls=[]
        def observe(mod,args,kw):
            calls.append(tuple(kw["input_ids"].shape))
        stack.callback(model.lm.register_forward_pre_hook(observe,with_kwargs=True).remove)
        dest=args.out/"predictions.jsonl"
        with dest.open("x",encoding="utf8") as output:
            for i,q in enumerate(qs):
                baseline=None; option_reference=None; key_reference=None; allbytes={}
                treatments=[(b,c) for b in (32,96) for c in ("none","own","donor","filler")]
                # A stable, label-blind order balances warm GPU timing, preserving one group per question.
                random.Random(f"partial-prefix-reader-v1|{q['dataset']}|{q['qid']}").shuffle(treatments)
                for b,cond in treatments:
                    r=index[key(q),b]
                    n=r["realized_tokens"]
                    extra={"none":[],"own":r["own_ids"],"donor":r["donor_ids"],"filler":period*n}[cond]
                    calls.clear()
                    torch.cuda.synchronize()
                    torch.cuda.reset_peak_memory_stats()
                    t=time.perf_counter()
                    order,enc=make_native(q,tok,model)
                    z,h,_,it=cached(model,enc,extra)
                    zv=z.tolist()
                    probs=z.softmax(-1).tolist()
                    prediction=order[zv.index(max(zv))]
                    torch.cuda.synchronize()
                    sec=time.perf_counter()-t
                    pk=model.head.k(h)
                    if option_reference is None:
                        option_reference=h.clone()
                        key_reference=pk.clone()
                    # Validate immutable hidden/key rows for *every* intervention, not only a smoke subset.
                    if not torch.equal(h,option_reference) or not torch.equal(pk,key_reference):
                        raise RuntimeError("Candidate keys changed inside an intervention family")
                    d,=enc["decide_idx"]
                    assert calls==[(1,d),(1,len(extra)+1)]
                    if not extra:
                        if baseline is None: baseline=zv
                        if zv!=baseline:raise RuntimeError("Repeated zero continuation differs")
                    old=allbytes.setdefault(tuple(extra),zv)
                    if old!=zv:raise RuntimeError("Identical token stream returned different scores")
                    meta=dict(dataset=q["dataset"],qid=q["qid"],budget=b,condition=cond,order=order,
                        prediction=prediction,logits=dict(zip(order,zv,strict=True)),probabilities=dict(zip(order,probs,strict=True)),
                        input_tokens=len(it["ids"]),base_input_tokens=len(enc["ids"]),output_tokens=0,
                        realized_tokens=len(extra),matched_tokens=n,donor_qid=r["donor_qid"],extra_ids_sha256=ids_hash(extra),
                        physical_ids_sha256=ids_hash(it["ids"]),native_ids_sha256=ids_hash(enc["ids"]),
                        candidate_positions=enc["opt_idx"][0],candidate_keys_sha256=tensor_hash(pk),candidate_hidden_sha256=tensor_hash(h),
                        original_decision_position=d,decision_position=it["decide_idx"][0],forwards=2,forward_shapes=list(calls),
                        peak_cuda_mib=torch.cuda.max_memory_allocated()/2**20,seconds=sec)
                    output.write(json.dumps(meta,ensure_ascii=False,allow_nan=False)+"\n")
                output.flush()
                if i%8==0:print("groups",i+1,len(qs),flush=True)
        dump(args.out/"complete.json",dict(n=len(qs),rows=8*len(qs),all_condition_candidate_hidden_and_keys_bit_equal=True,
            reader_sha=sha(dest),fp32_max_logit_delta=max(r["logits_max_delta"] for r in fp32_checks),
            bf16_max_logit_delta=max(r["logits_max_delta"] for r in bf16_checks),baseline_none_reproducible=True,
            input_hashes=inputs))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--protocol",type=Path,required=True)
    p.add_argument("--panel",choices=("archived","blind"),required=True)
    p.add_argument("--inputs",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--gpu",type=int,default=3)
    args=p.parse_args()
    os.environ["CUDA_VISIBLE_DEVICES"]=str(args.gpu)
    execute(args)
