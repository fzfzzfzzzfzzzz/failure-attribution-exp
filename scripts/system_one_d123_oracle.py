"""Bounded development-only oracle: provide one ancestor state to the frozen single-pass M0."""
import argparse
from collections import Counter
from contextlib import ExitStack
import hashlib
import json
import os
from pathlib import Path
import sys
import time


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def rows(path):
    return list(map(json.loads,path.read_bytes().splitlines()))


def write(path,obj):
    with path.open("x",encoding="utf8") as f:
        f.write(json.dumps(obj,indent=2,ensure_ascii=False,allow_nan=False)+"\n")


def prepare(args):
    from system_one_d123_data import execute

    dev=rows(args.public/"dev.jsonl")
    chosen=[q for q in dev if q["depth"] in (4,8)]
    assert len(chosen)==64 and all(q["split"]=="dev" and q["variant"]=="original" for q in chosen)
    args.out.mkdir(exist_ok=False,parents=True)
    write(args.out/"design.json",dict(dev_sha256=sha(args.public/"dev.jsonl"),
        arithmetic="execution from visible operation_lines via independent reference interpreter system_one_d123_data.execute",
        selection="all 32 depth-4 + 32 depth-8 dev originals; no correctness selection; [1,2,3] or [1,4,7] ordinal positions on final dependency path of length 4 or 8; omit terminal and initializer",
        perturb="correct digit; wrong=(digit+1+[hash mod 9]) mod 10; irrelevant lexicographically first unused upper-case register and independent hash-mod-10 digit, reused across three pairs",
        template="append one identical-format line after the question; verify exact admitted token count and all decision/candidate positions across the seven hinted arms per question",
        inference="single frozen unmerged KEV M0, BF16 backbone, FP32 pointer. All eight arms rerun individually, one backbone pass per item/arm. Correct/wrong/irrelevant hints are diagnostic-only.",
        code_sha256=sha(Path(__file__)),executor_sha256=sha(Path(sys.modules[execute.__module__].__file__))))
    def hashed(x):return int(hashlib.sha256(x.encode()).hexdigest(),16)
    with (args.out/"inputs.jsonl").open("x",encoding="utf8") as f:
        for q in chosen:
            assert not set(q)&{"gold","answerKey","state_values","final_value"}
            trace,_,path=execute(q["operation_lines"])
            ordinal=[1,2,3] if q["depth"]==4 else [1,4,7]
            assert len(path)==q["depth"] and path[-1]==8
            used=[line[0] for line in q["operation_lines"]]
            unrelated=next(c for c in "ABCDEFGHIJKLMNOPQRSTUVWXYZ" if c not in used)
            irreldigit=hashed("irrelevant|"+q["qid"])%10
            values=[("none",None,None,None,None),("irrelevant",None,None,unrelated,irreldigit)]
            for level,ord_ in zip(("early","middle","late"),ordinal):
                t=path[ord_-1]
                assert 0<t<8 and ord_<q["depth"]
                vv=trace[t]
                wrong=(vv+1+hashed("wrong|"+q["qid"]+"|"+str(t))%9)%10
                assert wrong!=vv
                values.extend([(f"true_{level}",ord_,t,used[t],vv),(f"wrong_{level}",ord_,t,used[t],wrong)])
            for mode,ord_,t,var,value in values:
                txt="" if mode=="none" else f"\nIntermediate result: {var} = {value}."
                ex=dict(q,oracle_arm=mode,target_path_rank=ord_,target_program_step=t,hint=txt,evidence=q["evidence"]+txt)
                f.write(json.dumps(ex,ensure_ascii=False,allow_nan=False)+"\n")


def collect(args):
    from system_one_d123_features import Extractor,load,prepare as encode

    import torch
    with ExitStack() as stack:
        tok,model,identity=load(args.gpu,stack)
        inputs=rows(args.out/"inputs.jsonl"); assert len(inputs)==512
        runner=Extractor(model); calls=[]
        handle=model.lm.register_forward_pre_hook(lambda m,a,k:calls.append(tuple(k["input_ids"].shape)),with_kwargs=True)
        stack.callback(handle.remove)
        runner.run([encode(inputs[0],tok,model)],"native")
        torch.cuda.synchronize()
        calls.clear()
        with (args.out/"predictions.jsonl").open("x",encoding="utf8") as f:
            for offset in range(0,len(inputs),8):
                group=inputs[offset:offset+8]
                assert len({q["qid"] for q in group})==1
                seen_positions=set()
                for q in group:
                    assert not set(q)&{"gold","answerKey","state_values","final_value"}
                    torch.cuda.synchronize()
                    t=time.perf_counter()
                    it=encode(q,tok,model)
                    n=len(it.enc["ids"])
                    if q["oracle_arm"]!="none":
                        seen_positions.add((n,it.enc["state_tokens"],tuple(it.enc["opt_idx"][0]),it.enc["decide_idx"][0]))
                    count=len(calls)
                    scores,_,_=runner.run([it],"native")
                    vals=scores[0].tolist()
                    torch.cuda.synchronize()
                    assert len(calls)==count+1 and calls[-1]==(1,n)
                    row={k:q[k] for k in ("dataset","qid","depth","oracle_arm","target_path_rank","target_program_step","hint")}
                    row.update(order=it.order,logits=vals,prediction=it.order[vals.index(max(vals))],
                               input_tokens=n,seconds=time.perf_counter()-t,backbone_calls=1,
                               candidate_positions=it.enc["opt_idx"][0],decision_position=it.enc["decide_idx"][0])
                    f.write(json.dumps(row,ensure_ascii=False,allow_nan=False)+"\n")
                assert len(seen_positions)==1, (q["qid"],seen_positions)
                f.flush()
        write(args.out/"complete.json",dict(inputs=sha(args.out/"inputs.jsonl"),predictions=sha(args.out/"predictions.jsonl"),
              n=len(inputs),backbone_calls=len(calls),inputs_per_question=8,same_positions_for_all_hinted=True,
              device=identity,command=sys.argv))


def score(args):
    from scipy.stats import binomtest

    assert sha(args.out/"predictions.jsonl")==json.loads((args.out/"complete.json").read_bytes())["predictions"]
    gold={r["qid"]:set(r["gold"]) for r in rows(args.public/"labels/dev.jsonl")}
    data=rows(args.out/"predictions.jsonl")
    table={}
    for r in data:
        assert r["oracle_arm"] not in table.setdefault(r["qid"],{})
        table[r["qid"]][r["oracle_arm"]]=r
    assert len(table)==64 and all(len(g)==8 for g in table.values())
    native={r["qid"]:r for r in rows(args.public/"train/predictions/dev/synth_M0_s0.jsonl")}
    controls=sum(v["none"]["prediction"]==native[k]["prediction"] for k,v in table.items())
    def accuracy(ids,m):return sum(table[k][m]["prediction"] in gold[k] for k in ids)
    def pair(ids,a,b):
        v=[(int(table[k][a]["prediction"] in gold[k]),int(table[k][b]["prediction"] in gold[k])) for k in ids]
        w=sum(y>x for x,y in v); l=sum(x>y for x,y in v)
        return dict(first=a,second=b,fixed=w,harmed=l,net=(w-l)/len(ids),exact_p=float(binomtest(w,w+l).pvalue) if w+l else 1.)
    summary={}
    for depth in ("all",4,8):
        ids=[k for k,g in table.items() if depth=="all" or g["none"]["depth"]==depth]
        order=("none","irrelevant","true_early","wrong_early","true_middle","wrong_middle","true_late","wrong_late")
        pp=[pair(ids,prefix+level,"true_"+level) for prefix in ("wrong_",) for level in ("early","middle","late")]
        pp+=[pair(ids,ctrl,"true_"+level) for ctrl in ("none","irrelevant") for level in ("early","middle","late")]
        pp+=[pair(ids,"true_early","true_middle"),pair(ids,"true_middle","true_late"),pair(ids,"true_early","true_late")]
        summary[str(depth)]=dict(n=len(ids),correct={m:accuracy(ids,m) for m in order},paired=pp)
    write(args.out/"summary.json",dict(scored_run_sha=sha(args.out/"predictions.jsonl"),dev_labels_sha=sha(args.public/"labels/dev.jsonl"),
        fresh_none_vs_cached_M0=dict(same=controls,n=len(table)),outcomes=summary,
        scope="Program-generated hints only, deployment never observes these values. The fixed irrelevant register is absent from the program; it matches token length, not semantic register relevance. P-values exploratory/unadjusted."))
    print(json.dumps({k:v["correct"] for k,v in summary.items()}),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=["prepare","collect","score"])
    p.add_argument("--public",required=True,type=Path)
    p.add_argument("--out",required=True,type=Path)
    p.add_argument("--gpu",type=int,default=3)
    a=p.parse_args()
    if a.action=="prepare":prepare(a)
    elif a.action=="collect":
        os.environ["CUDA_VISIBLE_DEVICES"]=str(a.gpu)
        collect(a)
    else:score(a)
