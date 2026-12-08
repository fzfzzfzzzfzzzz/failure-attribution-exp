"""Preserve frozen evaluation items and replace training witnesses that collide under commutation."""
from collections import Counter, defaultdict
from fractions import Fraction as F
import json
from pathlib import Path
import random

from system_one_value_probe_data import (OUT, SCHEMAS, canonical, decimal, digest, evaluate, ident,
                                         lines, number_mentions, presented, serialize, witnesses, write)


STRICT=OUT/"strict"


def arithmetic_key(family, arguments):
    a=tuple(map(F,arguments))
    if family in ("worker_days","bananas_needed"):
        return ("product_plus",*sorted(a[:2]),a[2])
    if family=="first_interest":
        return (family,*sorted(a))
    return (family,*canonical(family,a))


def source_keys():
    # Compound vs simple presentation for the opening interval is the same annual
    # calculation. An absent shift, backup, break or second payment contributes zero.
    equivalents={
      "downhill_speed":[(7,1),(6,1)],
      "worker_days":[(6,8,0),(6,10,0)],
      "first_interest":[(8000,5,6),(8000,0,6)],
      "undiscounted_cost":[(120,0,F(25,4)),(120,0,F(300,43))],
      "bananas_needed":[(9,1,0),(9,1,3)],
      "graduates_without_degree":[(24,0,2,3),(24,0,5,3)],
      "machine_minutes":[(1,0,0),(F(4,3),0,0)],
      "candy_offset":[(2,4,2),(2,4,-6)]}
    return {arithmetic_key(f,a) for f,vals in equivalents.items() for a in vals}


def pool(family,v):
    yield from witnesses(family,v)
    if family=="bananas_needed":
        # Packed half bananas are physically possible; the whole order and all
        # spare/guest counts remain integral. Used only if integer witnesses run out.
        for guests in range(2,26,2):
            for each in (F(1,2),F(3,2),F(5,2)):
                spare=v-guests*each
                if spare.denominator==1 and 0<=spare<=20:
                    yield guests,each,spare
    if family=="worker_days":
        for a in range(1,32):
            for b in range(1,18):
                extra=v-a*b
                if 0<=extra<=25:
                    yield a,b,extra


def train_case(row):
    family=row["quantity"]
    tid=int(row["template_id"][-1])
    v=F(row["value_num"],row["value_den"])
    args=list(map(F,row["arguments"]))
    rep,=[rep for rep in range(10) if presented(family,tid,rep,"derived",v,args)==row["derived_stem"]]
    return family,tid,rep,v


def freeze():
    ledger=lines(OUT/"paired_ledger.jsonl")
    source=source_keys()
    dev={arithmetic_key(r["quantity"],r["arguments"]) for r in ledger if r["split"]=="dev"}
    used=source|dev
    retain,replace=[],[]
    for row in ledger:
        if row["split"]!="train":
            retain.append(row)
            continue
        key=arithmetic_key(row["quantity"],row["arguments"])
        if key in used:
            replace.append(row)
        else:
            retain.append(row)
            used.add(key)
    rng=random.Random(2026120304)
    operand_targets=defaultdict(set)
    for row in retain:
        if row["split"]=="train":
            for i,val in enumerate(row["arguments"]):
                operand_targets[row["quantity"],i,F(val)].add(F(row["value_num"],row["value_den"]))
    changes=[]
    for row in replace:
        family,tid,rep,v=train_case(row)
        candidates={}
        for raw in pool(family,v):
            args=tuple(map(F,raw))
            key=arithmetic_key(family,args)
            if v in args or key in used or key in candidates:continue
            text=presented(family,tid,rep,"derived",v,args)
            if v not in number_mentions(text):
                candidates[key]=args
        assert candidates,(row["quantity"],v,row["template_id"])
        items=list(candidates.items())
        rng.shuffle(items)
        # Preserve whole-number cases if possible and discourage a one-argument code.
        def rank(item):
            args=item[1]
            integral=all(x.denominator==1 for x in args) if family=="bananas_needed" else True
            reused=sum(bool(operand_targets[family,i,x]-{v}) for i,x in enumerate(args))
            return integral,reused
        key,args=max(items,key=rank)
        assert evaluate(family,args)==v
        used.add(key)
        for i,x in enumerate(args):
            operand_targets[family,i,x].add(v)
        stem=presented(family,tid,rep,"derived",v,args)
        assert presented(family,tid,rep,"direct",v,args)==row["direct_stem"]
        instance=ident("i",family,[decimal(x) for x in canonical(family,args)])
        pair=ident("p",family,instance)
        retain.append(dict(row,arguments=[decimal(x) for x in args],derived_stem=stem,instance_id=instance,pair_id=pair))
        changes.append(dict(quantity=family,value=float(v),old_pair=row["pair_id"],new_pair=pair,
                            old_derived=ident("v",row["derived_stem"]),new_derived=ident("v",stem)))

    train=[r for r in retain if r["split"]=="train"]
    keys=[arithmetic_key(r["quantity"],r["arguments"]) for r in train]
    assert len(train)==len(keys)==len(set(keys))==480 and not set(keys)&(dev|source)
    assert {r["instance_id"] for r in retain if r["split"]!="train"}=={r["instance_id"] for r in ledger if r["split"]!="train"}
    seen=set()
    labels=[];public=[]
    for row in retain:
        item={k:v for k,v in row.items() if k not in {"arguments","direct_stem","derived_stem","source_derivation"}}
        value=F(row["value_num"],row["value_den"])
        for mod in ("direct","derived"):
            text=row[mod+"_stem"]
            if mod=="direct":assert value in number_mentions(text)
            else:assert value not in number_mentions(text)
            opaque=ident("v",text)
            assert opaque not in seen
            seen.add(opaque)
            public.append(dict(opaque_id=opaque,evidence=text))
            labels.append(dict(item,opaque_id=opaque,modality=mod))
    assert all(n==5 for n in Counter((r["quantity"],r["value"],r["template_id"]) for r in train).values())
    random.Random(30012026).shuffle(public)
    frozen={name:d for name,d in (("public.jsonl",public),("labels.jsonl",labels),("paired_ledger.jsonl",retain),("train_changes.jsonl",changes))}
    for name,data in frozen.items():write(STRICT/name,serialize(data))
    write(STRICT/"source_screen.jsonl",(OUT/"source_screen.jsonl").read_bytes())
    old_labels={r["opaque_id"]:r for r in lines(OUT/"labels.jsonl")}
    for r in labels:
        if r["split"]!="train":assert r==old_labels[r["opaque_id"]]
    unique_dev=len({(r["quantity"],arithmetic_key(r["quantity"],r["arguments"])) for r in retain if r["split"]=="dev"})
    summary=dict(source_manifest_sha=digest(OUT/"manifest.json"),script_sha=digest(Path(__file__)),
                 replaced_pairs=len(changes),reused_endpoints=len(seen & {r["opaque_id"] for r in lines(OUT/"public.jsonl")}),
                 replacement_counts=dict(Counter(r["quantity"] for r in changes)),n_train=480,n_dev=192,
                 unique_dev_arithmetic_signatures=unique_dev,n_anchor=14,train_internal_collisions=0,train_dev_collisions=0,train_source_signature_collisions=0,
                 arithmetic_equivalence="Normalize commutative addition, multiplication, and the variable product in interest. Cross-family worker-days and bananas also share product-plus namespace. Role-permuted expressions are excluded in training and across training-development; development is preserved verbatim. Whole source witnesses are canonicalized with zero addends when appropriate. Transfer uses distinct symbolic programs.",
                 sha256={n:digest(STRICT/n) for n in frozen})
    write(STRICT/"manifest.json",json.dumps(summary,indent=2,sort_keys=True).encode())
    print(json.dumps(summary))


if __name__=="__main__":
    freeze()
