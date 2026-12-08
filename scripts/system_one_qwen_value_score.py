"""Pair native KEV and two blind base-model decoders on fixed, six-value development menus."""
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import re

import numpy as np

from system_one_lm_baselines import parse_answer
from system_one_native_value_choice_score import csv_file, digest, publish, read, write_rows


ROOT=Path(__file__).resolve().parents[1]
NATIVE=ROOT/"results/system_one_native_value_choice_20261203"
BASE=ROOT/"results/system_one_qwen_value_choice_20261203"
OUTPUT=BASE/"analysis"
METHODS=("kev","qwen_first","qwen_generate","qwen_generate_visible")
CONTRASTS=(("qwen_first","kev"),("qwen_generate","kev"),("qwen_generate","qwen_first"),
           ("qwen_generate_visible","qwen_generate"),("qwen_generate_visible","kev"))
MODES=("direct","derived")
FINAL=re.compile(r"(?im)^[^\S\r\n]*Final answer:[^\S\r\n]*([A-F])\.?[^\S\r\n]*(?=\r?$)")
CAP=256


def index(path):
    records=read(path)
    result={r["opaque_id"]:(n,r) for n,r in enumerate(records,1)}
    assert len(records)==len(result)==384 and all(result)
    return result


def logits_arm(raw,menu,order):
    assert raw["candidates"]==menu
    z=np.asarray(raw["logits"],dtype=float)
    lp=z-np.logaddexp.reduce(z)
    assert z.shape==(6,) and np.isfinite(z).all()
    assert np.allclose(lp,raw["logp"],rtol=0,atol=1e-12)
    assert np.allclose(np.exp(lp),raw["probabilities"],rtol=0,atol=1e-12)
    pred=order[int(z.argmax())]
    assert raw["prediction"]==pred
    return dict(prediction=pred,logits=raw["logits"],logp=raw["logp"],probabilities=raw["probabilities"],
                top_tie=int(np.sum(z==z.max()))>1)


def generation(raw,question):
    text=raw["completion"]
    match=FINAL.search(text)
    strict=match[1].upper() if match else None
    assert raw["predicted_option"]==strict
    fallback,rule=parse_answer(text,dict(qid=question["opaque_id"],candidates=question["candidates"]))
    nt=raw["n_generated_tokens"]
    assert isinstance(nt,int) and len(raw["completion_ids"])==nt and nt<=CAP
    stop=raw["stop_reason"]
    assert stop in ("answer_line","eos","length") and raw["hit_length_cap"]==(nt==CAP)
    if stop=="answer_line":
        assert strict is not None
    if stop=="length":
        assert nt==CAP and raw["hit_length_cap"]
    return (dict(prediction=strict,parser="first_separate_final_answer" if strict else "invalid"),
            dict(prediction=fallback,parser=rule),
            dict(completion=text,generated_tokens=nt,stop_reason=stop,hit_length_cap=raw["hit_length_cap"]))


def change(left,right):
    if left["correct"] and not right["correct"]:
        return "fix"
    if not left["correct"] and right["correct"]:
        return "harm"
    if left["correct"]:
        return "both_correct"
    if left["prediction"]==right["prediction"]:
        return "both_wrong_same"
    return "both_wrong_changed"


def score(paths,protocol):
    pubs,keys,native,first,gen=[index(paths[k]) for k in ("public","key","kev","qwen_first","qwen_generate")]
    assert all(d.keys()==pubs.keys() for d in (keys,native,first,gen))
    old={r["opaque_id"]:r for r in read(NATIVE/"analysis/scored.jsonl")}
    items=[]
    for opaque,(line,q) in pubs.items():
        nl,n=native[opaque]; fl,f=first[opaque]; gl,g=gen[opaque]; key=keys[opaque][1]
        menu=q["candidates"]; ids=[v["id"] for v in menu]
        assert ids==list("ABCDEF") and 0<=n["input_order"]<384
        prefix=q["instruction"]+"\n\nQuestion: "+q["evidence"]+"\nChoices:\n"+"\n".join(c["id"]+". "+c["text"] for c in menu)
        first_prompt=prefix+protocol["first_suffix"]
        gen_prompt=prefix+protocol["generation_suffix"]
        assert hashlib.sha256(first_prompt.encode()).hexdigest()==f["prompt_sha256"]
        assert g["prompt"]==gen_prompt and hashlib.sha256(gen_prompt.encode()).hexdigest()==g["prompt_sha256"]
        values={c["id"]:float(c["text"]) for c in menu}
        assert len(set(values.values()))==6 and values[key["gold"]]==float(key["true_value"])
        a,b,tr=generation(g,q)
        methods=dict(kev=logits_arm(n,menu,ids),qwen_first=logits_arm(f,menu,ids),qwen_generate=a,qwen_generate_visible=b)
        for method in methods.values():
            z=method["prediction"]
            assert z is None or z in values
            method["value"]=values[z] if z is not None else None
            method["invalid"]=z is None
            method["correct"]=z==key["gold"]
        assert old[opaque]["correct"]==methods["kev"]["correct"] and old[opaque]["prediction_letter"]==methods["kev"]["prediction"]
        assessed={a+"_vs_"+b:change(methods[a],methods[b]) for a,b in CONTRASTS}
        refs={k:f"{paths[k].relative_to(ROOT).as_posix()}:{ln}" for k,ln in (
            ("public",line),("key",keys[opaque][0]),("kev",nl),("qwen_first",fl),("qwen_generate",gl))}
        items.append(dict(**key,evidence=q["evidence"],question_id=q["question_id"],instruction=q["instruction"],
                          candidates=menu,methods=methods,generation=tr,comparison=assessed,sources=refs))
    return items


def make_pairs(items):
    by_pair=defaultdict(dict)
    for x in items:
        m=x["modality"]; d=by_pair[x["pair_id"]]
        assert m in MODES and m not in d
        d[m]=x
    assert len(by_pair)==192
    pairs=[]
    for pair_id,d in sorted(by_pair.items()):
        assert set(d)==set(MODES)
        direct,derived=(d[m] for m in MODES)
        assert all(direct[k]==derived[k] for k in ("quantity","template_id","gold","true_value","candidates"))
        pairs.append(dict(pair_id=pair_id,quantity=direct["quantity"],template_id=direct["template_id"],ends=d))
    assert set(Counter(p["quantity"] for p in pairs).values())=={24}
    assert set(Counter(p["template_id"] for p in pairs).values())=={12}
    return pairs


def draws(pairs):
    rng=np.random.default_rng(20261203)
    blocks=defaultdict(list)
    for i,p in enumerate(pairs):
        blocks[p["quantity"],p["template_id"]].append(i)
    return np.concatenate([rng.choice(idx,size=(10000,len(idx))) for _,idx in sorted(blocks.items())],axis=1)


def mean_ci(arr,sample):
    lo,hi=np.quantile(arr[sample].mean(axis=1),[.025,.975])
    return float(arr.mean()),float(lo),float(hi)


def stats(pairs):
    nq=len(pairs); sample=draws(pairs)
    quantity=pairs[0]["quantity"] if len({x["quantity"] for x in pairs})==1 else "ALL"
    template=pairs[0]["template_id"] if len({x["template_id"] for x in pairs})==1 else "ALL"
    meta=dict(quantity=quantity,template_id=template,n_pairs=nq)
    summary=[]; diffs=[]; status=[]
    methods={}
    for name in METHODS:
        x=np.array([[int(p["ends"][m]["methods"][name]["correct"]) for m in MODES] for p in pairs])
        methods[name]=x
        direct,derived=x.T
        flags={"direct":direct,"derived":derived,"both_correct":direct*derived,"at_least_one_correct":np.maximum(direct,derived),
               "direct_minus_derived":direct-derived,"pooled":x.mean(axis=1)}
        for label,v in flags.items():
            rate,lo,hi=mean_ci(v,sample)
            count=None if label=="direct_minus_derived" else int(v.sum()*(2 if label=="pooled" else 1))
            summary.append(dict(**meta,method=name,metric=label,n=2*nq if label=="pooled" else nq,correct_count=count,
                                mean=rate,ci_low=lo,ci_high=hi,both=int((direct*derived).sum()),
                                direct_only=int(((direct==1)&(derived==0)).sum()),derived_only=int(((direct==0)&(derived==1)).sum()),
                                neither=int(((direct==0)&(derived==0)).sum())))
        for side in MODES:
            records=[p["ends"][side] for p in pairs]
            isgen=name.startswith("qwen_generate")
            valid=sum(not r["methods"][name]["invalid"] for r in records)
            capped=sum(r["generation"]["hit_length_cap"] for r in records) if isgen else 0
            cap_invalid=sum(r["generation"]["hit_length_cap"] and r["methods"][name]["invalid"] for r in records) if isgen else 0
            agrees=sum(r["methods"][name]["correct"] for r in records)
            status.append(dict(**meta,modality=side,method=name,n=nq,valid=valid,invalid=nq-valid,length_cap=capped,
                               invalid_and_length_cap=cap_invalid,correct=agrees,accuracy=agrees/nq,
                               accuracy_given_valid=agrees/valid if valid else None,
                               generated_tokens_mean=np.mean([r["generation"]["generated_tokens"] for r in records]) if isgen else None))
    for a,b in CONTRASTS:
        left,right=methods[a],methods[b]
        delta=left-right
        for tag,v in [("direct",delta[:,0]),("derived",delta[:,1]),("both_correct",left.prod(axis=1)-right.prod(axis=1)),
                      ("pooled",delta.mean(axis=1)),("gap_direct_minus_derived",delta[:,0]-delta[:,1])]:
            rate,lo,hi=mean_ci(v,sample)
            switches=v if tag!="pooled" else delta.ravel()
            net_valid=tag!="gap_direct_minus_derived"
            diffs.append(dict(**meta,left=a,right=b,metric=tag,n=2*nq if tag=="pooled" else nq,
                              mean_delta=rate,ci_low=lo,ci_high=hi,
                              fixes=int(sum(switches>0)) if net_valid else None,harms=int(sum(switches<0)) if net_valid else None))
    return summary,diffs,status


def flat(items):
    out=[]
    for x in items:
        d={k:x[k] for k in ("opaque_id","pair_id","quantity","template_id","modality","true_value","gold","evidence")}
        d.update({c["id"]:c["text"] for c in x["candidates"]})
        for name,m in x["methods"].items():
            for k in ("prediction","value","correct"):
                d[name+"_"+k]=m[k]
        d.update(x["comparison"])
        d.update(dict(gen_strict_valid=not x["methods"]["qwen_generate"]["invalid"],
                      visible_rule=x["methods"]["qwen_generate_visible"]["parser"],
                      completion_source=x["sources"]["qwen_generate"],public_source=x["sources"]["public"]))
        d.update(x["generation"])
        out.append(d)
    return out


def flat_pairs(pairs):
    out=[]
    for p in pairs:
        d={k:p[k] for k in ("pair_id","quantity","template_id")}
        d["gold"]=p["ends"]["direct"]["gold"];d["true_value"]=p["ends"]["direct"]["true_value"]
        for m,r in p["ends"].items():
            d[m+"_id"]=r["opaque_id"]
            for method,z in r["methods"].items():
                for k in ("prediction","value","correct"):
                    d[f"{m}_{method}_{k}"]=z[k]
        for method in METHODS:
            d[method+"_both_correct"]=all(p["ends"][m]["methods"][method]["correct"] for m in MODES)
        out.append(d)
    return out


def main():
    public=NATIVE/"design/public.jsonl"; key=NATIVE/"design/key.jsonl"
    freeze=json.loads((NATIVE/"design/freeze.json").read_bytes())
    assert digest(public)==freeze["public_sha"] and digest(key)==freeze["key_sha"]
    protocol_path=BASE/"design/protocol.json"
    protocol=json.loads(protocol_path.read_bytes())
    assert protocol["public_sha256"]==digest(public) and protocol["key_sha256"]==digest(key)
    assert protocol["format_sensitivity"]["historical_script_sha256"]==digest(ROOT/"scripts/system_one_lm_baselines.py")
    paths=dict(public=public,key=key,kev=NATIVE/"online/predictions.jsonl",qwen_first=BASE/"online_first/predictions.jsonl",
               qwen_generate=BASE/"online_generate/predictions.jsonl")
    f_meta=BASE/"online_first/complete.json"; g_meta=BASE/"online_generate/manifest.json"
    receipts=[json.loads(p.read_bytes()) for p in (NATIVE/"online/complete.json",f_meta,g_meta)]
    for m,r in zip(("kev","qwen_first","qwen_generate"),receipts,strict=True):
        assert r["predictions_sha256"]==digest(paths[m]),m
        assert r["public_sha256"]==freeze["public_sha"],m
    assert digest(paths["kev"])==protocol["native_predictions_sha256"]
    assert receipts[2]["revision"]==protocol["revision"] and receipts[2]["max_new_tokens"]==CAP
    assert receipts[2]["generation_suffix"]==protocol["generation_suffix"] and not receipts[2]["do_sample"] and receipts[2]["num_beams"]==1
    items=score(paths,protocol)
    pairs=make_pairs(items)
    scopes=[pairs]
    for k in ("quantity","template_id"):
        buckets=defaultdict(list)
        for p in pairs:
            buckets[p[k]].append(p)
        scopes.extend(v for _,v in sorted(buckets.items()))
    summaries,paired,status=[],[],[]
    for subset in scopes:
        a,b,c=stats(subset)
        summaries.extend(a);paired.extend(b);status.extend(c)
    OUTPUT.mkdir(parents=True,exist_ok=True)
    write_rows(OUTPUT/"scored.jsonl",items)
    for name,data in (("per_question.csv",flat(items)),("pair_endpoints.csv",flat_pairs(pairs)),
                      ("accuracy.csv",summaries),("paired.csv",paired),("generation_status.csv",status)):
        csv_file(OUTPUT/name,data)
    source={k:digest(v) for k,v in paths.items()}
    checks = dict(endpoint_count=len(items),base_pairs=len(pairs),quantities=len({p["quantity"] for p in pairs}),
                  independent_heldout_templates=len({p["template_id"] for p in pairs}),receipt_hashes=[digest(path) for path in (NATIVE/"online/complete.json",f_meta,g_meta)],
                  source=source,protocol_sha256=digest(protocol_path),code_sha256=digest(Path(__file__)),secondary_parser_sha256=digest(ROOT/"scripts/system_one_lm_baselines.py"),
                  bootstrap="Paired draws of base pair_id within fixed quantity x template, seed 20261203; 10000 percentile replicates.",
                  controls="Identical menus and gold across direct/derived; native reference replay exactly; invalid output incorrect. Strict and preregistered alternate parser both saved.",
                  sha256={name:digest(OUTPUT/name) for name in ("scored.jsonl","per_question.csv","pair_endpoints.csv","accuracy.csv","paired.csv","generation_status.csv")})
    publish(OUTPUT/"verification.json",(json.dumps(checks,indent=2,allow_nan=False)+"\n").encode())
    print(json.dumps(checks))


if __name__=="__main__":
    main()
