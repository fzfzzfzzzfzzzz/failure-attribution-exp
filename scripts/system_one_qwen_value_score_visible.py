"""Evaluate actual visible conclusions after a stop inside <think> is allowed to continue."""
from collections import Counter,defaultdict
import json
from pathlib import Path
import re

import numpy as np

from system_one_qwen_value_score import BASE,FINAL,MODES,ROOT,change,csv_file,digest,draws,index,mean_ci,parse_answer,publish,read,write_rows
from system_one_qwen_value_score_1536 import pairs_for


OLDER=BASE/"online_generate_1536"
NEW=BASE/"online_visible_1536"
OUT=BASE/"analysis_visible_1536"
TAGS=re.compile(r"</?think>")
METHODS=("kev","qwen_first","old256_strict","old256_visible","old1536_strict","old1536_visible","old1536_outside",
         "fixed256_visible","fixed256_outside","fixed1536_visible","fixed1536_outside")
COMPARISONS=(("fixed1536_visible","kev"),("fixed1536_outside","kev"),("fixed256_visible","kev"),("fixed256_outside","kev"),
             ("fixed1536_visible","fixed256_visible"),("fixed1536_outside","fixed256_outside"),
             ("fixed1536_visible","old1536_visible"),("fixed1536_outside","old1536_outside"),
             ("fixed256_visible","old256_visible"),("fixed1536_visible","old256_visible"),
             ("fixed1536_visible","fixed1536_outside"),("fixed1536_visible","qwen_first"))


def outer_answer(text):
    tags=list(TAGS.finditer(text))
    j=depth=0
    for line in FINAL.finditer(text):
        while j<len(tags) and tags[j].start()<line.start():
            depth=max(0,depth+(1 if tags[j][0]=="<think>" else -1))
            j+=1
        if not depth:
            return line[1].upper()
    return None


def make_result(option,r):
    values={c["id"]:float(c["text"]) for c in r["candidates"]}
    return dict(prediction=option,value=values.get(option),correct=option==r["gold"],invalid=option is None)


def visible_choices(text,r):
    legacy,rule=parse_answer(text,dict(qid=r["opaque_id"],candidates=r["candidates"]))
    return make_result(legacy,r),make_result(outer_answer(text),r),rule


def load():
    from transformers import AutoTokenizer
    previous=BASE/"analysis_1536"
    old_receipt=json.loads((previous/"verification.json").read_bytes())
    assert digest(previous/"scored.jsonl")==old_receipt["output_sha256"]["scored.jsonl"]
    old=index(OLDER/"predictions.jsonl")
    new=index(NEW/"predictions.jsonl")
    raw_manifest=json.loads((NEW/"merge_audit.json").read_bytes())
    assert raw_manifest["prior_sha256"]==digest(OLDER/"predictions.jsonl") and raw_manifest["predictions_sha256"]==digest(NEW/"predictions.jsonl")
    assert (raw_manifest["target_count"],raw_manifest["reused_count"],raw_manifest["target_prefix_matches"])==(58,326,58)
    assert set(old)==set(new)
    protocol=json.loads((BASE/"design/protocol.json").read_bytes())
    assert digest(ROOT/"scripts/system_one_lm_baselines.py")==protocol["format_sensitivity"]["historical_script_sha256"]
    tokenizer_dir=ROOT/".cache/huggingface/hub/models--Qwen--Qwen3.5-4B-Base/snapshots"/protocol["revision"]
    tokenizer=AutoTokenizer.from_pretrained(str(tokenizer_dir),local_files_only=True)
    decoded=lambda ids:tokenizer.decode(ids,skip_special_tokens=True,clean_up_tokenization_spaces=False)
    data=[]
    for r in read(previous/"scored.jsonl"):
        oid=r["opaque_id"]
        _,a=old[oid]; ln,b=new[oid]
        assert a["prompt_ids"]==b["prompt_ids"] and a["prompt"]==b["prompt"]
        old_ids,new_ids=a["completion_ids"],b["completion_ids"]
        assert new_ids[:len(old_ids)]==old_ids
        old_outside=outer_answer(a["completion"])
        trigger=a["stop_reason"]=="answer_line" and old_outside is None
        identical=old_ids==new_ids and a["completion"]==b["completion"] and a["stop_reason"]==b["stop_reason"]
        if not trigger:
            assert identical and a==b
        assert len(new_ids)==b["n_generated_tokens"]<=1536 and b["hit_length_cap"]==(len(new_ids)==1536)
        assert decoded(new_ids)==b["completion"]
        cap256=decoded(new_ids[:256])
        short,s_outer,short_rule=visible_choices(cap256,r)
        long,l_outer,long_rule=visible_choices(b["completion"],r)
        assert l_outer["prediction"]==b["predicted_option"]
        brief={}; oldm=r["methods"]
        for name,m in [("kev","kev"),("qwen_first","qwen_first"),("old256_strict","short_strict"),("old256_visible","short_visible"),
                       ("old1536_strict","long_strict"),("old1536_visible","long_visible")]:
            brief[name]={k:oldm[m][k] for k in ("prediction","value","correct","invalid")}
        methods=dict(**brief,old1536_outside=make_result(old_outside,r),fixed256_visible=short,fixed256_outside=s_outer,
                     fixed1536_visible=long,fixed1536_outside=l_outer)
        meta={k:r[k] for k in ("opaque_id","pair_id","quantity","template_id","modality","gold","true_value","evidence","candidates")}
        data.append(dict(**meta,methods=methods,resumed=trigger,prior_prefix_exact=True,identical_to_prior=identical,
                         prior_tokens=len(old_ids),prior_stop=a["stop_reason"],tokens=len(new_ids),stop=b["stop_reason"],cap1536=b["hit_length_cap"],
                         cap256=len(new_ids)>=256,display256_tokens=min(256,len(new_ids)),completion256=cap256,
                         completion1536=b["completion"],visible_rule256=short_rule,visible_rule1536=long_rule,
                         comparison={l+"_vs_"+rr:change(methods[l],methods[rr]) for l,rr in COMPARISONS},
                         original_sources=r["sources"],new_source=f"{(NEW/'predictions.jsonl').relative_to(ROOT).as_posix()}:{ln}"))
    assert sum(r["resumed"] for r in data)==58 and sum(not r["resumed"] for r in data)==326
    return data


def stats(group):
    n=len(group); sample=draws(group)
    meta={k:group[0][k] if len({r[k] for r in group})==1 else "ALL" for k in ("quantity","template_id")}
    arrays={};summaries=[];contrasts=[];statuses=[]
    for method in METHODS:
        z=np.array([[int(p["ends"][s]["methods"][method]["correct"]) for s in MODES] for p in group])
        x,y=z.T;arrays[method]=z
        for label,w in (("direct",x),("derived",y),("both_correct",x*y),("direct_minus_derived",x-y),("pooled",z.mean(axis=1))):
            avg,lo,hi=mean_ci(w,sample)
            summaries.append(dict(**meta,method=method,metric=label,n=2*n if label=="pooled" else n,
                                  correct=int(z.sum()) if label=="pooled" else None if label=="direct_minus_derived" else int(w.sum()),
                                  mean=avg,ci_low=lo,ci_high=hi,both=int((x*y).sum()),direct_only=int(((x==1)&(y==0)).sum()),
                                  derived_only=int(((x==0)&(y==1)).sum()),neither=int(((x==0)&(y==0)).sum())))
        if not method.startswith("fixed"):
            continue
        budget=256 if method.startswith("fixed256") else 1536
        for side in MODES:
            rs=[p["ends"][side] for p in group]; flags=[r["methods"][method] for r in rs]
            m=f"cap{budget}"
            valid=sum(not f["invalid"] for f in flags)
            statuses.append(dict(**meta,method=method,modality=side,n=n,valid=valid,invalid=n-valid,cap=sum(r[m] for r in rs),
                                 invalid_and_cap=sum(r[m] and f["invalid"] for r,f in zip(rs,flags,strict=True)),
                                 resumed=sum(r["resumed"] for r in rs),correct=sum(f["correct"] for f in flags),
                                 accuracy_given_valid=sum(f["correct"] for f in flags)/valid if valid else None,
                                 mean_tokens=np.mean([min(budget,r["tokens"]) for r in rs])))
    for left,right in COMPARISONS:
        a,b=arrays[left],arrays[right];d=a-b
        for label,v in (("direct",d[:,0]),("derived",d[:,1]),("both_correct",a.prod(axis=1)-b.prod(axis=1)),
                        ("pooled",d.mean(axis=1)),("gap_direct_minus_derived",d[:,0]-d[:,1])):
            avg,lo,hi=mean_ci(v,sample)
            sign=d.ravel() if label=="pooled" else v
            contrasts.append(dict(**meta,left=left,right=right,metric=label,n=2*n if label=="pooled" else n,
                                  paired_gain=avg,ci_low=lo,ci_high=hi,fixes=int((sign>0).sum()) if label!="gap_direct_minus_derived" else None,
                                  harms=int((sign<0).sum()) if label!="gap_direct_minus_derived" else None))
    return summaries,contrasts,statuses


def flat(data):
    out=[]
    for r in data:
        d={k:r[k] for k in ("opaque_id","pair_id","quantity","template_id","modality","true_value","gold","evidence")}
        d.update({c["id"]:c["text"] for c in r["candidates"]})
        for name,m in r["methods"].items():
            d.update({name+"_"+k:m[k] for k in ("prediction","value","correct")})
        d.update(r["comparison"])
        d.update({k:r[k] for k in ("resumed","identical_to_prior","prior_tokens","prior_stop","tokens","stop","cap256","cap1536",
                                   "visible_rule256","visible_rule1536","completion256","completion1536","new_source")})
        out.append(d)
    return out


def main():
    data=load()
    pairs=pairs_for(data)
    scopes=[pairs]
    for k in ("quantity","template_id"):
        groups=defaultdict(list)
        for p in pairs:
            groups[p[k]].append(p)
        scopes.extend(v for _,v in sorted(groups.items()))
    metrics,paired,status=[],[],[]
    for subset in scopes:
        a,b,c=stats(subset);metrics.extend(a);paired.extend(b);status.extend(c)
    OUT.mkdir(parents=True,exist_ok=True)
    write_rows(OUT/"scored.jsonl",data)
    for name,v in (("per_question.csv",flat(data)),("accuracy.csv",metrics),("paired.csv",paired),("generation_status.csv",status)):
        csv_file(OUT/name,v)
    sources={"new":NEW/"predictions.jsonl","blind_merge_audit":NEW/"merge_audit.json","old":OLDER/"predictions.jsonl",
             "previous_scores":BASE/"analysis_1536/scored.jsonl","protocol":BASE/"design/visible_stop_audit.json",
             "score_code":Path(__file__),"legacy_parser":ROOT/"scripts/system_one_lm_baselines.py"}
    receipt=dict(sources={k:digest(p) for k,p in sources.items()},pairs=len(pairs),endpoints=len(data),
                 resumed=Counter(r["modality"] for r in data if r["resumed"]),reused=sum(not r["resumed"] for r in data),
                 all_prior_output_token_prefixes_verified=True,all_reused_completions_and_stops_identical=True,
                 full_new_decode_text_verified=384,fixed256="Replay the same merged output with the frozen snapshot tokenizer, truncating generated IDs to the first 256, unless already stopped. Score both parsers on this text. Not a separately timed generation.",
                 historical_parser="scripts/system_one_lm_baselines.py parse_answer(raw,row) unchanged",
                 outside_parser="Select the first complete canonical answer line with zero nesting depth of literal, case-sensitive <think> and </think> tags at its start.",
                 bootstrap="10000 paired base questions within quantity and template; seed 20261203",
                 output_hashes={k:digest(OUT/k) for k in ("scored.jsonl","per_question.csv","accuracy.csv","paired.csv","generation_status.csv")})
    publish(OUT/"verification.json",(json.dumps(receipt,indent=2)+"\n").encode())
    print(json.dumps({k:v for k,v in receipt.items() if k in ("pairs","endpoints","resumed","reused")}))


if __name__=="__main__":
    main()
