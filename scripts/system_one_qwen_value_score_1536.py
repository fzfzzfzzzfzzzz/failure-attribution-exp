"""Exploratory 1536-token replay of the short-budget Qwen middle-value study."""
from collections import Counter, defaultdict
import json
from pathlib import Path

import numpy as np

from system_one_qwen_value_score import (
    BASE, FINAL, MODES, ROOT, change, csv_file, digest, draws, index, mean_ci, parse_answer,
    publish, read, write_rows,
)


SHORT=BASE/"online_generate"
LONG=BASE/"online_generate_1536"
OUT=BASE/"analysis_1536"
METHODS=("kev","qwen_first","short_strict","short_visible","long_strict","long_visible")
COMPARISONS=(("long_strict","kev"),("long_visible","kev"),("long_strict","short_strict"),
             ("long_visible","short_visible"),("long_strict","qwen_first"),("long_visible","long_strict"))


def parse_long(r,q):
    text=r["completion"]
    found=FINAL.search(text)
    primary=found[1].upper() if found else None
    second,rule=parse_answer(text,dict(qid=q["opaque_id"],candidates=q["candidates"]))
    assert primary==r["predicted_option"] and r["n_generated_tokens"]==len(r["completion_ids"])
    assert r["n_generated_tokens"]<=1536 and r["hit_length_cap"]==(r["n_generated_tokens"]==1536)
    assert r["stop_reason"] in {"length","eos","answer_line"}
    if r["stop_reason"]=="length":
        assert r["hit_length_cap"]
    if r["stop_reason"]=="answer_line":
        assert primary is not None
    values={c["id"]:float(c["text"]) for c in q["candidates"]}
    def answer(pred):
        return dict(prediction=pred,value=values.get(pred),correct=pred==q["gold"],invalid=pred is None)
    return answer(primary),answer(second),rule


def load():
    audit=json.loads((BASE/"design/budget_audit.json").read_bytes())
    receipt=[json.loads((d/"manifest.json").read_bytes()) for d in (SHORT,LONG)]
    prior=BASE/"analysis"
    previous=json.loads((prior/"verification.json").read_bytes())
    assert digest(prior/"scored.jsonl")==previous["sha256"]["scored.jsonl"]
    assert digest(ROOT/"scripts/system_one_qwen_value_score.py")==previous["code_sha256"]
    assert digest(ROOT/"scripts/system_one_lm_baselines.py")==previous["secondary_parser_sha256"]
    assert audit["budget"]==1536 and not audit["long_scores_seen_at_design"]
    assert audit["short_predictions_sha256"]==digest(SHORT/"predictions.jsonl")
    token_audit=json.loads((LONG/"prefix_audit.json").read_bytes())
    assert token_audit["short_sha256"]==digest(SHORT/"predictions.jsonl") and token_audit["long_sha256"]==digest(LONG/"predictions.jsonl")
    assert token_audit["matching_prefixes"]==384
    for m,limit,path in zip(receipt,(256,1536),(SHORT,LONG),strict=True):
        assert m["predictions_sha256"]==digest(path/"predictions.jsonl") and m["max_new_tokens"]==limit
    for k in ("public_sha256","revision","model","generation_suffix","do_sample","num_beams","parser"):
        assert receipt[0][k]==receipt[1][k],k
    old,new=[index(d/"predictions.jsonl") for d in (SHORT,LONG)]
    previous_scores=read(prior/"scored.jsonl")
    assert len(previous_scores)==384 and set(old)==set(new)=={p["opaque_id"] for p in previous_scores}
    data=[]
    for r in previous_scores:
        oid=r["opaque_id"]
        i,a=old[oid]; j,b=new[oid]
        assert a["prompt"]==b["prompt"] and a["prompt_ids"]==b["prompt_ids"] and a["prompt_sha256"]==b["prompt_sha256"]
        a_ids,b_ids=a["completion_ids"],b["completion_ids"]
        matched=list(a_ids)==list(b_ids[:len(a_ids)])
        identical=(a_ids==b_ids and a["stop_reason"]==b["stop_reason"])
        mismatch=next((k for k,(x,y) in enumerate(zip(a_ids,b_ids)) if x!=y),None)
        if mismatch is None and len(a_ids)>len(b_ids):
            mismatch=len(b_ids)
        strict,visible,rule=parse_long(b,r)
        old_methods=r["methods"]
        arms={"kev":old_methods["kev"],"qwen_first":old_methods["qwen_first"],"short_strict":old_methods["qwen_generate"],
              "short_visible":old_methods["qwen_generate_visible"],"long_strict":strict,"long_visible":visible}
        fields=("qid","opaque_id","pair_id","modality","quantity","template_id","gold","true_value","evidence","candidates")
        meta={k:r[k] for k in fields if k in r}
        streams={}
        for n,v in zip(("short","long"),(a,b),strict=True):
            streams[n]={k:v[k] for k in ("completion","n_generated_tokens","stop_reason","hit_length_cap")}
        sources=dict(public=r["sources"]["public"],short=f"{(SHORT/'predictions.jsonl').relative_to(ROOT).as_posix()}:{i}",
                     long=f"{(LONG/'predictions.jsonl').relative_to(ROOT).as_posix()}:{j}")
        data.append(dict(**meta,methods=arms,streams=streams,long_visible_rule=rule,sources=sources,
                         prefix_equal=matched,first_mismatched_token_index=mismatch,identical_completion_and_stop=identical,
                         transition={left+"_vs_"+right:change(arms[left],arms[right]) for left,right in COMPARISONS}))
    return data


def pairs_for(data):
    grouped=defaultdict(dict)
    for r in data:
        group=grouped[r["pair_id"]]
        assert r["modality"] not in group
        group[r["modality"]]=r
    result=[]
    for pid,ends in sorted(grouped.items()):
        assert set(ends)==set(MODES)
        d,h=[ends[m] for m in MODES]
        assert all(d[k]==h[k] for k in ("gold","true_value","quantity","template_id","candidates"))
        result.append(dict(quantity=d["quantity"],template_id=d["template_id"],pair_id=pid,ends=ends))
    assert len(result)==192
    return result


def summarize(group):
    idx=draws(group)
    n=len(group)
    meta={k:group[0][k] if len({p[k] for p in group})==1 else "ALL" for k in ("quantity","template_id")}
    summary,contrasts,status=[],[],[]
    matrices={}
    for m in METHODS:
        z=np.array([[int(p["ends"][s]["methods"][m]["correct"]) for s in MODES] for p in group])
        a,b=z.T
        matrices[m]=z
        for field,series in (("direct",a),("derived",b),("both_correct",a*b),("direct_minus_derived",a-b),("pooled",z.mean(axis=1))):
            avg,lo,hi=mean_ci(series,idx)
            summary.append(dict(**meta,method=m,metric=field,n=2*n if field=="pooled" else n,
                                correct=int(z.sum()) if field=="pooled" else None if field=="direct_minus_derived" else int(series.sum()),
                                accuracy_or_gap=avg,ci_low=lo,ci_high=hi,both=int((a*b).sum()),direct_only=int(((a==1)&(b==0)).sum()),
                                derived_only=int(((a==0)&(b==1)).sum()),neither=int(((a==0)&(b==0)).sum())))
        if m in ("kev","qwen_first"):
            continue
        budget,parser=m.split("_"); old_method="short_"+parser
        for side in MODES:
            items=[p["ends"][side] for p in group]
            flags=[r["methods"][m] for r in items]; streams=[r["streams"][budget] for r in items]
            old=[r["methods"][old_method] for r in items]; stops=Counter(s["stop_reason"] for s in streams)
            valid=sum(not f["invalid"] for f in flags)
            status.append(dict(**meta,method=m,modality=side,n=n,valid=valid,invalid=n-valid,
                               recovered_valid_vs_short=sum(a["invalid"] and not b["invalid"] for a,b in zip(old,flags,strict=True)),
                               lost_valid_vs_short=sum(not a["invalid"] and b["invalid"] for a,b in zip(old,flags,strict=True)),
                               capped=sum(r["hit_length_cap"] for r in streams),invalid_and_capped=sum(r["hit_length_cap"] and f["invalid"] for f,r in zip(flags,streams,strict=True)),
                               stop_answer_line=stops["answer_line"],stop_eos=stops["eos"],stop_length=stops["length"],
                               correct=sum(f["correct"] for f in flags),accuracy_when_valid=sum(f["correct"] for f in flags)/valid if valid else None,
                               mean_tokens=float(np.mean([r["n_generated_tokens"] for r in streams]))))
    for left,right in COMPARISONS:
        a,b=matrices[left],matrices[right]
        difference=a-b
        for tag,v in (("direct",difference[:,0]),("derived",difference[:,1]),("both_correct",a.prod(axis=1)-b.prod(axis=1)),
                      ("pooled",difference.mean(axis=1)),("gap_direct_minus_derived",difference[:,0]-difference[:,1])):
            mean,lo,hi=mean_ci(v,idx)
            directions=difference.ravel() if tag=="pooled" else v
            contrasts.append(dict(**meta,left=left,right=right,metric=tag,n=2*n if tag=="pooled" else n,
                                  paired_accuracy_gain=mean,ci_low=lo,ci_high=hi,
                                  fixes=int((directions>0).sum()) if tag!="gap_direct_minus_derived" else None,
                                  harms=int((directions<0).sum()) if tag!="gap_direct_minus_derived" else None))
    return summary,contrasts,status


def flat(data):
    result=[]
    for r in data:
        item={k:r[k] for k in ("opaque_id","pair_id","quantity","template_id","modality","gold","true_value","evidence")}
        item.update({c["id"]:c["text"] for c in r["candidates"]})
        for m in METHODS:
            for k in ("prediction","value","correct","invalid"):
                item[m+"_"+k]=r["methods"][m][k]
        item.update(r["transition"])
        for name,stream in r["streams"].items():
            for k,v in stream.items():
                item[name+"_"+k]=v
        item.update({k:r[k] for k in ("long_visible_rule","prefix_equal","first_mismatched_token_index","identical_completion_and_stop")})
        item.update({k+"_source":v for k,v in r["sources"].items()})
        result.append(item)
    return result


def pair_table(group):
    out=[]
    for p in group:
        x={k:p[k] for k in ("pair_id","quantity","template_id")}
        x.update(gold=p["ends"]["direct"]["gold"],true_value=p["ends"]["direct"]["true_value"])
        for name in METHODS:
            for side in MODES:
                e=p["ends"][side]
                x[side+"_id"]=e["opaque_id"]
                for field in ("prediction","value","correct"):
                    x[f"{name}_{side}_{field}"]=e["methods"][name][field]
            x[name+"_both_correct"]=all(p["ends"][side]["methods"][name]["correct"] for side in MODES)
        out.append(x)
    return out


def main():
    data=load()
    group=pairs_for(data)
    scopes=[group]
    for field in ("quantity","template_id"):
        for name in sorted({p[field] for p in group}):
            scopes.append([p for p in group if p[field]==name])
    metrics,contrasts,status=[],[],[]
    for sub in scopes:
        s,c,f=summarize(sub)
        metrics.extend(s);contrasts.extend(c);status.extend(f)
    OUT.mkdir(parents=True,exist_ok=True)
    write_rows(OUT/"scored.jsonl",data)
    files={"per_question.csv":flat(data),"pair_endpoints.csv":pair_table(group),"accuracy.csv":metrics,
           "paired.csv":contrasts,"generation_status.csv":status}
    for name,table in files.items():
        csv_file(OUT/name,table)
    receipt=dict(exploratory_budget=1536,primary_remains_256=True,paired_questions=len(group),
                 source={name:digest(path) for name,path in (("score_code",Path(__file__)),("budget_protocol",BASE/"design/budget_audit.json"),
                        ("short_scored",BASE/"analysis/scored.jsonl"),("short_out",SHORT/"predictions.jsonl"),("long_out",LONG/"predictions.jsonl"),
                        ("short_manifest",SHORT/"manifest.json"),("long_manifest",LONG/"manifest.json"),("blind_prefix_audit",LONG/"prefix_audit.json"))},
                 all_prompts_token_identical=True,prefix_match_count=sum(r["prefix_equal"] for r in data),
                 completed_short_count=sum(r["streams"]["short"]["stop_reason"]!="length" for r in data),
                 completed_short_reproduced_count=sum(r["streams"]["short"]["stop_reason"]!="length" and r["identical_completion_and_stop"] for r in data),
                 prefixes_mismatched=[r["opaque_id"] for r in data if not r["prefix_equal"]],
                 resampling="10000 paired base questions within quantity and template; same draw across methods and modes",
                 output_sha256={name:digest(OUT/name) for name in ("scored.jsonl",*files)})
    publish(OUT/"verification.json",(json.dumps(receipt,indent=2)+"\n").encode())
    print(json.dumps(receipt))


if __name__=="__main__":
    main()
