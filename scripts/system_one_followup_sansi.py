"""Analyze paired sixth/eighth-loop decisions using frozen within-stratum item resampling."""
import csv
import hashlib
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import binomtest

from system_one_math_data import ROOT, OP, program_trace, numeric, read_rows, freeze
from system_one_followup_sansi_panel import OUT as DATA, PREVIOUS, cell
from system_one_math_report import AUDITED_LABELS, ROUNDING_ITEM

OUT = ROOT/"results/system_one_followup_20261204/sansi"
OLD = ROOT/"data/processed/system_one_math_20261203/core.jsonl"


def verified(folder, input_file):
    expected=read_rows(input_file)
    cfg=json.loads((folder/"config.json").read_bytes())
    assert cfg["loops"]==8 and cfg["input_sha256"]==hashlib.sha256(input_file.read_bytes()).hexdigest()
    path=folder/"predictions.jsonl"
    done=json.loads((folder/"complete.json").read_bytes())
    rows=read_rows(path)
    assert len(rows)==len(expected)==done["rows"] and hashlib.sha256(path.read_bytes()).hexdigest()==done["sha256"]
    for r,s in zip(rows,expected,strict=True):
        assert all(r[k]==v for k,v in s.items())
        p=np.array(r["loop_probabilities"])
        assert p.shape==(8,len(s["choices"])) and np.all(np.isfinite(p)) and np.all(p>=0)
        assert np.allclose(p.sum(axis=1),1,atol=2e-5,rtol=0) and r["probs"]==p[-1].tolist()
        assert r["pred"]==int(p[-1].argmax())
    return [r for r in rows if r["group"] in ("native_math","controlled") and r["variant"]=="original"]


def program(row):
    lines=[x for x in row["question"].splitlines() if re.match(r"^[A-Z] = ",x)]
    final,intermediate=program_trace(lines)
    assert str(final)==row["choices"][row["gold"]]
    values,parents,definitions={},{},{}
    for line in lines:
        v,rhs=line.rstrip(".").split(" = ")
        definitions[v]=line
        if rhs.isdigit():
            values[v],parents[v]=int(rhs),[]
        else:
            l,op,r=rhs[1:rhs.index(")")].split()
            values[v]=OP[op](values[l],int(r) if r.isdigit() else values[r])%10
            parents[v]=[l] if r.isdigit() else [l,r]
    terminal=v
    stack=list(parents[terminal]); ancestors=set()
    while stack:
        v=stack.pop()
        if v not in ancestors:
            ancestors.add(v);stack.extend(parents[v])
    possible={v for v in ancestors if parents[v]}
    assert {values[v] for v in possible}==set(intermediate)
    eligible={row["option_ids"][i]:[f"{definitions[v]} → {values[v]}" for v in values if v in possible and values[v]==int(c)]
            for i,c in enumerate(row["choices"]) if i!=row["gold"]}
    collisions={row["option_ids"][i]:[f"{definitions[v]} → {values[v]}" for v in values if v!=terminal and v not in possible and values[v]==int(c)] for i,c in enumerate(row["choices"])}
    return eligible,collisions


def audit_map():
    data=json.loads((PREVIOUS/"errors/posthoc_key_audit.json").read_bytes())
    fixed={v["item_id"]:v["adjudicated_choice"] for v in data["verified_against_primary"]}
    flags={k:"known issue" for k in AUDITED_LABELS}
    flags[ROUNDING_ITEM]="rounding"
    for group in data["external_overlap"]:
        for v in group["flagged"]:
            flags[v["item_id"]]=v["review"]
    ext=OUT/"external_key_reviews.json"
    if ext.exists():
        flags.update({k:v["review"] for k,v in json.loads(ext.read_bytes()).items() if v["review"]!="ok"})
    return fixed,flags


def decisions(row, audit, manual):
    choices=row["choices"]; ids=row["option_ids"]; gold=row["gold"]; key=row["item_id"]
    p=np.array(row["loop_probabilities"]); hist=list(map(int,p.argmax(1)))
    l,r=hist[5],hist[7]
    trans=("C" if l==gold else "W")+("C" if r==gold else "W")
    wrong=r if trans=="CW" else l if trans=="WC" else None
    evidence={};collisions={}
    if row["group"]=="controlled":
        evidence,collisions=program(row)
        status="executable"
    elif key in manual:
        annotation=manual[key]
        assert annotation["question"]==row["question"]
        evidence=annotation["verified_options"]
        assert set(evidence)<=set(ids)
        status=annotation["status"]
    else:
        status="not_reviewed"
    fixed,flags=audit
    adj=choices.index(fixed[key]) if key in fixed else gold
    g=p[:,gold].tolist()
    return dict(item_id=key,base_id=row["base_id"],stratum=cell(row),group=row["group"],source=row["benchmark"],
                depth=row.get("depth"),shape=row.get("shape"),choices=choices,option_ids=ids,
                question=row["question"],gold=ids[gold],t6=ids[l],t8=ids[r],class68=trans,
                adjusted_class=("C" if l==adj else "W")+("C" if r==adj else "W"),
                corrected_key=key in fixed,flag=("new_manual_key_concern" if status=="key_suspect" else flags.get(key)),changed=l!=r,
                first_wrong=next((t for t,v in enumerate(hist,1) if v!=gold),None),
                first_post6_choice_change=next((t for t in [7,8] if hist[t-1]!=l),None),
                first_post6_correctness_change=next((t for t in [7,8] if (hist[t-1]==gold)!=(l==gold)),None),
                first_t8_choice=hist.index(r)+1,
                sustained_t8_choice=1+max((t for t,v in enumerate(hist,1) if v!=r),default=0),
                history=[ids[v] for v in hist], gold_probabilities=g,p_gold6=g[5],p_gold8=g[7],
                delta_p_gold=g[7]-g[5],t6_margin=float(p[5,l]-np.partition(p[5],-2)[-2]),t8_margin=float(p[7,r]-np.partition(p[7],-2)[-2]),status=status,source_has_worked_solution=manual.get(key,{}).get("source_has_worked_solution"),review_note=manual.get(key,{}).get("review_note"),verified_intermediates=evidence,register_input_or_nonancestor_collisions=collisions,
                evidence_wrong_id=ids[wrong] if wrong is not None else None,
                wrong_is_intermediate=bool(evidence.get(ids[wrong])) if wrong is not None else None,
                any_intermediate_available=any(evidence.values()))


def summary(rows, rng, key="class68"):
    groups=defaultdict(list)
    for r in rows:
        groups[r["stratum"]].append(r)
    samples=np.zeros(10000); per=[]
    for stratum,items in sorted(groups.items()):
        states=Counter(r[key] for r in items);n=len(items)
        values=np.array([int(r[key][1]=="C")-int(r[key][0]=="C") for r in items])
        samples+=values[rng.integers(0,n,(10000,n))].mean(axis=1)/len(groups)
        per.append(dict(stratum=stratum,n=n,delta=values.mean(),**{s:states[s] for s in ("CC","CW","WC","WW")}))
    old=sum(r[key][0]=="C" for r in rows);new=sum(r[key][1]=="C" for r in rows)
    gain=sum(r[key]=="WC" for r in rows);loss=sum(r[key]=="CW" for r in rows)
    return dict(n=len(rows),T6=old,T8=new,WC=gain,CW=loss,delta_micro=(new-old)/len(rows),
                delta_macro=np.mean([v["delta"] for v in per]),ci=np.quantile(samples,[.025,.975]).tolist(),
                mcnemar_micro=binomtest(gain,gain+loss).pvalue if gain+loss else 1,
                strata=per),samples


def csvout(path,rows):
    with path.open("w",encoding="utf-8",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)


def main():
    OUT.mkdir(exist_ok=True,parents=True)
    fn=OUT/"native_intermediate_annotations.jsonl"
    manual={r["item_id"]:r for r in read_rows(fn)} if fn.is_file() else {}
    audit=audit_map(); rng_seed=20261204
    all_summary={}
    for series,input_file,folders in [
         ("discovery",OLD,[PREVIOUS/"new/sansi26_core",PREVIOUS/"new/sansi14_core"]),
         ("validation",DATA/"sansi_validation.jsonl",[OUT/"sansi26",OUT/"sansi14"])]:
        for folder in folders:
            if not (folder/"complete.json").exists(): continue
            native=verified(folder,input_file)
            name=native[0]["model"];tag=series+"_"+name
            rows=[decisions(r,audit,manual) for r in native]
            freeze(OUT/(tag+"_questions.jsonl"),rows)
            sub={};draws={}; strata=[]; late=[]
            rng=np.random.default_rng(rng_seed)
            for group in ("native_math","controlled"):
                selected=[r for r in rows if r["group"]==group]
                sub[group],draws[group]=summary(selected,rng)
                strata.extend(dict(group=group,**d) for d in sub[group]["strata"])
                for cls in ("CW","WC","CC","WW"):
                    z=[r for r in selected if r["class68"]==cls]
                    late.append(dict(group=group,transition=cls,n=len(z),changed=sum(r["changed"] for r in z),
                        first_shift_T7=sum(r["first_post6_choice_change"]==7 for r in z),
                        first_shift_T8=sum(r["first_post6_choice_change"]==8 for r in z),
                        p_gold6=np.mean([r["p_gold6"] for r in z]) if z else None,
                        p_gold8=np.mean([r["p_gold8"] for r in z]) if z else None,
                        intermediate_matches=sum(bool(r["wrong_is_intermediate"]) for r in z),
                        intermediate_available=sum(r["any_intermediate_available"] for r in z)))
                if group=="native_math":
                    sub["key_sensitivity"]={}
                    for k,keep,field in (("correct_confirmed_remove_unresolved",lambda r:r["corrected_key"] or not r["flag"],"adjusted_class"),
                                          ("omit_all_flagged_and_confirmed",lambda r:not r["flag"] and not r["corrected_key"],"class68")):
                        sub["key_sensitivity"][k]=summary([r for r in selected if keep(r)],np.random.default_rng(rng_seed),field)[0]
            if series=="validation":
                exclusion=json.loads((OUT.parent/"e3/confirm_filters.json").read_bytes())["excluded_ids"]["strict"]
                strict=[r for r in rows if r["group"]=="native_math" and r["item_id"] not in exclusion and r["base_id"] not in exclusion]
                assert len(strict)==533
                sub["strict533"]=summary(strict,np.random.default_rng(rng_seed))[0]
            diff=draws["controlled"]-draws["native_math"]
            sub["interaction"]={"value":float(sub["controlled"]["delta_macro"]-sub["native_math"]["delta_macro"]),
                                "ci":np.quantile(diff,[.025,.975]).tolist()}
            offsets=[]
            for group in ("native_math","controlled"):
                for tclass in ("CW","WC"):
                    cohort=[r for r in rows if r["group"]==group and r["class68"]==tclass]
                    for metric in ("first_wrong","first_t8_choice","sustained_t8_choice","first_post6_choice_change","first_post6_correctness_change"):
                        counter=Counter(r[metric] for r in cohort)
                        offsets.append(dict(group=group,transition=tclass,metric=metric,n=len(cohort),**{f"T{t}":counter[t] for t in range(1,9)}))
            csvout(OUT/(tag+"_onsets.csv"),offsets)
            csvout(OUT/(tag+"_strata.csv"),strata)
            csvout(OUT/(tag+"_transitions.csv"),late)
            all_summary[tag]=sub
    freeze(OUT/"summary.json",all_summary)


if __name__=="__main__":
    main()
