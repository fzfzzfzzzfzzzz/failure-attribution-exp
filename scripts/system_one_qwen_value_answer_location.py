"""Audit answer-line locations, truncation and legacy-format disagreements in saved generations."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import re

import numpy as np

from system_one_lm_baselines import parse_answer


ROOT=Path(__file__).resolve().parents[1]
RUN=ROOT/"results/system_one_qwen_value_choice_20261203"
DATA=ROOT/"results/system_one_native_value_choice_20261203/design"
FINAL=re.compile(r"^[^\S\r\n]*Final answer:[^\S\r\n]*([A-F])\.?[^\S\r\n]*(?=\r?$)",re.MULTILINE|re.IGNORECASE)
TAG=re.compile(r"</?think>")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def rows(path):
    return [json.loads(s) for s in path.read_bytes().splitlines()]


def tag_state(text):
    depth=excess=0
    for m in TAG.finditer(text):
        if m[0]=="<think>":
            depth+=1
        elif depth:
            depth-=1
        else:
            excess+=1
    return depth,excess


def describe(sub):
    lengths=[r["generated_tokens"] for r in sub]
    x=np.quantile(lengths,[.25,.5,.75]).tolist() if sub else [None]*3
    return dict(n=len(sub),length_q1=x[0],median=x[1],length_q3=x[2],
                cap=sum(r["hit_cap"] for r in sub),strict_valid=sum(r["strict_answer"] is not None for r in sub),
                strict_correct=sum(r["strict_correct"] for r in sub),
                visible_valid=sum(r["visible_answer"] is not None for r in sub),visible_correct=sum(r["visible_correct"] for r in sub),
                canonical_outside=sum(r["first_answer_location"]=="outside" for r in sub),
                canonical_inside=sum(r["first_answer_location"]=="inside" for r in sub),
                no_canonical_line=sum(r["first_answer_location"]=="absent" for r in sub))


def group_summary(sub,limit):
    cross=[]
    for capped in (False,True):
        for status in ("answer_line","eos","length"):
            cell=[r for r in sub if r["hit_cap"]==capped and r["stop_reason"]==status]
            if cell:
                cross.append(dict(hit_cap=capped,stop_reason=status,strict_invalid=sum(r["strict_answer"] is None for r in cell),
                                  visible_invalid=sum(r["visible_answer"] is None for r in cell),**describe(cell)))
    bins=[]
    for low,high in ((1,128),(129,255),(256,256),(257,512),(513,1024),(1025,1535),(1536,1536)):
        if low>limit: continue
        bins.append(dict(length_inclusive=[low,high],**describe([r for r in sub if low<=r["generated_tokens"]<=high])))
    return dict(**describe(sub),stop_cross=cross,length_bins=bins,
                early=describe([r for r in sub if not r["hit_cap"]]),at_cap=describe([r for r in sub if r["hit_cap"]]),
                label_locations_by_final_tag_state=dict(Counter(r["first_answer_location"]+
                    ("/tag_still_open_at_stop" if r["final_depth"] else "/no_open_tag_at_stop") for r in sub)),
                disagreements=sum(r["strict_answer"]!=r["visible_answer"] for r in sub))


def publish(path,data):
    if path.exists():
        assert path.read_bytes()==data
        return
    with path.open("xb") as f: f.write(data)


def audit(limit):
    folder=RUN/("online_generate" if limit==256 else "online_generate_1536")
    source=folder/"predictions.jsonl"
    keyfile=DATA/"key.jsonl"
    qs={r["opaque_id"]:r for r in rows(DATA/"public.jsonl")}
    keys={r["opaque_id"]:r for r in rows(keyfile)}
    manifest=json.loads((folder/"manifest.json").read_bytes())
    assert digest(source)==manifest["predictions_sha256"] and manifest["max_new_tokens"]==limit
    items=[]
    for r in rows(source):
        oid=r["opaque_id"];q=qs[oid];k=keys[oid]
        t=r["completion"]; candidate=FINAL.search(t)
        primary=candidate[1].upper() if candidate else None
        visible, visible_rule=parse_answer(t,q)
        before=tag_state(t[:candidate.start()]) if candidate else None
        final_depth, unmatched=tag_state(t)
        assert r["predicted_option"]==primary
        count=len(r["completion_ids"])
        assert r["n_generated_tokens"]==count and count<=limit and r["hit_length_cap"]==(count==limit)
        if r["stop_reason"]=="length": assert count==limit
        if r["stop_reason"]=="answer_line": assert primary is not None
        items.append(dict(opaque_id=oid,pair_id=k["pair_id"],quantity=k["quantity"],modality=k["modality"],
                     gold=k["gold"],strict_answer=primary,visible_answer=visible,visible_rule=visible_rule,
                     strict_correct=primary==k["gold"],visible_correct=visible==k["gold"],
                     first_answer_location="absent" if not candidate else ("inside" if before[0] else "outside"),
                     first_answer_char_span=candidate.span() if candidate else None,final_depth=final_depth,
                     excess_close_tags=unmatched,opening_tags=t.count("<think>"),closing_tags=t.count("</think>"),
                     generated_tokens=count,hit_cap=count==limit,stop_reason=r["stop_reason"]))
    assert len(items)==len({r["opaque_id"] for r in items})==len(keys)==384
    groups={m:group_summary([r for r in items if m=="all" or r["modality"]==m],limit)
            for m in ("direct","derived","all")}
    example=[]
    for oid in ("ve28b7d2854e31b8f0c79","v53482ed1943ddf2a4ed3"):
        row=next(x for x in items if x["opaque_id"]==oid)
        if row["strict_answer"]!=row["visible_answer"]:
            example.append(row)
    report=dict(limit=limit,source_sha256=digest(source),key_sha256=digest(keyfile),runner_sha256=digest(Path(__file__)),
                definition="Inside means an unmatched literal <think> preceded the first matching canonical line; "
                           "outside excludes any open tag at that character position. The canonical stop rule "
                           "does not inspect tags. Early means strictly fewer tokens than the budget. A line may "
                           "be complete in text at the cap even when the recorded stop reason is length.",
                groups=groups,examples=example,
                native_comparison="Native KEV Pointer and constrained Qwen first-letter scores have no generated "
                                  "answer text, stopping event or thought-tag location. These diagnostics describe "
                                  "the raw Qwen generative outputs only.")
    dest=RUN/"analysis_1536"
    dest.mkdir(parents=True,exist_ok=True)
    publish(dest/f"answer_location_{limit}.json",(json.dumps(report,ensure_ascii=False,indent=2)+"\n").encode())
    publish(dest/f"answer_location_rows_{limit}.jsonl","".join(json.dumps(x,ensure_ascii=False)+"\n" for x in items).encode())
    print(json.dumps({m:{k:v for k,v in d.items() if k in ("n","median","length_q1","length_q3","canonical_outside","canonical_inside","no_canonical_line","strict_valid","visible_valid","strict_correct","visible_correct")} for m,d in groups.items()}))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--limit",type=int,choices=[256,1536],required=True)
    audit(parser.parse_args().limit)
