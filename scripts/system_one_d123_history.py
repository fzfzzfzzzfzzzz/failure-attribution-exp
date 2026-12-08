"""Read-only split and answer-parser regression audit of the first-stage experiment."""
from collections import Counter
from itertools import combinations
import json
import re
from pathlib import Path

from system_one_d123_data import ROOT,OLD,OUT,checksum,read_rows,freeze_rows,execute
from system_one_lm_baselines import parse_answer


def identity(r):
    return r["dataset"],r["qid"]


def visible_letter_cues(text):
    """Independent diagnostic for conflicting explicit visible letter declarations."""
    visible=text.rsplit("</think>",1)[-1] if "</think>" in text else text.split("<think>",1)[0]
    visible=re.split(r"(?im)^\s*(?:question|problem|example)\s*(?:\d+\s*)?:\s*\S",visible,1)[0]
    visible=visible.replace("**","").replace("`","")
    return re.findall(r"(?im)\b(?:answer|choice|option)\s*(?:is|:|=)\s*(?:choice |option )?\(?([A-E])\)?(?=\s*$|[.!,):\-])",visible)


def main():
    old={n:read_rows(OLD/f"{n}.jsonl") for n in ("train","panel","confirmation")}
    splits={"old_train":old["train"],"old_dev":[r for r in old["panel"] if r["split"]=="dev"],
            "old_eval":[r for r in old["panel"] if r["split"]=="evaluation"],"old_confirm":old["confirmation"]}
    current=("train","dev","confirm","ood","real_train","real_confirm","who_regression")
    splits.update({s:read_rows(OUT/f"{s}.jsonl") for s in current})
    groups={s:{(r["dataset"],r["group"]) for r in rows} for s,rows in splits.items()}
    ids={s:set(map(identity,rows)) for s,rows in splits.items()}
    overlap=[]
    for a,b in combinations(splits,2):
        pair=dict(left=a,right=b,id_overlap=len(ids[a]&ids[b]),group_overlap=len(groups[a]&groups[b]))
        overlap.append(pair)
        assert pair["id_overlap"]==pair["group_overlap"]==0,pair
    registry=[]
    for split,rows in splits.items():
        registry.extend(dict(usage=split,dataset=q["dataset"],qid=q["qid"],group=q["group"]) for q in rows)
    freeze_rows(OUT/"split_registry.jsonl",registry)
    ps={identity(r):r for r in old["confirmation"]}
    labels={identity(r):r["gold"] for r in read_rows(OLD/"confirmation_labels.jsonl")}
    scored=read_rows(OLD/"confirmation_budget_scores/scored.jsonl")
    baseline={arm:dict(Counter(r["dataset"] for r in scored if r["method"]==arm and r["correct"])) for arm in ("E0","E6","E2","E2-long")}
    assert baseline["E0"]=={"AQuA-RAT":23,"CommonsenseQA":38} and baseline["E2-long"]=={"AQuA-RAT":40,"CommonsenseQA":32}
    assert sum(baseline["E6"].values())==63
    reference=read_rows(OLD/"confirmation_lm/predictions.jsonl")
    audit=[]
    for r in reference:
        if r["method"] not in ("E2","E2-long"):
            continue
        q=ps[identity(r)]
        predicted,rule=parse_answer(r["completion"],{"candidates":q["candidates"]})
        assert predicted==r["prediction"]
        capped=r["output_tokens"]==r["max_new_tokens"] and not r["ended_with_eos"]
        unclosed="<think>" in r["completion"] and "</think>" not in r["completion"]
        cues=visible_letter_cues(r["completion"])
        ambiguous=len(set(cues))>1
        if predicted is not None:
            reason="valid_correct" if predicted in labels[identity(r)] else "valid_wrong"
        elif ambiguous:
            reason="invalid_conflicting_explicit_letters"
        elif capped:
            reason="cap_unclosed_think" if unclosed else "cap_no_recognized_visible_answer"
        else:
            reason="complete_no_recognized_visible_answer"
        audit.append(dict(dataset=q["dataset"],qid=q["qid"],method=r["method"],parsed=predicted,rule=rule,
            reached_cap=capped,unclosed_think=unclosed,visible_explicit_letters=cues,
            conflicting_explicit_letters=ambiguous,gold_for_scoring=labels[identity(r)],reason=reason))
    freeze_rows(OUT/"historical_parser_items.jsonl",audit)
    old_gold={identity(r):r["gold"] for r in read_rows(OLD/"panel_labels.jsonl")}
    e5={}
    for r in read_rows(OLD/"native_e5/predictions.jsonl"):
        x=e5.setdefault((r["split"],r["method"]),[0,0]);x[0]+=r["prediction"] in old_gold[identity(r)];x[1]+=1
    assert e5["evaluation","E5_parent"]==[8,8] and e5["evaluation","E5_wrong"]==[3,8]
    frozen_prior=["manifest.json","confirmation_plan.json","native/start.json","trained_query/fit.json",
                  "trained_embedding/config.json","structure/config.json","lm/verification.json",
                  "confirmation_lm/verification.json","confirmation_budget_scores/scored.jsonl","native_e5/predictions.jsonl"]
    result=dict(old_baseline_correct=baseline,oracle_history={str(k):v for k,v in e5.items()},
        parser_summary=dict(Counter("|".join((r["dataset"],r["method"],r["reason"])) for r in audit)),
        observed_explicit_conflicts=dict(Counter(r["dataset"]+"|"+r["method"] for r in audit if r["conflicting_explicit_letters"])),
        parser_sha256=checksum(ROOT/"scripts/system_one_lm_baselines.py"),historical_hashes={f:checksum(OLD/f) for f in frozen_prior},
        usage="Phase-1 train/dev/eval/confirmation are all historical for phase 2. Prior 96-row training set and distinct 96-row AQuA/CSQA confirmation are never reused. Who regression uses previously exposed P3 development groups and is not a new benchmark test.",
        split_counts={k:len(v) for k,v in splits.items()},pairwise_intersections=overlap)
    freeze_rows(OUT/"historical_audit.json",[result])
    print(result["parser_summary"])


if __name__=="__main__":
    main()
