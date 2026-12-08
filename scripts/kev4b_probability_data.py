"""Freeze fresh, answer-isolated panels for the native KEV probability study."""
import argparse
from collections import Counter
from fractions import Fraction
import hashlib
import json
from pathlib import Path
import re
import urllib.request

from choice_response_data import (AQUA_COMMIT, INSTRUCTION, MENU_REFERENCE, ROOT, aqua_rows,
                                  as_jsonl, exclusion, frozen_write, norm, rows, sha)
from kev4b_signal_newdata import CACHE, candidates, previous_inputs, shingles, similar, words


DEST=ROOT/"results/kev4b_probability_20261202"
SEED="kev4b-probability-study-confirm-reserve-v1"
TRAIN= CACHE/"aqua_train_26b64ed.jsonl"
TRAIN_URL=f"https://raw.githubusercontent.com/google-deepmind/AQuA/{AQUA_COMMIT}/train.json"
TRAIN_SHA="35b70c7cb1660c34d302bb932dfd3656ce3d05e8c982c797767fec31d7d1e0ba"
TRAIN_BLOB="a805bddefde8d70fdb66ff7ab85a1999bdc3eece"
TASKS=("CommonsenseQA","AQuA-RAT")
NUMBER=r"(?:\d+(?:\.\d+)?|\.\d+)"
VALUE=re.compile(rf"([+-]?{NUMBER})(?:\s*/\s*([+-]?{NUMBER}))?\s*(%|[a-z°²³]+)?")


def option_key(text):
    text=norm(text).replace("−","-").rstrip(".!?").strip()
    # Preserve leading decimal points and collapse thousands separators only on numeric strings.
    numeric=re.sub(r"(?<=\d),(?=\d{3}(?:,|\D|$))","",text)
    match=VALUE.fullmatch(numeric)
    if match and (not match[2] or Fraction(match[2])!=0):
        value=Fraction(match[1])/(Fraction(match[2]) if match[2] else 1)
        unit=match[3] or ""
        if unit=="%":
            value,unit=value/100,""
        return ("number",value,unit)
    return ("text",text)


def order(ds,qid):
    return sha(json.dumps([SEED,ds,qid],separators=(",",":")).encode())


def training_rows():
    if not TRAIN.exists():
        with urllib.request.urlopen(TRAIN_URL,timeout=100) as response:
            raw=response.read()
        if sha(raw)!=TRAIN_SHA:
            raise ValueError("AQuA official training checksum differs")
        frozen_write(TRAIN,raw)
    raw=TRAIN.read_bytes()
    if sha(raw)!=TRAIN_SHA or hashlib.sha1(b"blob "+str(len(raw)).encode()+b"\x00"+raw).hexdigest()!=TRAIN_BLOB:
        raise ValueError("Unrecognized AQuA train blob")
    items=list(aqua_rows(TRAIN))
    for r in items:
        r["id"]="train:"+r["id"]
    return items,dict(source_split="train",url=TRAIN_URL,revision=AQUA_COMMIT,git_blob=TRAIN_BLOB,
                      path=TRAIN.relative_to(ROOT).as_posix(),sha256=TRAIN_SHA,rows=len(items))


def previous():
    ids,stems,hashes,_=previous_inputs()
    # Unprefixed historical AQuA line numbers came from the development split.
    ids["AQuA-RAT"]={str(k) if ":" in str(k) else "dev:"+str(k) for k in ids["AQuA-RAT"]}
    for name in ("kev4b_signal_search_20261201","kev4b_three_20261201"):
        directory=ROOT/"results"/name
        path=directory/"inputs.jsonl"
        digest=sha(path.read_bytes())
        if digest!=json.loads((directory/"data_manifest.json").read_text(encoding="utf8"))["inputs_sha256"]:
            raise ValueError(f"Prior cohort checksum mismatch: {name}")
        hashes[path.relative_to(ROOT).as_posix()]=digest
        for r in rows(path):
            ids[r["dataset"]].add(r["qid"])
            stems[r["dataset"]].add(norm(r["evidence"]))
    return ids,stems,hashes


def freeze(out):
    ids,stems,hashes=previous()
    known={words(s) for ds in TASKS for s in stems[ds]}
    all_shingles=[shingles(w) for w in known]
    public=[];labels=[];sources={}
    src_cs,info_cs=candidates("CommonsenseQA")
    src_test,info_test=candidates("AQuA-RAT")
    src_train,info_train=training_rows()
    for ds,source,info,external in (
        ("CommonsenseQA",src_cs,info_cs,False),("AQuA-RAT",src_test,info_test,True),("AQuA-RAT",src_train,info_train,False)):
        if len({item["id"] for item in source})!=len(source):
            raise ValueError("Repeated source ID")
        # Protect the entire official test file against train/test near-duplicate exposure.
        if info["source_split"]=="train":
            for test in src_test:
                w=words(test["question"])
                if w not in known:
                    known.add(w);all_shingles.append(shingles(w))
        counts=Counter();n=0
        for item in sorted(source,key=lambda r:order(ds,r["id"])):
            stem=words(item["question"])
            sig=shingles(stem)
            options=[c["text"] for c in item["choices"]]
            reason=exclusion(item)
            if item["id"] in ids[ds] or stem in known:
                reason="historical/duplicate ID or normalized stem"
            elif not stem or [c["label"] for c in item["choices"]]!=list("ABCDE"):
                reason="invalid stem or option IDs"
            elif any(MENU_REFERENCE.search(norm(v)) for v in options):
                reason="explicit cross-option reference"
            elif ds=="AQuA-RAT" and any(norm(v).strip(" .!?")=="none" for v in options):
                reason="ambiguous bare None"
            elif len({option_key(v) for v in options})<5:
                reason="normalized or equivalent numeric option"
            elif not reason and similar(sig,all_shingles):
                reason="near historical/duplicate stem"
            if reason:
                counts[reason]+=1
                continue
            split="external" if external else ("confirm" if n<64 else "reserve")
            known.add(stem);all_shingles.append(sig)
            public.append(dict(dataset=ds,qid=item["id"],group=f"{ds}:{sha(norm(item['question']).encode())}",
                               split=split,source_split=info["source_split"],evidence=item["question"],
                               instruction=INSTRUCTION,question_id="answer",
                               candidates=[dict(id=c["label"],text=c["text"]) for c in item["choices"]]))
            labels.append(dict(dataset=ds,qid=item["id"],gold=[item["answerKey"]]))
            n+=1
            if not external and n==128:
                break
        if not external and n<128:
            raise ValueError(f"{ds}: insufficient independent questions")
        sources[ds+"/"+info["source_split"]]=dict(**info,selected=n,screened=n+sum(counts.values()),
                   excluded_among_screened=dict(counts),historical_ids=len(ids[ds]))
    if len({r["group"] for r in public})!=len(public) or len({(r["dataset"],r["qid"]) for r in public})!=len(public):
        raise ValueError("A source group or item is repeated")
    out.mkdir(parents=True,exist_ok=True)
    meta=dict(seed=SEED,task_splits={ds:dict(Counter(r["split"] for r in public if r["dataset"]==ds)) for ds in TASKS},
              selection="Hash-order official items; first 64 then next 64 eligible items per main task, all remaining eligible official AQuA test rows separately external",
              source_identity="AQuA train:<line>, test:<line>, and historical dev:<line> are distinct 1-indexed namespaces. CSQA uses its native dev question IDs.",
              eligibility="Official key, five distinct A-E choices, cross-option and figure filters, casefolded/NFKC and numeric option-equivalence filters",
              dedup="Exact normalized word stem and 4-word set Jaccard >= .85 against past inputs, official AQuA dev, previously accepted items and, for AQuA train, the entire official test split",
              scope="New to these project experiments. AQuA primary panels use upstream train; foundation-model exposure is unknown.",
              sources=sources,previous_sources_sha256=hashes,inputs_sha256=frozen_write(out/"inputs.jsonl",as_jsonl(public)),
              labels_sha256=frozen_write(out/"labels.jsonl",as_jsonl(labels)),code_sha256=sha(Path(__file__).read_bytes()))
    frozen_write(out/"data_manifest.json",(json.dumps(meta,ensure_ascii=False,indent=2)+"\n").encode())
    print(meta["task_splits"],meta["inputs_sha256"])


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out",default=DEST,type=Path)
    freeze(ap.parse_args().out)
