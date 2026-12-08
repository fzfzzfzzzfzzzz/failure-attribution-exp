"""Pre-score strict re-export; both panels retain v1 inputs, row order, donors and budgets."""
import json
from pathlib import Path
import re
import string
from collections import Counter

import system_one_partial_prefix_data as v1


ROOT=Path(__file__).resolve().parents[1]
RUN=ROOT/"results/system_one_partial_prefix_20261203"
SALT={"archived":v1.SALT,"blind":"partial-prefix-dev-v1"}
BLIND_SHA="9b7f3332c022c0d8e056d00d791fc752312531de19c83e0cf3e49a7681119033"
# Only actual uppercase display codes. Decorative punctuation/markdown around the letter is allowed.
DECOR=r"[^\w\s<>]*"
AFTER=r"(?:</?(?:think|analysis|reasoning|final|answer)\b|<\|(?:im_end|endoftext|eot_id)\|>|\Z)"


def boundaries(text,items):
    code="["+string.ascii_uppercase[:len(items)]+"]"
    line=rf"(?m)^[^\S\r\n]*{DECOR}[ \t]*{code}[ \t]*{DECOR}[ \t]*(?=\r?$|(?i:{AFTER}))"
    terminal=rf"(?<!\w){code}[ \t]*{DECOR}\s*(?=(?i:{AFTER}))"
    hits=[]
    for rule,pattern in (("isolated_display_letter_line",line),("display_letter_before_end_or_tag",terminal)):
        match=re.search(pattern,text)
        if match:
            hits.append((match.start(),rule))
    return min(hits,default=(len(text),None),key=lambda r:r[0])


def has_content(text,items):
    literal="".join(c for c in text if c.isalnum())
    return bool(literal) and not (len(literal)==1 and literal in string.ascii_uppercase[:len(items)])


def read(path):
    return [json.loads(x) for x in path.read_bytes().splitlines() if x.strip()]


def raw(panel,name,tok):
    ks=set(map(v1.key,panel))
    file=v1.PREVIOUS/"lm/base.jsonl" if name=="archived" else RUN/name/"teacher_raw.jsonl"
    checksum=v1.sha(file.read_bytes())
    assert checksum==(v1.SOURCE_SHA if name=="archived" else BLIND_SHA)
    allowed={"dataset","qid","split","method","completion","completion_ids"}
    values={}
    for line in file.read_bytes().splitlines():
        r=json.loads(line,object_pairs_hook=lambda ps:{k:v for k,v in ps if k in allowed})
        if name=="archived" and (r["split"]!="dev" or r["method"]!="E2"):
            continue
        k=v1.key(r)
        assert k in ks and k not in values
        assert r["completion"]==tok.decode(r["completion_ids"],skip_special_tokens=True)
        values[k]=r["completion"]
    assert set(values)==ks
    return values,checksum


def export(name,tok):
    origin=RUN/name
    dest=origin/"strict"
    dest.mkdir(exist_ok=True,parents=True)
    panel=read(origin/"panel.jsonl")
    meta={v1.key(r):r for r in panel}
    strict_plan=dict(scope="Fixed after independent text-only audit; no evaluator outputs read.",
        version="strict_v2",prior_module_sha256=v1.sha(Path(v1.__file__).read_bytes()),
        strict_module_sha256=v1.sha(Path(__file__).read_bytes()),same_donor_salt=SALT[name],budgets=v1.BUDGETS,
        punctuation=DECOR,terminal_markers=AFTER,
        added_rule="Cut raw source text before the first isolated uppercase display letter on a line or preceding a termination/thinking marker or stream end. Never concatenate text across any boundary. Then apply all v1 cleaning rules.",
        after_length_matching="If either matched decoded text has no alphanumeric content or contains only one display letter ignoring punctuation/whitespace, both arms get zero tokens. All rows stay in the comparison.")
    v1.freeze(dest/"protocol.json",(json.dumps(strict_plan,indent=2)+"\n").encode())
    texts,source_sha=raw(panel,name,tok)
    truncated={}; reasons={}
    for k,s in texts.items():
        before,typ=boundaries(s,meta[k]["candidates"])
        orig,old=v1.clean_prefix(s,meta[k])
        shorter,pre=v1.clean_prefix(s[:before],meta[k])
        assert orig.startswith(shorter)
        truncated[k]=s[:before]
        effective=typ is not None and before<=old["stop_char"]
        reasons[k]=dict(source_text_sha256=v1.sha(s.encode()),
            pretruncated_text_sha256=v1.sha(truncated[k].encode()),first_extra_boundary_char=before if typ else None,
            extra_boundary=typ,extra_boundary_precedes_original_stop=effective,
            stop_reason=typ if effective else pre["stop_reason"],original_v1_stop_reason=old["stop_reason"])
    rows,trace=v1.make_interventions(panel,truncated,tok,salt=SALT[name])
    for r in trace:
        r.update(reasons[v1.key(r)])
    prev={(r["dataset"],r["qid"],r["budget"]):r for r in read(origin/"interventions.jsonl")}
    assert len(prev)==len(rows)
    diffs=[]
    for r in rows:
        k=v1.key(r);d=(k[0],r["donor_qid"])
        prevrow=prev[(*k,r["budget"])]
        assert r["donor_qid"]==prevrow["donor_qid"] and r["realized_tokens"]<=prevrow["realized_tokens"]
        own=has_content(r["own_text"],meta[k]["candidates"])
        # Both receiver and donor displays are checked for a degenerate donor prefix.
        other=has_content(r["donor_text"],meta[d]["candidates"]) and has_content(r["donor_text"],meta[k]["candidates"])
        before=r["realized_tokens"]
        if not own or not other:
            r.update(realized_tokens=0,own_ids=[],donor_ids=[],own_text="",donor_text="",
                     own_cut_ends_replacement=False,donor_cut_ends_replacement=False)
        r.update(own_stop_reason=reasons[k]["stop_reason"],donor_stop_reason=reasons[d]["stop_reason"],
                 matched_before_content_check=before,empty_own_after_matching=not own,empty_donor_after_matching=not other)
        assert len(r["own_ids"])==len(r["donor_ids"])==r["realized_tokens"]
        changed=(r["own_ids"]!=prevrow["own_ids"] or r["donor_ids"]!=prevrow["donor_ids"])
        diffs.append(dict(dataset=k[0],qid=k[1],donor_qid=d[1],budget=r["budget"],changed=changed,
                          v1_tokens=prevrow["realized_tokens"],strict_tokens=r["realized_tokens"],
                          own_reason=r["own_stop_reason"],donor_reason=r["donor_stop_reason"],
                          fallback_to_zero=not own or not other))
    outputs={"panel.jsonl":(origin/"panel.jsonl").read_bytes(),"interventions.jsonl":v1.as_jsonl(rows),
             "cleaning_audit.jsonl":v1.as_jsonl(trace),"changes_from_v1.jsonl":v1.as_jsonl(diffs)}
    for fn,content in outputs.items():
        v1.freeze(dest/fn,content)
    stats={}
    for b in v1.BUDGETS:
        sub=[r for r in diffs if r["budget"]==b]
        stats[str(b)]=dict(n=len(sub),changed=sum(r["changed"] for r in sub),
            empty=sum(r["strict_tokens"]==0 for r in sub),v1_tokens=sum(r["v1_tokens"] for r in sub),
            strict_tokens=sum(r["strict_tokens"] for r in sub),strict_at_budget=sum(r["strict_tokens"]==b for r in sub))
    manifest=dict(n_items=len(panel),task_counts=Counter(r["dataset"] for r in panel),source_sha256=source_sha,
                  source_option_visible=name=="archived",tokenizer_sha256=v1.TOKENIZER_SHA,
                  prior_interventions_sha256=v1.sha((origin/"interventions.jsonl").read_bytes()),
                  protocol_sha256=v1.sha((dest/"protocol.json").read_bytes()),coverage=stats,
                  read_label_files=False,used_reference_predictions=False,pairing_same_as_v1=True,
                  outputs_sha256={k:v1.sha(v) for k,v in outputs.items()})
    v1.freeze(dest/"manifest.json",(json.dumps(manifest,indent=2,ensure_ascii=False)+"\n").encode())
    print(name,json.dumps(stats),flush=True)


def main():
    from transformers import AutoTokenizer
    path=ROOT/".cache/huggingface/hub/models--Qwen--Qwen3.5-4B-Base/snapshots"/v1.BASE
    assert v1.sha((path/"tokenizer.json").read_bytes())==v1.TOKENIZER_SHA
    tok=AutoTokenizer.from_pretrained(path,local_files_only=True)
    for panel in ("archived","blind"):
        export(panel,tok)


if __name__=="__main__":
    main()
