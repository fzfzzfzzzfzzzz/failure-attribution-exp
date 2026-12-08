"""Prepare label-blind, same-task matched partial reasoning prefixes for KEV."""
from collections import Counter, defaultdict
import hashlib
import importlib.metadata as packages
import json
from pathlib import Path
import re
import string

from system_one_lm_baselines import BASE, render


ROOT=Path(__file__).resolve().parents[1]
PREVIOUS=ROOT/"results/system_one_recovery_20261202"
OUT=ROOT/"results/system_one_partial_prefix_20261203/archived"
BUDGETS=(32,96)
SALT="system-one-partial-prefix-archived-dev-20261203-v1"
PANEL_SHA="777dd9cbbd7328dbc99fdc3abc6c04f89deabff50ea85a39c1cf6800aab80f2a"
SOURCE_SHA="80daa68d8cdf8b4607219549bd36e9f2fb451e01f622cf4aa82ee88be0e1b446"
TOKENIZER_SHA="fe000e3ed39ed12b8d2481d527d44f93c65d37e87645d2dcc80d1bf9d50d2927"
HEADERS = [
    r"^\s*<think>\s*",
    r"^\s*(?:\*\*)?(?:reasoning|analysis|solution|working)(?:\*\*)?\s*:\s*(?:\*\*)?\s*",
    r"^\s*(?:let['’]s (?:think|work (?:this|it) out)|let us think) step by step[.!:\s]*",
    r"^\s*(?:we (?:are|were) (?:given|asked)|(?:the )?(?:question|problem) (?:is|asks))\s*:\s*",
]
STOPS = [
    ("thinking_or_control_boundary",r"</?think\b[^>]*>|<\|[^>]*\|>|</?(?:analysis|answer|reasoning|final)\b[^>]*>"),
    ("conclusion_cue",r"\b(?:therefore|thus|hence|consequently|in conclusion|in summary|to summarize|we (?:can )?conclude|the conclusion is)\b|\\boxed\s*\{|(?m:^\s*####)"),
    ("answer_cue",r"\b(?:(?:correct|final|right|best)\s+(?:answer|result|value|selection|response)|(?:the\s+)?answer\s*(?:is\b|must\b|would\b|should\b|will\b|=|:)|(?:the\s+)?(?:result|solution)\s*(?:is\b|=|:)|(?:my|our)\s+answer)"),
    ("option_nomination",r"\b(?:choices?|options?|candidates?|alternatives?|we (?:choose|select|pick)|I (?:choose|select|pick)|corresponds? to|matches (?:the|a) (?:choice|option))\b"),
]


def sha(data):
    return hashlib.sha256(data).hexdigest()


def freeze(path,data):
    if path.exists():
        if path.read_bytes()!=data:
            raise FileExistsError(f"Different artifact already exists: {path}")
    else:
        with path.open("xb") as f:
            f.write(data)


def as_jsonl(rows):
    return "".join(json.dumps(r,ensure_ascii=False,allow_nan=False)+"\n" for r in rows).encode()


def key(row):
    return row["dataset"],row["qid"]


def protocol():
    return dict(version=1,budgets=list(BUDGETS),opening_removals=HEADERS,fixed_stop_patterns=STOPS,
        literal_stop_rules=[
            "display-label markers A. / A) / (A) and equivalent menu letters; option-letter correctness statements",
            "explicit mention of a non-letter stable candidate id",
            "standalone exact option text containing >=2 letters, regardless of its correctness; ignore case and permit flexible internal whitespace",
            "two distinct complete menu values separated by comma/semicolon/slash/or/and, including numeric menus"],
        truncation="Remove repeated leading whitespace/known opening markers. Cut before earliest stop cue. Trim edge whitespace. Fields never use scoring labels or prior predictions.",
        numbers="A lone ordinary numeric occurrence need not name an option. Numerical intermediates and implicit conclusions can survive; audit independently.",
        content="Empty if the remaining prefix has no alphanumeric character; generic paraphrases may remain.",
        matching="Within dataset, sort rows by SHA256(salt|dataset|qid) and qid. Use the next qid in a cycle; independent of text, outcomes and order in file.",
        lengths="Direct encoding with released KEV tokenizer, no special tokens. For each receiver and budget use the first min(budget, own_available, donor_available) IDs of each stream, including zeros. Record decoded text from these exact IDs.",
        frozen_script_sha256=sha(Path(__file__).read_bytes()))


def literal_pattern(value):
    parts=value.strip().split()
    return r"(?<!\w)"+r"\s+".join(re.escape(s) for s in parts)+r"(?!\w)"


def clean_prefix(text,row):
    start=0
    while True:
        start+=len(text[start:])-len(text[start:].lstrip())
        header=next((m for p in HEADERS if (m:=re.match(p,text[start:],re.I))),None)
        if not header:
            break
        start+=header.end()
    body=text[start:]
    labels=string.ascii_uppercase[:len(row["candidates"])]
    assert 1<len(labels)==len(row["candidates"])<=26
    letter=f"[{labels}]"
    # Case-sensitive letters avoid treating the English article 'a' as a nomination.
    checks=[(name,p,re.I) for name,p in STOPS]
    checks.append(("display_label",rf"(?<!\w)(?:\({letter}\)|{letter}[.):](?=\s|$)|{letter}\s+(?i:is (?:correct|the answer|right)))",0))
    options=[str(o["text"]).strip() for o in row["candidates"] if str(o["text"]).strip()]
    for o in row["candidates"]:
        sid=str(o["id"])
        if len(sid)>1 and not sid.isdecimal():
            checks.append(("stable_candidate_id",literal_pattern(sid),re.I))
    for value in options:
        if sum(c.isalpha() for c in value)>=2:
            checks.append(("verbatim_option_text",literal_pattern(value),re.I))
    sep=r"\s*(?:[,;/|]\s*(?:(?:or|and)\s+)?|\s+(?:or|and)\s+)\s*"
    for a in options:
        for b in options:
            if a.casefold()!=b.casefold():
                checks.append(("copied_menu_values",literal_pattern(a)+sep+literal_pattern(b),re.I))
    matches=[]
    for priority,(reason,pattern,flags) in enumerate(checks):
        match=re.search(pattern,body,flags)
        if match:
            matches.append((match.start(),priority,reason))
    end,_,reason=min(matches,default=(len(body),-1,"source_end_or_length_cap"))
    fragment=body[:end].rstrip()
    if not any(c.isalnum() for c in fragment):
        fragment=""
    return fragment,dict(content_start_char=start,stop_char=start+end,stop_reason=reason,
                         removed_opening_chars=start,cleaned_char_count=len(fragment))


def make_interventions(panel,trajectories,tok,*,salt,budgets=BUDGETS):
    """Build both arms without accepting labels, prior choices or any criterion for sampling."""
    items={key(q):q for q in panel}
    assert len(items)==len(panel) and items.keys()==trajectories.keys()
    assert not any(set(q)&{"gold","gold_id","gold_ids","answerKey","prediction","rationale"} for q in panel)
    assert len(set(budgets))==len(budgets) and all(isinstance(b,int) and b>0 for b in budgets)
    seqs,audits,donors,groups={},{},{},defaultdict(list)
    reserved=set(tok.all_special_ids)
    reserved.update(tok.convert_tokens_to_ids(t) for t in ("<think>","</think>","<|fim_prefix|>","<|fim_middle|>","<|box_start|>","<|box_end|>","<|fim_suffix|>"))
    for k,q in items.items():
        text=trajectories[k]
        if not isinstance(text,str):
            raise TypeError("Expected decoded source text only")
        fragment,detail=clean_prefix(text,q)
        ids=tok.encode(fragment,add_special_tokens=False)
        if set(ids)&reserved:
            raise ValueError("Cleaned prefix still contains a control token: "+str(k))
        seqs[k]=ids
        audits[k]=dict(dataset=k[0],qid=k[1],source_text_sha256=sha(text.encode()),
                       cleaned_text_sha256=sha(fragment.encode()),available_tokens=len(ids),**detail)
        groups[k[0]].append(k)
    for task,members in groups.items():
        if len(members)<2:
            raise ValueError("No distinct same-task donor: "+task)
        ranked=sorted(members,key=lambda k:(sha(f"{salt}|{k[0]}|{k[1]}".encode()),k[1]))
        donors.update(zip(ranked,ranked[1:]+ranked[:1]))
    rows=[]
    for k in items:
        other=donors[k]
        assert k!=other and k[0]==other[0]
        audits[k]["donor_qid"]=other[1]
        for budget in budgets:
            n=min(budget,len(seqs[k]),len(seqs[other]))
            own=seqs[k][:n];donor=seqs[other][:n]
            ot=tok.decode(own,skip_special_tokens=False,clean_up_tokenization_spaces=False)
            dt=tok.decode(donor,skip_special_tokens=False,clean_up_tokenization_spaces=False)
            rows.append(dict(dataset=k[0],qid=k[1],budget=budget,donor_qid=other[1],own_ids=own,donor_ids=donor,
                own_text=ot,donor_text=dt,realized_tokens=n,own_available_tokens=len(seqs[k]),donor_available_tokens=len(seqs[other]),
                own_stop_reason=audits[k]["stop_reason"],donor_stop_reason=audits[other]["stop_reason"],
                own_cut_ends_replacement=ot.endswith("\ufffd"),donor_cut_ends_replacement=dt.endswith("\ufffd")))
    return rows,list(audits.values())


def archived():
    from transformers import AutoTokenizer
    OUT.mkdir(exist_ok=True,parents=True)
    design=protocol()
    design.update(source="historical bare-base E2, greedy, max_new_tokens=640; only tagged dev, no selection on correctness",
                  donor_salt=SALT)
    freeze(OUT/"cleaning_protocol.json",(json.dumps(design,indent=2,ensure_ascii=False)+"\n").encode())
    public=PREVIOUS/"panel.jsonl";source=PREVIOUS/"lm/base.jsonl";meta=PREVIOUS/"lm/base.meta.json"
    assert sha(public.read_bytes())==PANEL_SHA and sha(source.read_bytes())==SOURCE_SHA
    model=json.loads(meta.read_bytes())
    assert model["base"]==BASE and model["adapter"] is None and model["limit"]==640 and not model["do_sample"]
    panel=[q for line in public.read_bytes().splitlines() if (q:=json.loads(line))["split"]=="dev"]
    assert Counter(q["dataset"] for q in panel)=={"AQuA-RAT":8,"CommonsenseQA":8,"RegisterMod10":8,"Who&When-Pro":4}
    items={key(q):q for q in panel}
    # Source rows include an archived evaluator's answer fields. Project onto trajectory fields only.
    allowed={"dataset","qid","split","method","prompt_sha256","completion","completion_ids","max_new_tokens"}
    def only_source(pairs):
        return {k:v for k,v in pairs if k in allowed}
    tok_path=ROOT/".cache/huggingface/hub/models--Qwen--Qwen3.5-4B-Base/snapshots"/BASE
    assert sha((tok_path/"tokenizer.json").read_bytes())==TOKENIZER_SHA
    tok=AutoTokenizer.from_pretrained(tok_path,local_files_only=True)
    traces={}
    for line in source.read_bytes().splitlines():
        r=json.loads(line,object_pairs_hook=only_source)
        if r["method"]!="E2" or r["split"]!="dev":
            continue
        k=key(r)
        assert k in items and k not in traces and r["max_new_tokens"]==640
        assert sha(render(items[k]).encode())==r["prompt_sha256"]
        assert tok.decode(r["completion_ids"],skip_special_tokens=True)==r["completion"]
        traces[k]=r["completion"]
    rows,audit=make_interventions(panel,traces,tok,salt=SALT)
    outputs={"panel.jsonl":as_jsonl(panel),"interventions.jsonl":as_jsonl(rows),"cleaning_audit.jsonl":as_jsonl(audit)}
    for name,raw in outputs.items():
        freeze(OUT/name,raw)
    sizes={}
    for b in BUDGETS:
        vals=[r["realized_tokens"] for r in rows if r["budget"]==b]
        sizes[str(b)]=dict(items=len(vals),empty=vals.count(0),at_budget=vals.count(b),total_tokens=sum(vals))
    manifest=dict(n_items=len(panel),interventions=len(rows),coverage=sizes,source_sha256=SOURCE_SHA,
        source_meta_sha256=sha(meta.read_bytes()),source_panel_sha256=PANEL_SHA,tokenizer_sha256=TOKENIZER_SHA,
        tokenizer_config_sha256=sha((tok_path/"tokenizer_config.json").read_bytes()),base_revision=BASE,
        tokenizer_class=type(tok).__name__,transformers=packages.version("transformers"),tokenizers=packages.version("tokenizers"),
        protocol_sha256=sha((OUT/"cleaning_protocol.json").read_bytes()),script_sha256=sha(Path(__file__).read_bytes()),
        outputs_sha256={k:sha(v) for k,v in outputs.items()},read_label_files=False,used_reference_predictions=False,
        allowed_archived_trajectory_fields=sorted(allowed),source_option_visible=True)
    freeze(OUT/"manifest.json",(json.dumps(manifest,indent=2,ensure_ascii=False)+"\n").encode())
    print(json.dumps(sizes))


if __name__=="__main__":
    archived()
