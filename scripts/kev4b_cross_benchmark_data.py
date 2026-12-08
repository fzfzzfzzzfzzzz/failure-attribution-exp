"""Build independent four-way ARC-Challenge and passage-clustered RACE-high test panels."""
from collections import Counter, defaultdict
import json
from pathlib import Path
import re
import subprocess
import tarfile
import tempfile
import urllib.request

import pyarrow.parquet as pq
from tokenizers import Tokenizer

from choice_response_data import INSTRUCTION, MENU_REFERENCE, ROOT, as_jsonl, frozen_write, norm, rows, sha
from kev4b_csqa_duels_data import LexicalIndex
from kev4b_invariance_replication_data import ANSWER_FRAGMENT
from kev4b_probability_data import option_key
from kev4b_signal_newdata import shingles, similar, words
from prepare_kev_mcq_deletion import CROSS_REFERENCE, FIGURE_REFERENCE


OUT = ROOT / "results/kev4b_cross_benchmark_20261202"
CACHE = ROOT / ".cache/kev_mcq_sources"
SEED = "kev4b-cross-science-reading-complete-four-option-external-v1"
SRC = {
    "arc": ("arc_challenge_test_210d026.parquet", "https://huggingface.co/datasets/allenai/ai2_arc/resolve/210d026faf9955653af8916fad021475a3f00453/ARC-Challenge/test-00000-of-00001.parquet", "62f03257e737aed263f55c6abf87c7bb0028a44a6bdd2a26eb1279eb42c1d1e9"),
    "race": ("race_cmu_official.tar.gz", "https://www.cs.cmu.edu/~glai1/data/race/RACE.tar.gz", "b2769cc9fdc5c546a693300eb9a966cec6870bd349fbc44ed5225f8ad33006e5"),
}
NAMES = {"arc":"ARC-Challenge", "race":"RACE-high"}
LETTERS = list("ABCD")
DRAW = 300
MULTI = re.compile(r"\b(?:select|choose|pick|name|mark)\s+(?:any\s+|the\s+)?(?:two|three|multiple|all)\b|\bwhich\s+(?:two|three)\s+(?:of|statements|answers|choices|descriptions)\b", re.I)
CROSS = re.compile(r"^\s*(?:both\s+|either\s+|neither\s+|option\s+|choice\s+|answer\s+)?[a-d][.)]?\s*(?:and|or|nor|&|,)\s*[a-d][.)]?\s*$|^\s*(?:option|choice|answer)\s+[a-d][.)]?\s*$", re.I)
NUMBERED = re.compile(r"^\s*(?:only\s+)?(?:[ivx]+|\d+|[①②③④⑤])\s*(?:[.,&+]|and|or|only|\s)+\s*(?:[ivx]+|\d+|[①②③④⑤])(?:[.,&\s+ivx\d①②③④⑤]*(?:\s+only)?)\s*$", re.I)
MISSING = re.compile(r"\b(?:underlined|underlined part|boldfaced|boldface|italicized|underlining)\b|\b(?:the|this|following)\s+(?:diagram|illustration|drawing|map|graph|figure|chart|picture)\s+(?:below|above|shows?|depicts?|illustrates?)|\b(?:based on|according to|as shown in|refer to|use|in)\s+(?:the|this)\s+(?:figure|diagram|graph|chart|picture|illustration|map)\b|\b(?:following|below)\s+(?:is a |are the )?(?:diagram|figure|diagramme|graph|illustration)\b", re.I)
FORMATS = re.compile(r"<\|[A-Za-z0-9_]+\|>")


def save(name, obj):
    raw = (json.dumps(obj, ensure_ascii=False, indent=2)+"\n").encode()
    return frozen_write(OUT/name,raw)


def rank(*parts):
    return sha(json.dumps([SEED,*parts],separators=(",",":")).encode())


def sources():
    paths, info = {}, {}
    for part,(filename,url,checksum) in SRC.items():
        p = CACHE/filename
        if not p.exists():
            with urllib.request.urlopen(url,timeout=90) as response:
                data=response.read()
            assert sha(data)==checksum
            frozen_write(p,data)
        assert sha(p.read_bytes())==checksum
        info[part]={"source_url":url,"source_sha256":checksum,"source_file":p.relative_to(ROOT).as_posix()}
        paths[part]=p
    arc, race, keys = {}, {}, {"arc":{}, "race":{}}
    for q in pq.read_table(paths["arc"]).to_pylist():
        id=q["id"]; labs=q["choices"]["label"]; texts=q["choices"]["text"]
        assert id not in arc and len(labs)==len(texts) and len(set(labs))==len(labs) and q["answerKey"] in labs
        arc[id]=(q["question"],texts,labs)
        keys["arc"][id]=labs.index(q["answerKey"])
    with tarfile.open(paths["race"]) as tar:
        for m in tar:
            if not m.isfile() or not re.fullmatch(r"RACE/test/high/\d+\.txt", m.name):
                continue
            q = json.load(tar.extractfile(m))
            aid=q["id"]
            assert aid=="high"+Path(m.name).name and aid not in race
            assert len(q["questions"])==len(q["options"])==len(q["answers"])
            items=[]
            for j,(stem,opts,a) in enumerate(zip(q["questions"],q["options"],q["answers"],strict=True)):
                id=f"{aid}#q{j+1}"
                assert id not in keys["race"] and len(opts)==4 and a in LETTERS
                keys["race"][id]=LETTERS.index(a)
                items.append((id,stem,opts))
            race[aid]=(q["article"],items)
    assert len(arc)==1172 and len(race)==1045 and len(keys["race"])==3498
    return arc,race,keys,info


def history(arc,race):
    valid = {q["id"]:q["question"] for q in pq.read_table(CACHE/"arc_validation.parquet").to_pylist()}
    assert len(valid)==299 and not set(valid)&set(arc)
    superset = list(arc)+list(valid)+list(race)
    tag = re.compile(rb"(?<![\w-])(?:" + b"|".join(re.escape(x.encode()) for x in sorted(superset,key=len,reverse=True)) + rb")(?![\w-])")
    passage_markers={k:json.dumps(v[0][:110],ensure_ascii=False)[1:-1] for k,v in race.items()}
    plan=[s for s in set(superset+list(passage_markers.values())) if s and "\n" not in s and "\r" not in s]
    roots=["results","data","research","reports","paper","build"]
    globs=["*.json","*.jsonl","*.csv","*.tsv","!data/processed/kev_mcq_deletion/validation_eligible.jsonl",
           "!results/"+OUT.name+"/**"]
    base=["rg","--hidden","--no-ignore",*[s for g in globs for s in ("-g",g)]]
    total=subprocess.check_output([*base,"--files",*roots],cwd=ROOT).splitlines()
    with tempfile.TemporaryDirectory() as temp:
        query=Path(temp)/"ids_and_passages.txt"
        query.write_text("\n".join(sorted(plan))+"\n",encoding="utf8")
        found=subprocess.check_output([*base,"-l","-F","-f",str(query),*roots],cwd=ROOT).splitlines()
        texts=Path(temp)/"passages.txt"
        texts.write_text("\n".join(sorted(set(passage_markers.values())))+"\n",encoding="utf8")
        cmd=subprocess.run([*base,"-l","-F","-f",str(texts),*roots],cwd=ROOT,capture_output=True)
        assert cmd.returncode in (0,1)
        passage_files=set(cmd.stdout.splitlines())
    matches,ids,seen_passages={},set(),set()
    for b in sorted(found):
        path=ROOT/b.decode()
        body=path.read_bytes()
        seen={x.decode() for x in tag.findall(body)}
        passage_ids={k for k,t in passage_markers.items() if t.encode() in body} if b in passage_files else set()
        if seen or passage_ids:
            matches[path.relative_to(ROOT).as_posix()]={"sha256":sha(body),"arc_test_ids":len(seen&arc.keys()),
                "arc_validation_ids":len(seen&valid.keys()),"race_article_ids":len(seen&race.keys()),"race_passages":len(passage_ids)}
            ids.update(seen)
            seen_passages.update(passage_ids)
    stems=set(valid.values())
    # Protect older question text even if the source identifiers are unrelated.
    priorfiles={}
    for p in sorted((ROOT/"results").rglob("*inputs.jsonl")):
        if OUT in p.parents:
            continue
        found_stems=set()
        for q in rows(p):
            if q.get("dataset") not in ("AQuA-RAT","CommonsenseQA","OpenBookQA","ARC-Challenge","RACE-high"):
                continue
            text=q.get("evidence") or q.get("question") or q.get("state")
            if isinstance(text,str) and text and len(text)<12000:
                found_stems.add(text)
        if found_stems:
            stems.update(found_stems)
            priorfiles[p.relative_to(ROOT).as_posix()]={"sha256":sha(p.read_bytes()),"unique_stems":len(found_stems)}
    audit={"searched_structured_files":len(total),"roots":roots,
           "excluded_unscored_catalog":"data/processed/kev_mcq_deletion/validation_eligible.jsonl",
           "matched_files":matches,"text_sources":priorfiles,"protected_texts_including_entire_arc_validation":len(stems),
           "historical_arc_test_ids":sorted(ids&arc.keys()),"historical_arc_validation_ids":sorted(ids&valid.keys()),
           "historical_race_article_ids_or_matched_passages":sorted((ids&race.keys())|seen_passages)}
    return audit,stems


def eligible(stem,opts):
    if len(opts)!=4 or not stem.strip() or any(not s.strip() for s in opts):
        return "missing text or not four alternatives"
    if len({option_key(s) for s in opts})!=4:
        return "duplicate or equivalent alternatives"
    if MULTI.search(stem) or any(CROSS.search(s) or CROSS_REFERENCE.search(s) or MENU_REFERENCE.search(s) or NUMBERED.fullmatch(s) for s in opts):
        return "multiple-response or cross-option reference"
    if MISSING.search(stem) or FIGURE_REFERENCE.search(stem):
        return "absent figure or missing typography"
    if ANSWER_FRAGMENT.search(stem):
        return "answer-key or solution fragment"


def row(part,k,g,w,stem,opts):
    return {"dataset":NAMES[part],"qid":k,"group":g,"split":w,"source_split":"test",
            "evidence":stem,"instruction":INSTRUCTION,"question_id":"answer",
            "candidates":[dict(id=x,text=y) for x,y in zip(LETTERS,opts,strict=True)]}


def arc_select(source,prior,old):
    index=LexicalIndex()
    for s in prior:
        index.add(words(s))
    out,ex=[],Counter()
    for k in sorted(source,key=lambda x:rank("arc",x)):
        stem,opts,labels=source[k]
        why=("historical source id" if k in old else eligible(stem,opts))
        if not why and labels not in (LETTERS,list("1234")):
            why="noncanonical source option identities"
        if not why:
            why=index.reason(words(stem))
        if why:
            ex[why]+=1
            continue
        index.add(words(stem))
        out.append(row("arc",k,"ARC:"+k,"confirm" if len(out)<DRAW else "reserve",stem,opts))
        if len(out)==2*DRAW:
            break
    assert len(out)==2*DRAW
    return out,{"exclusions_among_screened":dict(ex),"questions_screened":len(out)+sum(ex.values()),
                "numeric_label_questions_canonically_remapped":sum(source[r["qid"]][2]==list("1234") for r in out)}


def race_select(source,old):
    out,ex,question_ex=[],Counter(),Counter()
    global_grams=[shingles(words(source[k][0])) for k in old]
    articles=iter(sorted(source,key=lambda x:rank("race_article",x)))
    public_parts=[]
    for wave in ("confirm","reserve"):
        n=0
        while n<DRAW:
            aid=next(articles)
            passage,items=source[aid]
            grams=shingles(words(passage))
            if aid in old or similar(grams,global_grams):
                ex["historical or near-duplicate passage"]+=1
                continue
            if not passage.strip() or ANSWER_FRAGMENT.search(passage):
                ex["empty passage or answer-fragment marker"]+=1
                continue
            acceptable=[]
            local=LexicalIndex()
            for k,stem,opts in sorted(items,key=lambda q:rank("race_question",aid,q[0])):
                why=eligible(stem,opts) or local.reason(words(stem))
                if why:
                    question_ex[why]+=1
                else:
                    acceptable.append((k,stem,opts))
                    local.add(words(stem))
            take=min(len(acceptable),4,DRAW-n)
            if DRAW-n-take==1:
                take-=1
            if take<2:
                ex["fewer than two usable questions for remaining wave space"]+=1
                continue
            chosen=acceptable[:take]
            global_grams.append(grams)
            for k,stem,opts in chosen:
                evidence=f"Passage:\n{passage}\n\nQuestion:\n{stem}"
                out.append(row("race",k,"RACE:test:"+aid,wave,evidence,opts))
                public_parts.append({"qid":k,"article_id":aid,"question":stem,"passage_sha256":sha(passage.encode())})
            n+=take
    frozen_write(OUT/"race_question_map.jsonl",as_jsonl(public_parts))
    size=Counter(q["group"] for q in out)
    return out,{"excluded_articles_among_screened":dict(ex),"excluded_questions_among_screened_articles":dict(question_ex),
                "articles":len(size),"questions_per_article":dict(sorted(Counter(size.values()).items()))}


def finish(part,public,keys):
    assert len(public)==len(set(q["qid"] for q in public))==2*DRAW
    waves=defaultdict(set)
    for q in public:
        assert set(q)=={"dataset","qid","group","split","source_split","evidence","instruction","question_id","candidates"}
        assert [a["id"] for a in q["candidates"]]==LETTERS and all(set(a)=={"id","text"} for a in q["candidates"])
        waves[q["split"]].add(q["group"])
    assert waves["confirm"].isdisjoint(waves["reserve"])
    labels=[{"dataset":NAMES[part],"qid":q["qid"],"gold":[LETTERS[keys[q["qid"]]]]} for q in public]
    h={name:frozen_write(OUT/f"{part}_{name}.jsonl",as_jsonl(s)) for name,s in (("inputs",public),("labels",labels))}
    print(part,"ready",len(public),h["inputs"],flush=True)
    return {"wave_groups":{k:len(s) for k,s in waves.items()},"questions":len(public),"files_sha256":h}


def lengths(public):
    # This is the envelope before the independent collector recreates all 13 native requests.
    # Special delimiters each contribute one token, and stable IDs stay attached to the same text.
    p=next((ROOT/".cache/huggingface/hub/models--Qwen--Qwen3.5-4B-Base/snapshots").glob("*/tokenizer.json"))
    tok=Tokenizer.from_file(str(p))
    tok.no_truncation()
    def n(s):
        assert not FORMATS.search(s)
        return len(tok.encode(s,add_special_tokens=False).ids)
    ins=n(INSTRUCTION)
    states,full=[],[]
    for q in public:
        state=n(q["evidence"])+1
        total=state+ins+2+sum(n(c["id"]+": "+c["text"])+2 for c in q["candidates"])
        assert state<=65536 and total<=73728
        states.append(state);full.append(total)
    return {"min_state_tokens":min(states),"max_state_tokens":max(states),"max_full_menu_tokens":max(full),
            "state_limit":65536,"branch_limit":73728,"truncated":0,"tokenizer_sha256":sha(p.read_bytes())}


def main():
    OUT.mkdir(exist_ok=True,parents=True)
    arc,race,keys,info=sources()
    history_info,stems=history(arc,race)
    save("history_audit.json",history_info)
    aq,a=arc_select(arc,stems,set(history_info["historical_arc_test_ids"]))
    am=finish("arc",aq,keys["arc"])
    rq,r=race_select(race,set(history_info["historical_race_article_ids_or_matched_passages"]))
    rm=finish("race",rq,keys["race"])
    info["arc"].update(a,**am,source_questions=len(arc),lengths=lengths(aq))
    info["race"].update(r,**rm,source_questions=len(keys["race"]),source_articles=len(race),lengths=lengths(rq))
    save("data_manifest.json",{"seed":SEED,"sources":info,"historical_scan_sha256":sha((OUT/"history_audit.json").read_bytes()),
          "code_sha256":sha(Path(__file__).read_bytes()),"source_pages":{"arc":"https://allenai.org/data/arc","race":"https://www.cs.cmu.edu/~glai1/data/race/"},
          "selection":"Only public stems, passages and candidates enter eligibility or SHA ordering. ARC takes the first 600 eligible test items, first 300 confirm. RACE visits articles by SHA of source article ID, then questions by SHA within the article; select two to four eligible questions per article and fill two 300-question waves without splitting articles. Each source has its own private key file.",
          "provenance":"ARC numerical source labels 1-4 mapped by position to public A-D and private key matched by original source label. RACE IDs use literal official article ID and one-based within-article ordinal; evidence preserves article and question verbatim with fixed headings.",
          "filters":"Exclude non-four menus, empty/equivalent alternatives, menu-dependent and multiple-answer references, missing figures/formatting, answer markers. Protect old IDs, historical natural question text and entire official ARC validation; block matching/near ARC stems and near RACE passages at 4-word Jaccard >=.85; short edit-neighbor screening applies to ARC stems and within each chosen RACE passage. Generic questions on different passages are distinguished by complete context.",
          "scope":"Unseen in archived project inputs and measured outputs. Foundation-model pretraining exposure is unknown. Author-provided RACE archive is for non-commercial research."})
    print("lengths",info["arc"]["lengths"],info["race"]["lengths"],flush=True)


if __name__=="__main__":
    main()
