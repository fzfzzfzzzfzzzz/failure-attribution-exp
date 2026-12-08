"""Replay selected native source records without using the sampler or any model outputs."""
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import re
import tarfile
import unicodedata

import pyarrow.parquet as pq


ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/"results/kev4b_cross_benchmark_20261202"
FIELDS={"dataset","qid","group","split","source_split","evidence","instruction","question_id","candidates"}
ALPHABET="ABCD"


def sha(file):
    return hashlib.sha256(file.read_bytes()).hexdigest()


def rows(file):
    return [json.loads(l) for l in file.read_bytes().splitlines()]


def sentence(text):
    return re.findall(r"\w+",unicodedata.normalize("NFKC",text).casefold())


def no_repeats(bank,others=None):
    own = others is None
    ref = bank if own else others
    exact=defaultdict(set)
    postings=defaultdict(set)
    grams={}
    for i,text in enumerate(ref):
        tok=tuple(sentence(text))
        g=set(zip(tok,tok[1:],tok[2:],tok[3:])) or {tok}
        exact[tok].add(i)
        for f in g:
            postings[f].add(i)
        grams[i]=g
    for i,text in enumerate(bank):
        tok=tuple(sentence(text))
        g=set(zip(tok,tok[1:],tok[2:],tok[3:])) or {tok}
        ignore={i} if own else set()
        assert not exact[tok]-ignore
        for j in set().union(*(postings[t] for t in g))-ignore:
            assert len(g & grams[j])*20 < 17*len(g | grams[j])
    return {"pairs":len(bank)*(len(bank)-1)//2 if own else len(bank)*len(ref),"exact_or_near":0}


def main():
    m=json.loads((OUT/"data_manifest.json").read_bytes())
    h=json.loads((OUT/"history_audit.json").read_bytes())
    assert sha(OUT/"history_audit.json")==m["historical_scan_sha256"]
    cached=ROOT/".cache/kev_mcq_sources"
    paths={"arc":cached/"arc_challenge_test_210d026.parquet","race":cached/"race_cmu_official.tar.gz"}
    assert all(sha(p)==m["sources"][s]["source_sha256"] for s,p in paths.items())
    original={q["id"]:q for q in pq.read_table(paths["arc"]).to_pylist()}
    articles={}
    with tarfile.open(paths["race"],"r:gz") as f:
        for obj in f.getmembers():
            if obj.isfile() and obj.name.startswith("RACE/test/high/"):
                q=json.loads(f.extractfile(obj).read())
                assert q["id"] not in articles and "high"+Path(obj.name).name==q["id"]
                articles[q["id"]]=q
    assert len(original)==1172 and len(articles)==1045
    off_val={r["id"]:r["question"] for r in pq.read_table(cached/"arc_validation.parquet").to_pylist()}
    historic={r["id"] for r in rows(ROOT/"data/processed/kev_mcq_deletion/validation_sample.jsonl") if r["dataset"]=="ARC-Challenge"}
    assert historic==set(h["historical_arc_validation_ids"]) and not h["historical_arc_test_ids"] and not h["historical_race_article_ids_or_matched_passages"]
    cells={}
    public={}
    passages={}
    numeric=0
    lookup={q["qid"]:q for q in rows(OUT/"race_question_map.jsonl")}
    for s in ("arc","race"):
        records=rows(OUT/f"{s}_inputs.jsonl")
        y=rows(OUT/f"{s}_labels.jsonl")
        for name in ("inputs","labels"):
            assert sha(OUT/f"{s}_{name}.jsonl")==m["sources"][s]["files_sha256"][name]
        assert len(records)==len({q["qid"] for q in records})==len(y)==600
        assert set(r["qid"] for r in records).isdisjoint(historic)
        groups=defaultdict(set)
        for q,lab in zip(records,y,strict=True):
            assert set(q)==FIELDS and [v["id"] for v in q["candidates"]]==list(ALPHABET)
            assert all(set(v)=={"id","text"} for v in q["candidates"])
            assert set(lab)=={"qid","dataset","gold"} and lab["qid"]==q["qid"] and lab["dataset"]==q["dataset"]
            assert q["source_split"]=="test" and q["question_id"]=="answer"
            groups[q["group"]].add(q["split"])
            if s=="arc":
                native=original[q["qid"]]
                keys=native["choices"]["label"]
                assert keys in (list(ALPHABET),list("1234"))
                assert q["evidence"]==native["question"] and q["group"]=="ARC:"+q["qid"]
                texts=native["choices"]["text"]
                canonical=ALPHABET[keys.index(native["answerKey"])]
                numeric+=int(keys[0]=="1")
            else:
                aid,ordinal=q["qid"].rsplit("#q",1)
                i=int(ordinal)-1
                src=articles[aid]
                passage=src["article"]
                assert 0<=i<len(src["questions"]) and q["group"]=="RACE:test:"+aid
                stem=src["questions"][i]
                assert q["evidence"]=="Passage:\n"+passage+"\n\nQuestion:\n"+stem
                assert lookup[q["qid"]]=={"qid":q["qid"],"article_id":aid,"question":stem,"passage_sha256":hashlib.sha256(passage.encode()).hexdigest()}
                passages[aid]=passage
                texts=src["options"][i]
                canonical=src["answers"][i]
            assert len(texts)==4 and [v["text"] for v in q["candidates"]]==texts
            assert lab["gold"]==[canonical]
        assert all(len(w)==1 for w in groups.values())
        cells[s]={"verified_verbatim_stem_and_choices_and_source_key":len(records),"groups":len(groups),
                  "waves":dict(Counter(r["split"] for r in records)),"cross_wave_groups":0,
                  "explicit_key_fields_in_public_rows":0,"input_sha256":sha(OUT/f"{s}_inputs.jsonl")}
        public[s]=records
    assert numeric==10 and len(passages)==185
    assert set(x["qid"] for x in public["arc"]).isdisjoint(x["qid"] for x in public["race"])
    assert set(x["group"] for x in public["arc"]).isdisjoint(x["group"] for x in public["race"])
    ac=[x["evidence"] for x in public["arc"]]
    rc=[x["evidence"] for x in public["race"]]
    stats={"sources":cells,"arc_numeric_source_label_maps_verified":numeric,
           "race_articles_with_exact_original_text":len(passages),"historical_confirmed_arc_validation_ids":len(historic),
           "cross_benchmark_id_or_group_collisions":0,
           "arc_within":no_repeats(ac),"arc_vs_entire_299_validation_stems":no_repeats(ac,list(off_val.values())),
           "race_within_articles_compared_once":no_repeats(list(passages.values())),
           "arc_vs_race_full_context":no_repeats(ac,rc),
           "selection_implementation_sha256":m["code_sha256"],"independent_audit_sha256":sha(Path(__file__))}
    dest=OUT/"independent_data_audit.json"
    raw=(json.dumps(stats,indent=2)+"\n").encode()
    if dest.exists():
        assert dest.read_bytes()==raw
    else:
        dest.write_bytes(raw)
    print(json.dumps(stats),flush=True)


if __name__=="__main__":
    main()
