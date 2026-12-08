"""Independent reproducible verification of the public CSQA cohorts against upstream rows and history."""
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import re
import unicodedata

from kev4b_invariance_data import prior_items


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/kev4b_csqa_duels_20261202"
DS = "CommonsenseQA"
FIELDS = {"dataset", "qid", "group", "split", "source_split", "evidence", "instruction", "question_id", "candidates"}


def rows(path):
    return [json.loads(l) for l in path.read_bytes().splitlines()]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def normalize(s):
    return tuple(re.findall(r"\w+", unicodedata.normalize("NFKC", s).casefold()))


def fingerprints(w):
    seqs = {w} if len(w) >= 5 else set()
    if len(w) >= 6:
        seqs.update(w[:i]+w[i+1:] for i in range(len(w)))
    gram = {tuple(x) for x in zip(w, w[1:], w[2:], w[3:])} if len(w) >= 4 else {w}
    return seqs, gram


def check_collisions(selected, reference, same=False):
    exact = defaultdict(set)
    edits = defaultdict(set)
    grams = defaultdict(set)
    by_key = {}
    for i,(k,stem) in enumerate(reference):
        w = normalize(stem)
        exact[w].add(i)
        shared, g = fingerprints(w)
        for sig in shared:
            edits[sig].add(i)
        for e in g:
            grams[e].add(i)
        by_key[i] = g
    for j,(k,stem) in enumerate(selected):
        w = normalize(stem)
        shared, g = fingerprints(w)
        overlap = set().union(*(edits[sig] for sig in shared)) | exact[w]
        if same:
            overlap.discard(j)
        assert not overlap, "historical or bank collision by normalization or token-edit neighborhood"
        possible = set().union(*(grams[e] for e in g))
        if same:
            possible.discard(j)
        assert all(20*len(g & by_key[i]) < 17*len(g | by_key[i]) for i in possible)
    return {"pairs":len(selected)*(len(selected)-1)//2 if same else len(selected)*len(reference),
            "normalized_stem":0,"token_edit":0,"fourgram_jaccard_ge_0_85":0}


def main():
    meta = json.loads((OUT/"data_manifest.json").read_bytes())
    discovered = json.loads((OUT/"history_audit.json").read_bytes())
    assert sha(OUT/"history_audit.json") == meta["history_sha256"]
    assert sha(ROOT/"scripts/kev4b_csqa_duels_data.py") == meta["script_sha256"]
    previous_ids,_,_ = prior_items()
    history = set(previous_ids[DS])
    previous = ROOT / "results/kev4b_invariance_20261202/new_inputs.jsonl"
    history.update(q["qid"] for q in rows(previous) if q["dataset"] == DS)
    assert history == set(discovered["dev_ids"]) and not discovered["train_ids"]
    banks, official, answer = {}, {}, {}
    for s,summary in meta["sources"].items():
        file = ROOT/summary["path"]
        assert sha(file) == summary["source_sha256"]
        upstream = {q["id"]:q for q in rows(file)}
        assert len(upstream) == summary["rows"]
        official[s] = [(i,q["question"]["stem"]) for i,q in upstream.items()]
        files = {f:OUT/f"{s}_{f}.jsonl" for f in ("inputs","concepts","labels")}
        assert all(sha(f) == summary["sha256"][k] for k,f in files.items())
        pub, concepts, keys = (rows(files[k]) for k in ("inputs","concepts","labels"))
        assert len(pub) == len(keys) == len(concepts) == summary["selected"]
        assert list(q["qid"] for q in pub) == list(q["qid"] for q in concepts) == list(q["qid"] for q in keys)
        for q, c, y in zip(pub,concepts,keys,strict=True):
            native = upstream[q["qid"]]
            assert set(q) == FIELDS and q["source_split"] == s and q["dataset"] == DS
            assert q["evidence"] == native["question"]["stem"] and all(set(v)=={"id","text"} for v in q["candidates"])
            assert list(zip("ABCDE",[r["text"] for r in q["candidates"]])) == [(v["label"],v["text"]) for v in native["question"]["choices"]]
            assert [v["id"] for v in q["candidates"]] == list("ABCDE")
            assert c["question_concept"] == native["question"]["question_concept"] and set(c)=={"qid","question_concept"}
            assert set(y)=={"dataset","qid","gold"} and y["gold"]==[native["answerKey"]]
        banks[s] = [(q["qid"],q["evidence"]) for q in pub]
        answer[s] = {"upstream_public_rows_and_private_keys_verified":len(pub),
                     "public_inputs_sha256":sha(files["inputs"]), "concepts_sha256":sha(files["concepts"])}
    dev = dict(official["dev"])
    old = [(k,dev[k]) for k in sorted(history)]
    groups = {"dev_vs_history":(banks["dev"],old), "train_vs_history":(banks["train"],old),
              "train_vs_dev":(banks["train"],banks["dev"]), "train_vs_complete_official_dev":(banks["train"],official["dev"])}
    for s,x in banks.items():
        assert len({q[0].split("_")[0] for q in x})==len(x)
        answer[s+"_within"] = check_collisions(x,x,True)
    for k,(x,y) in groups.items():
        assert {i.split("_")[0] for i,_ in x}.isdisjoint({i.split("_")[0] for i,_ in y})
        answer[k] = check_collisions(x,y)
    answer.update(independent_historical_dev_ids=len(history), independent_historical_train_ids=0, script_sha256=sha(Path(__file__)))
    dest = OUT/"independent_data_audit.json"
    raw = (json.dumps(answer, indent=2)+"\n").encode()
    if dest.exists():
        assert raw==dest.read_bytes()
    else:
        dest.write_bytes(raw)
    print("verified",len(banks["dev"]),len(banks["train"]),len(history),"historical IDs; digest",sha(dest))


if __name__=="__main__":
    main()
