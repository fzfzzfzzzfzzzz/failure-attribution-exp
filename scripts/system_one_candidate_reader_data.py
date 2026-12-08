"""Freeze the two historical development panels and their disjoint training complement."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import unicodedata

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
D123 = RESULTS / "system_one_d123_20261202"
HIST = RESULTS / "system_one_recovery_20261202"
PREFIX = RESULTS / "system_one_partial_prefix_20261203"
OUT = RESULTS / "system_one_candidate_reader_20261203/data"


def read(path):
    return [json.loads(s) for s in path.read_bytes().splitlines()]


def key(q):
    return q["dataset"],q["qid"]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def freeze(path,blob):
    path.parent.mkdir(exist_ok=True,parents=True)
    if path.exists():
        assert path.read_bytes()==blob
    else:
        with path.open("xb") as f:
            f.write(blob)


def jsonl(path, records):
    freeze(path,b"".join((json.dumps(r,ensure_ascii=False,allow_nan=False)+"\n").encode() for r in records))


def normalized(s):
    return " ".join(unicodedata.normalize("NFKC",s).casefold().split())


def main():
    source = [D123/"real_train.jsonl",PREFIX/"blind/panel.jsonl",PREFIX/"archived/panel.jsonl",
              D123/"labels/real_train.jsonl",HIST/"panel_labels.jsonl"]
    pool,primary,archive,yreal,yold=map(read,source)
    holdout={key(q) for q in primary}
    original={key(q):q for q in pool}
    assert len(original)==192 and len(holdout)==48 and holdout<=original.keys()
    for q in primary:
        assert all(q[f]==original[key(q)][f] for f in ("evidence","instruction","candidates","group"))
    grouped={"train":[q for q in pool if key(q) not in holdout],
             "dev_primary":primary, "dev_archive":[q for q in archive if q["dataset"]!="RegisterMod10"]}
    assert [len(v) for v in grouped.values()]==[144,48,20]
    assert Counter(q["dataset"] for q in grouped["train"])=={"AQuA-RAT":72,"CommonsenseQA":72}
    assert Counter(q["dataset"] for q in primary)=={"AQuA-RAT":24,"CommonsenseQA":24}
    allq=[q for g in grouped.values() for q in g]
    assert all(len({f(q) for q in allq})==len(allq) for f in
               (key,lambda q:(q["dataset"],q["group"]),lambda q:normalized(q["evidence"])))
    result={}
    for name,group in grouped.items():
        original_labels=yold if name=="dev_archive" else yreal
        lookup={key(r):r["gold"] for r in original_labels}
        pub=[]; keys=[]
        for q in group:
            fields=("dataset","qid","group","source_split","evidence","instruction","question_id","candidates")
            row={f:q[f] for f in fields}
            row.update(base_id=q.get("base_id",q["qid"]),variant="original",split=name)
            pub.append(row)
            gold=lookup[key(q)]
            assert set(gold) and set(gold)<={c["id"] for c in row["candidates"]}
            keys.append(dict(dataset=q["dataset"],qid=q["qid"],gold=gold))
        path=OUT/(name+".jsonl"); labelpath=OUT/"labels"/(name+".jsonl")
        jsonl(path,pub); jsonl(labelpath,keys)
        result[name]=dict(n=len(pub),counts=dict(Counter(q["dataset"] for q in pub)),
                          public_sha=digest(path),labels_sha=digest(labelpath))
    manifest=dict(source={str(p.relative_to(ROOT)):digest(p) for p in source},parts=result,
                  overlap={"dataset_qid":0,"dataset_group":0,"normalized_stem":0},
                  scope="Both dev panels are historically exposed. The current heads only see the 144 training labels.")
    freeze(OUT/"manifest.json",(json.dumps(manifest,indent=2)+"\n").encode())


if __name__=="__main__":
    main()
