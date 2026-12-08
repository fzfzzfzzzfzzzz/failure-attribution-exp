"""Collect a reproducible, score-blind development sample for manual reading."""
import hashlib
import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/system_one_partial_prefix_20261203"


def read(path):
    return [json.loads(s) for s in path.read_bytes().splitlines()]


def rank(row):
    return hashlib.sha256("|".join(["prefix-text-audit-v1",row["panel"],row["dataset"],row["qid"]]).encode()).digest()


def write(path, data):
    if path.exists():
        assert path.read_bytes() == data
        return
    with path.open("xb") as f:
        f.write(data)


def main():
    selected = []
    for panel,count in (("archived",4),("blind",6)):
        questions = {(r["dataset"],r["qid"]):r for r in read(OUT/panel/"strict/panel.jsonl")}
        pool = []
        for r in read(OUT/panel/"strict/interventions.jsonl"):
            if r["budget"]!=96 or r["dataset"]=="RegisterMod10":
                continue
            q=questions[r["dataset"],r["qid"]]
            pool.append(dict(panel=panel,dataset=r["dataset"],qid=r["qid"],
                             source=q["evidence"],text=r["own_text"],n=len(r["own_ids"])))
        for task in sorted({r["dataset"] for r in pool}):
            selected.extend(sorted((r for r in pool if r["dataset"]==task), key=rank)[:count])
    assert len(selected)==24
    dest=OUT/"text_audit"
    dest.mkdir(exist_ok=True)
    write(dest/"sample.jsonl",b"".join((json.dumps(x,ensure_ascii=False)+"\n").encode() for x in selected))
    annotations=dest/"ratings.json"
    if annotations.exists():
        labels=json.loads(annotations.read_bytes())
        assert set(labels)=={r["qid"] for r in selected}
        totals=Counter()
        for r in selected:
            label,answer_like,reason=labels[r["qid"]]
            assert label in ("empty","setup_only","substantive") and (label=="empty")== (not r["text"].strip())
            assert isinstance(answer_like,bool) and reason
            totals[r["panel"],label,answer_like]+=1
        print(sorted(totals.items()))


if __name__=="__main__":
    main()
