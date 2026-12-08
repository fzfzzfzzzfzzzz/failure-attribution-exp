"""Freeze train, development, source anchors and an alternative-computation panel together."""
from collections import Counter, defaultdict
from fractions import Fraction
import json
import random
from pathlib import Path

from system_one_fact_following_freeze import ROOT, digest, lines, serialize, write

OUT = ROOT / "results/system_one_value_probe_20261203"
DATA = OUT / "data"


def main():
    labels=lines(DATA/"labels.jsonl")+lines(DATA/"transfer_labels.jsonl")
    public=lines(DATA/"public.jsonl")+lines(DATA/"transfer_public.jsonl")
    ids={r["opaque_id"] for r in public}
    assert all(set(r)=={"opaque_id","evidence"} and r["evidence"].strip() for r in public)
    assert ids=={r["opaque_id"] for r in labels} and len(ids)==len(labels)==len(public)
    assert len({r["evidence"] for r in public})==len(public)
    sets=defaultdict(set)
    instances=defaultdict(list)
    for row in labels:
        sets[row["split"]].add(row["template_id"])
        instances[row["pair_id"]].append(row)
        assert float(Fraction(row["value_num"],row["value_den"]))==row["value"]
    assert all(not sets["train"].intersection(v) for k,v in sets.items() if k!="train")
    for group in instances.values():
        assert len(group)==2 and {x["modality"] for x in group}=={"direct","derived"}
        assert all(len({x[k] for x in group})==1 for k in ("quantity","split","value","unit","template_id"))
    random.Random(20261203).shuffle(public)
    write(DATA/"all_public.jsonl",serialize(public))
    write(DATA/"all_labels.jsonl",serialize(labels))
    protocol=ROOT/"configs/system_one_value_probe_20261203.json"
    files=[DATA/f for f in ("public.jsonl","labels.jsonl","transfer_public.jsonl","transfer_labels.jsonl","all_public.jsonl","all_labels.jsonl")]
    files += [protocol, Path(__file__).resolve(), ROOT/"scripts/system_one_value_probe_transfer.py", ROOT/"scripts/system_one_value_probe_data.py"]
    receipt=dict(endpoints=len(public),pairs=len(instances),by_split=dict(Counter(k["split"] for k in labels)),
                 sha256={p.relative_to(ROOT).as_posix():digest(p) for p in files})
    write(DATA/"all_freeze.json",json.dumps(receipt,indent=2).encode())
    print(json.dumps(receipt))


if __name__=="__main__":
    main()
