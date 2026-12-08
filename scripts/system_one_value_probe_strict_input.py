"""Seal the pre-fit training-only overlap repair and minimize any repeated KEV extraction."""
from collections import Counter, defaultdict
import json
from pathlib import Path
import random

from system_one_fact_following_freeze import ROOT, digest, lines, serialize, write
from system_one_value_probe_freeze import DATA, OUT


STRICT=DATA/"strict"


def main():
    oldpub=lines(DATA/"all_public.jsonl")
    oldlab=lines(DATA/"all_labels.jsonl")
    oldtexts={r["evidence"]:r["opaque_id"] for r in oldpub}
    old_by_id={r["opaque_id"]:r for r in oldlab}
    public=lines(STRICT/"public.jsonl")+lines(DATA/"transfer_public.jsonl")
    labels=lines(STRICT/"labels.jsonl")+lines(DATA/"transfer_labels.jsonl")
    assert {r["opaque_id"] for r in labels}=={r["opaque_id"] for r in public}
    assert len({r["evidence"] for r in public})==len({r["opaque_id"] for r in labels})==len(labels)==1564
    rosters=[{r["opaque_id"] for r in ls if r["split"]!="train"} for ls in (oldlab,labels)]
    assert rosters[0]==rosters[1] and len(rosters[0])==604
    new_by_id={r["opaque_id"]:r for r in labels}
    assert all(old_by_id[k]==new_by_id[k] for k in rosters[0])
    assert Counter((r["split"],r["quantity"],r["modality"],r["template_id"],r["value"]) for r in labels)==Counter((r["split"],r["quantity"],r["modality"],r["template_id"],r["value"]) for r in oldlab)
    mapping=[]
    delta=[]
    for row in public:
        assert set(row)=={"opaque_id","evidence"}
        oid=row["opaque_id"]; stem=row["evidence"]
        if oid in rosters[0]:
            assert oldtexts.get(stem)==oid
        if stem in oldtexts:
            source="online"
            fid=oldtexts[stem]
        else:
            source="online_strict_delta"
            assert new_by_id[oid]["split"]=="train"
            delta.append(row)
            fid=oid
        mapping.append(dict(opaque_id=oid,feature_source=source,physical_id=fid))
    random.Random(20261203).shuffle(public)
    random.Random(20261204).shuffle(delta)
    write(STRICT/"all_public.jsonl",serialize(public))
    write(STRICT/"all_labels.jsonl",serialize(labels))
    write(STRICT/"delta_public.jsonl",serialize(delta))
    write(STRICT/"feature_map.jsonl",serialize(mapping))
    paths=[STRICT/f for f in ("all_labels.jsonl","all_public.jsonl","delta_public.jsonl","feature_map.jsonl","manifest.json")]
    paths.extend([DATA/"all_freeze.json",ROOT/"configs/system_one_value_probe_20261203.json",Path(__file__).resolve()])
    receipt=dict(reason="Blind training-only replacement of commutatively equivalent math instances before any probe fit. Original public embeddings reused only for byte-identical stems.",
                 split_counts=dict(Counter(r["split"] for r in labels)),unchanged_heldout=len(rosters[0]),new_forward_count=len(delta),
                 sha256={p.relative_to(ROOT).as_posix():digest(p) for p in paths})
    write(STRICT/"all_freeze.json",json.dumps(receipt,indent=2).encode())
    print(json.dumps(receipt))


if __name__=="__main__":
    main()
