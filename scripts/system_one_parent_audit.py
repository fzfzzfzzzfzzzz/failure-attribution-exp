"""Independently check frozen public pairs and their causal token coordinates in the prior real feature cache."""
import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path


ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/"results/system_one_parent_20261203/metadata"
OLD=ROOT/"results/system_one_d123_20261202"
KEYS={"dataset","split","qid","base_id","depth","parent_index","fixed_indices","donor_qid"}


def read(path):
    return [json.loads(line) for line in path.read_text(encoding="utf8").splitlines()]


def digest(path):
    h=sha256()
    with path.open("rb") as f:
        while b:=f.read(1<<20): h.update(b)
    return h.hexdigest()


def main(cache):
    import torch
    manifest=json.loads((OUT/"manifest.json").read_text())
    for name,h in manifest["outputs"].items(): assert digest(OUT/name)==h
    checks={}
    for split in ("train","dev"):
        public={r["qid"]:r for r in read(OUT/f"{split}.jsonl")}
        labels={r["qid"]:r for r in read(OUT/f"labels/{split}.jsonl")}
        source={r["qid"]:r for r in read(OLD/f"{split}.jsonl")}
        assert public.keys()==labels.keys()==source.keys()
        located=set()
        ordering=defaultdict(list)
        equality=Counter()
        cases=Counter()
        cached=cache/split
        chunks=json.loads((cached/"complete.json").read_text())
        assert chunks["inputs_sha256"]==digest(OLD/f"{split}.jsonl")
        for chunk in chunks["chunks"]:
            p=cached/chunk["name"]
            assert digest(p)==chunk["sha256"]
            for f in torch.load(p,map_location="cpu",weights_only=True):
                uid=f["qid"]
                assert uid not in located and f["split"]==split
                located.add(uid)
                m,l,q=public[uid],labels[uid],source[uid]
                assert set(m)==KEYS and not ({"gold","state_values","parent_value","final_digit"}&f.keys())
                # Parse the register symbol immediately after '(' using the persisted public text.
                root_symbol=q["operation_lines"][-1].split("(",1)[1][0]
                defining=[i for i,s in enumerate(q["operation_lines"][:-1]) if s.split(" = ")[0]==root_symbol]
                assert defining==[m["parent_index"]] and f["memory_lines"]==q["operation_lines"]
                assert f["order"]==[c["id"] for c in q["candidates"]]
                j=m["parent_index"]
                pos=f["memory_positions"]
                assert len(pos)==9 and all(x<y for x,y in zip(pos,pos[1:]))
                assert pos[j]<f["memory_spans"][8][0]<=pos[8]<min(f["candidate_positions"])
                assert max(f["candidate_positions"])<f["decision_position"]==f["tokens"]-1
                assert f["memory"].shape==(5,9,2560) and f["layers"]==[0,8,16,24,32]
                assert [q["candidates"][i]["id"] for i in range(len(q["candidates"]))
                        if int(q["candidates"][i]["text"])==l["final_digit"]]==l["gold"]
                donor=public[m["donor_qid"]]
                assert donor["dataset"]==m["dataset"] and donor["split"]==split and donor["depth"]==m["depth"]
                assert donor["qid"]!=uid
                equality[m["depth"]]+=labels[donor["qid"]]["parent_value"]==l["parent_value"]
                cases[m["depth"]]+=1
                ordering[m["depth"]].append(uid)
        assert public.keys()==located
        for d,ids in ordering.items():
            ordered=sorted(ids,key=lambda key:(sha256(f"{manifest['seed']}|{split}|{d}|{key}".encode()).hexdigest(),key))
            assert [public[v]["donor_qid"] for v in ordered]==ordered[1:]+ordered[:1]
        checks[split]=dict(verified_real_feature_rows=len(located),prior_cache_manifest_sha256=digest(cached/"complete.json"),
                           checksummed_chunks=len(chunks["chunks"]),donor_true_value_equal=sum(equality.values()),
                           donor_true_value_equal_by_depth={str(d):[equality[d],cases[d]] for d in sorted(cases)})
    report=dict(splits=checks,scope=["train","dev"],code_sha256=digest(Path(__file__)),
         metadata_manifest_sha256=digest(OUT/"manifest.json"),actual_cache=str(cache),
         causal_order="Across all rows parent endpoint strictly precedes start of final operation; last "
                      "operation endpoint precedes every candidate endpoint, and the decision is last.",
         donor_collision="Equality here is between the two underlying parent labels. The public donor permutation "
                         "was frozen before this diagnostic; equal-valued donors are retained.")
    out=OUT/"cache_coordinate_audit.json"
    s=json.dumps(report,ensure_ascii=False,indent=2)+"\n"
    if out.exists():
        assert out.read_text()==s
    else:
        with out.open("x",encoding="utf8") as f:f.write(s)
    print(json.dumps(checks))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache",type=Path,default=Path("/data/fangc/outputs/system_one_d123_20261202/cache"))
    main(p.parse_args().cache)
