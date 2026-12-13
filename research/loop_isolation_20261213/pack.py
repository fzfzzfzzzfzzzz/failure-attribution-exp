"""Prepare public-only inputs and weights for reproducible multi-split inference."""
import json
from pathlib import Path
from hashlib import sha256
from collections import Counter
import gzip

HERE=Path(__file__).resolve().parent
D=HERE.parents[1]/"results/pruning_abcd_20261213/D"
OUT=HERE/"frozen"
def sha(f):
    return sha256(f.read_bytes()).hexdigest()

def main():
    OUT.mkdir(exist_ok=True)
    assert not list(OUT.glob("part*.json*"))
    ident=json.loads((D/"gpu/shard00.json").read_bytes())["identity"]
    assert sha(D/"inputs.jsonl")==ident["inputs"]
    rows=[]
    for split in ("ww","dev","test","framework_holdout","train"):
        file=(D if split=="ww" else HERE/"pro"/split)/"inputs.jsonl"
        data=[json.loads(l) for l in file.read_bytes().splitlines()]
        if split=="ww":
            for x in data:
                x.pop("short")
        for r in data:
            assert list(r["menu"])==sorted(r["menu"]) and len(r["menu"])>=3
            assert set(r)=={"qid","state","question_id","instruction","menu"}
            r["split"]=split
        rows.extend(sorted(data,key=lambda r:(-len(r["state"]),r["qid"])))
    assert len(rows)==len({r["qid"] for r in rows})==1747
    raw=b"".join((json.dumps(r,ensure_ascii=False)+"\n").encode() for r in rows)
    inp=OUT/"inputs.jsonl"
    inp.write_bytes(raw)
    (OUT/"inputs.jsonl.gz").write_bytes(gzip.compress(raw,mtime=0))
    keys=["precision","head","revision","base_revision","weights","packages","scripts","vendor","attention","merge","fused"]
    manifest=dict(inputs=sha(inp),extract=sha(HERE/"extract.py"),checkpoint={k:ident[k] for k in keys},
        counts=Counter(r["split"] for r in rows),n=len(rows),
        pro_manifest=sha(HERE/"pro/manifest.json"),D=ident["inputs"],
        loop={"location":"decision token", "zero_indexed_layers":[12,19],"passes":[1,2,4],"step_size":"1/K, plus undamped 2",
              "prefix_and_branch_state":"unchanged at each layer and pass"},
        independent="exclude all peer options from readout: context only / singleton / margin to fixed other",
        control="same prefix cache tree at 1 pass, and archived full D logits with input hash parity")
    (OUT/"protocol.json").write_bytes((json.dumps(manifest,indent=2)+"\n").encode())
    print(manifest["counts"],len(raw),sha(inp))
if __name__=="__main__":
    main()
