"""Assemble only the final sealed roster, reusing embeddings by identical visible stem."""
import json
import tempfile
from pathlib import Path

from system_one_fact_following_freeze import ROOT, digest, lines, serialize, write
from system_one_value_probe_strict_input import STRICT, OUT


def main():
    import torch
    dest=OUT/"online_strict"
    dest.mkdir(parents=True,exist_ok=True)
    for rel,h in json.loads((STRICT/"all_freeze.json").read_bytes())["sha256"].items():
        assert digest(ROOT/rel)==h
    final={r["opaque_id"]:r["evidence"] for r in lines(STRICT/"all_public.jsonl")}
    stores={}
    receipts={}
    for stage,public in (("online",OUT/"data/all_public.jsonl"),("online_strict_delta",STRICT/"delta_public.jsonl")):
        path=OUT/stage
        receipt=json.loads((path/"complete.json").read_bytes())
        source={r["opaque_id"]:r["evidence"] for r in lines(public)}
        feat=torch.load(path/"features.pt",map_location="cpu",weights_only=True)
        tokens={r["opaque_id"]:r for r in lines(path/"tokens.jsonl")}
        assert source.keys()==feat.keys()==tokens.keys()
        assert all(set(v)=={"last16","last24","mean16","mean24","mean0"} for v in feat.values())
        assert receipt.get("public_sha256",receipt.get("inputs_sha256"))==digest(public)
        assert receipt["files"]["features.pt"]==digest(path/"features.pt")
        assert receipt["files"]["tokens.jsonl"]==digest(path/"tokens.jsonl")
        assert all(r["backbone_calls"]==1 and r["pointer_calls"]==0 for r in tokens.values())
        stores[stage]=(source,feat,tokens)
        receipts[stage]=digest(path/"complete.json")
    vectors={}
    meta=[]
    for r in lines(STRICT/"feature_map.jsonl"):
        k,j=r["opaque_id"],r["physical_id"]
        source,feat,tokens=stores[r["feature_source"]]
        assert source[j]==final[k] and k not in vectors
        vectors[k]=feat[j]
        meta.append(dict(tokens[j],opaque_id=k))
    assert vectors.keys()==final.keys()
    path=dest/"features.pt"
    if not path.exists():
        with tempfile.NamedTemporaryFile(dir=dest,delete=False) as file:
            tmp=Path(file.name)
            torch.save(vectors,file)
        tmp.rename(path)
    else:
        saved=torch.load(path,map_location="cpu",weights_only=True)
        assert saved.keys()==vectors.keys() and all(torch.equal(saved[k][v],t) for k,ff in vectors.items() for v,t in ff.items())
    write(dest/"tokens.jsonl",serialize(meta))
    result=dict(endpoints=len(final),pointer_calls=0,unique_physical_rows=len(meta),
                inputs_sha256=digest(STRICT/"all_public.jsonl"),labels_sha256=digest(STRICT/"all_labels.jsonl"),
                features_sha256=digest(path),tokens_sha256=digest(dest/"tokens.jsonl"),receipts=receipts)
    write(dest/"complete.json",json.dumps(result,indent=2).encode())
    print(json.dumps(result))


if __name__=="__main__":
    main()
