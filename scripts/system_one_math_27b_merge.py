"""Merge the 27B compact and native-math extension once both runs are verified."""
import argparse
import hashlib
import json
from pathlib import Path


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return [json.loads(s) for s in path.read_bytes().splitlines() if s]


def atomic(path,content):
    tmp=path.with_suffix(".tmp")
    tmp.write_bytes(content)
    tmp.replace(path)


def merge(out, data):
    compact=data/"compact.jsonl"
    core=data/"core.jsonl"
    compact_rows=read(compact)
    compact_ids={r["item_id"] for r in compact_rows}
    extra_rows=[r for r in read(core) if r["group"]=="native_math" and r["variant"]=="original" and r["item_id"] not in compact_ids]
    expected={"compact":compact_rows,"extension":extra_rows}
    matched=[r for r in compact_rows if r["group"]=="native_math" and r["variant"]=="original"]
    if (out/"batch40"/"complete.json").exists():
        expected["batch40"]=matched
    combined=[]
    sources=[]
    runs=[]
    for name,panel in expected.items():
        folder=out/name
        file=folder/"predictions.jsonl"
        cfg=json.loads((folder/"config.json").read_bytes())
        cfg_id=sha(folder/"config.json")
        complete=json.loads((folder/"complete.json").read_bytes())
        preds=read(file)
        if len(panel)!=len(preds) or complete["rows"]!=len(panel) or sha(file)!=complete["sha256"]:
            raise ValueError(f"Invalid archived predictions for {name}")
        input_path={"compact":compact,"extension":core,"batch40":data/"generation.jsonl"}[name]
        if cfg["input_sha256"]!=sha(input_path):
            raise ValueError("Input hash mismatch")
        if name=="extension" and cfg["exclude_panel_sha256"]!=sha(compact):
            raise ValueError("Incorrect compact exclusion")
        for question,pred in zip(panel,preds,strict=True):
            if any(pred.get(key)!=value for key,value in question.items()):
                raise ValueError(f"Scoring record differs from frozen question {question['item_id']}")
            if pred["model"]!=cfg["model"] or pred["revision"]!=cfg["revision"] or pred["protocol"]!=cfg["protocol"]:
                raise ValueError("Prediction/config mismatch")
        if name=="batch40":
            singleton={r["item_id"]:r for r in combined if r["item_id"] in compact_ids and r["group"]=="native_math"}
            batched={r["item_id"]:r for r in preds}
            comparisons=[]
            for q,record in batched.items():
                orig=singleton[q]
                comparisons.append(dict(item_id=q, gold=orig["gold"], singleton=orig["pred"], batch=record["pred"],
                    singleton_correct=orig["pred"]==orig["gold"], batch_correct=record["pred"]==record["gold"],
                    max_probability_difference=max(abs(x-y) for x,y in zip(orig["probs"],record["probs"],strict=True))))
            combined=[batched.get(r["item_id"],r) for r in combined]
            drift=dict(n=len(preds),changes=sum(r["singleton"]!=r["batch"] for r in comparisons),
                       singleton_correct=sum(r["singleton_correct"] for r in comparisons),
                       batch_correct=sum(r["batch_correct"] for r in comparisons), comparisons=comparisons)
            atomic(out/"batch_parity.json",json.dumps(drift,ensure_ascii=False,indent=2).encode())
        else:
            combined.extend(preds)
        runs.append(cfg)
        used=len(panel)-len(matched) if name=="compact" and "batch40" in expected else len(panel)
        sources.append(dict(source=f"{name}/predictions.jsonl",sha256=sha(file),rows=len(panel),rows_used=used,config_sha256=cfg_id,
                            smoke_sha256=sha(folder/"smoke.json"),protocol=cfg["protocol"]))
    if len({r["item_id"] for r in combined})!=len(combined) or len({(c["model"],c["revision"]) for c in runs})!=1:
        raise ValueError("Different checkpoints or overlapping questions")
    atomic(out/"predictions.jsonl",b"".join(json.dumps(r,ensure_ascii=False,sort_keys=True,allow_nan=False).encode()+b"\n" for r in combined))
    config=dict(model=runs[0]["model"],mode="decision",revision=runs[0]["revision"],runs=sources,
                coverage="compact plus all remaining original native-math rows of core")
    atomic(out/"config.json",json.dumps(config,ensure_ascii=False,indent=2).encode())
    smoke={stage:json.loads((out/stage/"smoke.json").read_bytes()) for stage in expected}
    atomic(out/"smoke.json",json.dumps(dict(runs=smoke),ensure_ascii=False,indent=2).encode())
    atomic(out/"complete.json",json.dumps(dict(rows=len(combined),sha256=sha(out/"predictions.jsonl"))).encode())
    n=sum(r["group"]=="native_math" for r in combined)
    hits=sum(r["pred"]==r["gold"] for r in combined if r["group"]=="native_math")
    print(f"{config['model']}: {len(combined)} rows, native {hits}/{n}")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--data",type=Path,default=Path(__file__).resolve().parents[1]/"data/processed/system_one_math_20261203")
    args=p.parse_args()
    merge(args.out,args.data)
