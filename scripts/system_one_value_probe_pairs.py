"""Export one human-readable row per held-out calculation, with both stems and their readouts."""
from collections import defaultdict
import json
import numpy as np

from system_one_fact_following_freeze import lines, write, digest
from system_one_fact_following_score import csv_bytes
from system_one_value_probe_strict_input import OUT, STRICT


def main():
    base=OUT/"analysis"
    records=lines(base/"predictions.jsonl")
    meta={r["opaque_id"]:r for r in lines(STRICT/"all_labels.jsonl")}
    stems={r["opaque_id"]:r["evidence"] for r in lines(STRICT/"all_public.jsonl")}
    weights=np.load(OUT/"fit/weights.npz")
    import torch
    feat=torch.load(OUT/"online_strict/features.pt",map_location="cpu",weights_only=True)
    grouped=defaultdict(dict)
    maxerr=0.
    for row in records:
        if row["representation"]!="last24" or row["train_modality"]!=row["modality"]:
            continue
        k=row["opaque_id"]
        x=feat[k]["last24"].float().numpy().astype(np.float64)
        x/=np.sqrt(np.mean(x*x))
        value=x@weights[row["model_id"]+"_weights"]+weights[row["model_id"]+"_intercepts"]
        expected=[row["outputs"][n]["continuous"] for n in ("true","shuffle101","shuffle211","shuffle307")]
        error=float(np.max(np.abs(value-expected)))
        assert error<1.e-7
        maxerr=max(maxerr,error)
        m=meta[k]
        assert all(m[f]==row[f] for f in ("value","quantity","split","template_id","unit","modality"))
        assert row["modality"] not in grouped[row["pair_id"]]
        grouped[row["pair_id"]][row["modality"]]=row
    table=[]
    for pid,arms in sorted(grouped.items()):
        assert arms.keys()=={"direct","derived"}
        left,right=[arms[k] for k in ("direct","derived")]
        assert left["value"]==right["value"]
        item=dict(pair_id=pid,split=left["split"],source_qid=meta[left["opaque_id"]]["source_qid"],
                  quantity=left["quantity"],unit=left["unit"],template=left["template_id"],true_value=left["value"])
        for mode,r in arms.items():
            item[mode+"_stem"]=stems[r["opaque_id"]]
            for method in ("true","shuffle101","shuffle211","shuffle307","constant"):
                values=r["outputs"][method]
                item[f"{mode}_{method}_prediction"]=values["continuous"]
                item[f"{mode}_{method}_nearest_value"]=values["decoded"]
            item[mode+"_abs_error"]=r["outputs"]["true"]["mae"]
        table.append(item)
    assert len(table)==302
    write(base/"paired_value_predictions.csv",csv_bytes(table))
    audit=dict(pairs=len(table),reconstructed_values=8*len(table),max_abs_prediction_difference=maxerr,
               files={"predictions.jsonl":digest(base/"predictions.jsonl"),"paired_value_predictions.csv":digest(base/"paired_value_predictions.csv")})
    write(base/"prediction_replay.json",json.dumps(audit,indent=2).encode())
    print(audit)


if __name__=="__main__":
    main()
