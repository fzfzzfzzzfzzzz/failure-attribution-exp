"""Offline paired candidate-order diagnostics; primary result is never replaced."""
from pathlib import Path
import random
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"src"))
from fa_exp.io import read_json,read_jsonl,write_json


def analyze(actor_ids=False):
    status=read_json(ROOT/"results/p1_pipeline_status.json")
    if status.get("status")!="completed":raise RuntimeError("P1 not completed")
    version=status["primary_version"]
    filename='scored_predictions_actor_ids.jsonl' if actor_ids else 'scored_predictions.jsonl'
    primary={r["trace_id"]:r for r in read_jsonl(ROOT/f"results/p1_ww_locked_{version}"/filename)}
    result=[]
    for seed in [42,43]:
        other={r["trace_id"]:r for r in read_jsonl(ROOT/f"results/p1_ww_locked_{version}_order{seed}"/filename)}
        assert set(primary)==set(other) and len(primary)==184
        ids=sorted(primary)
        record=dict(order_seed=seed,n=184,step_prediction_flip_rate=sum(primary[i].get("pred_step_id")!=other[i].get("pred_step_id") for i in ids)/184,
                    agent_prediction_flip_rate=sum(primary[i].get("pred_agent_id")!=other[i].get("pred_agent_id") for i in ids)/184)
        for axis in ["agent","step","joint"]:
            deltas=[int(other[i][axis+"_correct"])-int(primary[i][axis+"_correct"]) for i in ids]
            rng=random.Random(42)
            samples=sorted(sum(rng.choices(deltas,k=184))/184 for _ in range(2000))
            record[axis+"_accuracy_delta"]=dict(point=sum(deltas)/184,ci95=[samples[50],samples[1950]],resamples=2000,seed=42)
        result.append(record)
    target='p1_candidate_order_robustness_actor_ids.json' if actor_ids else 'p1_candidate_order_robustness.json'
    write_json(ROOT/'results'/target,dict(primary="original order; never replaced",actor_ids=actor_ids,paired_diagnostics=result))
    print(result)


if __name__=="__main__":
    analyze(False)
    analyze(True)
