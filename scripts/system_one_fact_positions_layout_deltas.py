"""Package the three alternative layouts side by side at fixed endpoint/anchor, without inference."""
from collections import Counter, defaultdict
import json

from system_one_fact_following_freeze import digest, lines, write
from system_one_fact_following_score import csv_bytes
from system_one_fact_positions_inputs import RUN


def main():
    by_case=defaultdict(dict)
    source=RUN/"scores/scored.jsonl"
    for row in lines(source):
        key=tuple(row[k] for k in ("qid","panel","anchor","method","seed"))
        assert row["strategy"] not in by_case[key]
        by_case[key][row["strategy"]]=row
    records=[]
    flips=defaultdict(Counter)
    for (qid,panel,anchor,method,seed),arms in by_case.items():
        assert set(arms)=={"equal","fact","near"}
        for side in ("original","edited"):
            preds={s:r["prediction_"+side] for s,r in arms.items()}
            gold=arms["fact"]["gold_"+side]
            if anchor=="natural":
                for control in ("equal","near"):
                    baseline=preds[control]
                    aligned=preds["fact"]
                    outcome=flips[panel,method,control]
                    outcome["n_endpoints_times_seeds"]+=1
                    outcome["flips"]+=aligned!=baseline
                    outcome["corrected"]+=aligned==gold and baseline!=gold
                    outcome["regressed"]+=aligned!=gold and baseline==gold
                    outcome["wrong_to_different_wrong"]+=aligned!=baseline and aligned!=gold and baseline!=gold
            for items in zip(*(arms[s]["candidates"] for s in ("equal","fact","near")),strict=True):
                eq,fa,ne=items
                assert eq["id"]==fa["id"]==ne["id"]
                logits=[c[side+"_logit"] for c in items]
                logps=[c[side+"_logp"] for c in items]
                if method=="native":
                    assert logits[0]==logits[1]==logits[2] and len(set(preds.values()))==1
                records.append(dict(panel=panel,qid=qid,method=method,seed=seed,anchor=anchor,
                                    evidence_endpoint=side,gold_at_evidence_endpoint=gold,option=eq["id"],text=eq["text"],
                                    equal_logit=logits[0],fact_logit=logits[1],near_logit=logits[2],
                                    fact_minus_equal_logit=logits[1]-logits[0],fact_minus_near_logit=logits[1]-logits[2],
                                    fact_minus_equal_logp=logps[1]-logps[0],fact_minus_near_logp=logps[1]-logps[2],
                                    equal_prediction=preds["equal"],fact_prediction=preds["fact"],near_prediction=preds["near"]))
    assert len(records)==15*7*3*2*5
    out=RUN/"analysis"
    write(out/"layout_deltas.csv",csv_bytes(records))
    changes=[dict(panel=panel,method=method,comparator=comparator,**count) for (panel,method,comparator),count in flips.items()]
    write(out/"natural_layout_flips.json",json.dumps(dict(
        input_sha256=digest(source),candidates_sha256=digest(out/"layout_deltas.csv"),
        unit="Two observed endpoints for each question. Count each fixed seed independently. Descriptive flips only.",rows=changes),
        indent=2).encode())
    print(len(records), "option-level comparisons")


if __name__=="__main__":
    main()
