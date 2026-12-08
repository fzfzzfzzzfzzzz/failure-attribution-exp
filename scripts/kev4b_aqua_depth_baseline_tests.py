"""Post hoc baseline tests for four equal-budget methods on locked AQuA predictions."""
import json

import numpy as np

from kev4b_aqua_depth_stats import (
    IDS, SCORING, STUDY, observations, paired_accuracy_p, paired_bits_p,
)
from kev4b_signal_design import frozen, read, rowkey
from kev4b_three_design import sha


def main():
    out = STUDY / "stability"
    out.mkdir(exist_ok=True)
    blind = SCORING / "test_blind.jsonl"
    assert sha(blind) == json.loads((SCORING / "test_manifest.json").read_bytes())["predictions"]
    rows = read(blind)
    gold = {rowkey(q):IDS.index(q["gold"][0]) for q in read(STUDY/"test_labels.jsonl")}
    values, _ = observations(rows,np.array([gold[rowkey(q)] for q in rows]))
    groups = np.asarray([q["group"] for q in rows])
    rng = np.random.default_rng(198224)
    results = {}
    for outcome, reference in (("hit","raw"), ("alternative","P")):
        family = {}
        for arm in ("R","D1","D2","D3"):
            diff = values[f"{arm}/{outcome}"] - values[f"{reference}/{outcome}"]
            p, method = paired_accuracy_p(diff,groups) if outcome=="hit" else paired_bits_p(diff,groups,rng)
            family[arm] = {"mean_delta_per_test_question":float(diff.mean()), "method":method, "p_raw":p}
        bound = 0.
        for i,record in enumerate(sorted(family.values(),key=lambda r:r["p_raw"])):
            bound = max(bound,min(1.,(len(family)-i)*record["p_raw"]))
            record["p_holm"] = bound
        results[outcome] = family
    data = {"design":"Post hoc. Two outcomes, each adjusted across its four baseline contrasts by Holm. Frozen readouts.",
            "n":len(rows), "predictions_sha256":sha(blind), "seed":198224, "families":results}
    frozen(out/"baseline.json",(json.dumps(data,indent=2,allow_nan=False)+"\n").encode())
    print(json.dumps(results))


if __name__=="__main__":
    main()
