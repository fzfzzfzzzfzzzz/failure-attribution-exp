"""Post-score check isolating the arithmetic contribution of the observed opponent-win term."""
import json
from pathlib import Path

import numpy as np
from scipy.special import softmax

from kev4b_duel_replication_score import OLD, OUT, SOURCE, PARTS, IDS
from kev4b_invariance_replication_score import clustered_indices, estimate, sha, save
from kev4b_signal_design import read, rowkey


if __name__ == "__main__":
    params = json.loads(OLD.read_bytes())["params"]["AQuA-RAT"]["wins_A"]
    weight = params["w"][-1] / params["scale"][-1]
    answer = {"weight_on_win_fraction": weight, "model": sha(OLD), "timing": "post-score sensitivity",
              "method": "Remove only the win coefficient from the already frozen transported win-model log probabilities before softmax. Other coefficients, scaling and scores held fixed."}
    for part in PARTS:
        rs = read(OUT / f"scoring/{part}_blind.jsonl")
        wins = np.array([q["wins"]["B"] for q in rs], dtype=float)/2
        active = np.array([q["probs"]["transfer_wins_B"] for q in rs])
        masked = softmax(np.log(active) - weight*wins, axis=1)
        key = {rowkey(q): IDS.index(q["gold"][0]) for q in read(SOURCE / f"{part}_labels.jsonl")}
        y = np.array([key[rowkey(q)] for q in rs])
        a, m = active.argmax(axis=1), masked.argmax(axis=1)
        same_wins = np.ptp(wins, axis=1)==0
        assert np.array_equal(a[same_wins], m[same_wins])
        delta = (a==y).astype(int) - (m==y).astype(int)
        ix = clustered_indices(rs, part == "matched")
        n = np.arange(len(y))
        answer[part] = {"masked_correct": int(sum(m==y)), "active_correct": int(sum(a==y)),
                        "equal_counts_on_all_five": int(sum(same_wins)), "changed": int(sum(a!=m)),
                        "rescued": int(sum(delta==1)), "harmed": int(sum(delta==-1)),
                        "accuracy": estimate(delta, ix),
                        "nll": estimate(np.log(masked[n,y])-np.log(active[n,y]), ix)}
    save(OUT / "scoring/fixed_coefficient_ablation.json", answer)
