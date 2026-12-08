"""Keep literal opponent pairs identical across five different questions with the same answer bank."""
import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np

from kev4b_complement_cycles import TEMPLATES, cycle_edges
from kev4b_duel_replication_score import OUT, SOURCE, IDS
from kev4b_invariance_replication_score import clustered_indices, estimate, sha, save
from kev4b_probability_design import SEED
from kev4b_signal_design import dump, frozen, read, rowkey, signature


DEST = OUT / "bank_control"


def edges(order):
    return frozenset(tuple(sorted(pair)) for pair in cycle_edges(tuple(order)))


def predict():
    moments = OUT / "all_cycles/matched_blind.jsonl"
    assert sha(moments) == json.loads((OUT / "all_cycles/matched_blind_manifest.json").read_bytes())["predictions"]
    questions = {rowkey(q): q for q in read(SOURCE / "matched_inputs.jsonl")}
    result = []
    check = defaultdict(list)
    for r in read(moments):
        q = questions[rowkey(r)]
        bank = q["group"]
        per_question = sorted(IDS, key=lambda c: signature(SEED, *rowkey(q), c))
        by_group = sorted(IDS, key=lambda c: signature("fixed-bank-hard-opponents-v1", bank, c))
        represented = [edges([per_question[i] for i in template]) for template in TEMPLATES]
        assert len(set(represented)) == 12
        new = {k: q[k] for k in ("group", "qid", "dataset", "split", "source_split")}
        observations = []
        for arm, step in (("A", 1), ("B", 2)):
            opponent_edges = edges([by_group[(i*step)%5] for i in range(5)])
            t = represented.index(opponent_edges)
            observations.append(opponent_edges)
            new[arm] = {"edges": sorted(opponent_edges), **{key: r[key][t] for key in ("wins", "expected")}}
        assert observations[0].isdisjoint(observations[1])
        check[bank].append((tuple(c["text"] for c in q["candidates"]), *observations))
        result.append(new)
    assert len(check) == 96 and all(len(rows) == 5 and len(set(rows)) == 1 for rows in check.values())
    path = DEST / "blind.jsonl"
    frozen(path, dump(result))
    save(DEST / "manifest.json", {"source": sha(moments), "predictions": sha(path), "groups": len(check),
                                  "questions": len(result), "identical_ordered_choice_banks_and_opponents": True})


def score():
    for part in ("natural", "matched"):
        current = OUT / f"scoring/{part}_blind_manifest.json"
        assert json.loads(current.read_bytes())["predictions"] == sha(OUT / f"scoring/{part}_blind.jsonl")
    blind = DEST / "blind.jsonl"
    assert sha(blind) == json.loads((DEST / "manifest.json").read_bytes())["predictions"]
    qs = read(blind)
    key = {rowkey(r): IDS.index(r["gold"][0]) for r in read(SOURCE / "matched_labels.jsonl")}
    y = np.array([key[rowkey(q)] for q in qs])
    ix = clustered_indices(qs, True)
    result = {}
    for arm in ("A", "B"):
        wa, co = (np.array([q[arm][k] for q in qs]) for k in ("wins", "expected"))
        w, c = wa.argmax(axis=1), co.argmax(axis=1)
        d = (w==y).astype(int) - (c==y).astype(int)
        i = np.arange(len(y))
        result[arm] = {"baseline_correct": int(sum(c==y)), "win_model_correct": int(sum(w==y)),
                       "changed": int(sum(w!=c)), "rescued": int(sum(d==1)), "harmed": int(sum(d==-1)),
                       "accuracy": estimate(d, ix), "nll": estimate(np.log(co[i,y])-np.log(wa[i,y]), ix)}
    save(DEST / "summary.json", result)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("stage", choices=("predict", "score"))
    args = ap.parse_args()
    DEST.mkdir(exist_ok=True, parents=True)
    save(DEST / "plan.json", {"script": sha(Path(__file__)), "type": "Secondary pre-score design control. The historical partner hash uses qid, which varies inside each matched option bank. For each bank choose one shared content-order cycle and its complement from the bank name only. Reuse frozen 12-cycle scores. With identical literal opponents under each rule, a deterministic model which ignores the stem and sees only identical option texts cannot exceed one hit per bank."})
    {"predict": predict, "score": score}[args.stage]()
