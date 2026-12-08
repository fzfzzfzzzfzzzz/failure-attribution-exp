"""Decompose the held-out log-score gain into original-answer and alternative-answer bits."""
import json
from pathlib import Path

import numpy as np
from scipy.special import logsumexp

from kev4b_cross_benchmark_paired import ARMS, OUT, PARTS, SEED, STUDY, WAVES, lock, resample, stage
from kev4b_signal_design import read, rowkey
from kev4b_three_design import sha


TERMS = ("original_correctness", "alternative_weighted_over_all_questions", "total")
LN2 = np.log(2)


def decompose(row, gold):
    logp = np.array([row["log_prob"][arm] for arm in ARMS])
    top = logp[0].argmax()
    original_wrong = top != gold
    observed_event = logsumexp(np.delete(logp, top, axis=1), axis=1) if original_wrong else logp[:, top]
    risk = observed_event[1] - observed_event[0]
    total = logp[1,gold] - logp[0,gold]
    conditional = logp[:,gold] - observed_event
    other = conditional[1] - conditional[0] if original_wrong else 0.
    assert np.isclose(total, risk + other, atol=1e-12, rtol=0)
    return np.array([risk, other, total])/LN2, original_wrong


def main():
    rows_by_part = stage()
    earlier = json.loads((OUT/"paired.json").read_bytes())
    result = {"unit":"bits per test question", "design":"Exploratory chain-rule decomposition of previously frozen out-of-sample predictions",
              "interval":"Paired 95% percentile, per wave. ARC by question and RACE by passage. Same draws as paired.json.",
              "source_sha256":sha(OUT/"paired.json"), "script_sha256":sha(Path(__file__)), "panels":{}}
    for idx, part in enumerate(PARTS):
        rows = rows_by_part[part]
        labels = {rowkey(q):"ABCD".index(q["gold"][0]) for q in read(STUDY/f"{part}_labels.jsonl")}
        terms, wrong = zip(*(decompose(q, labels[rowkey(q)]) for q in rows))
        terms = np.stack(terms)
        rng = np.random.default_rng(SEED+idx)
        waves = np.array([q["split"] for q in rows])
        reps = []
        for wave in WAVES:
            mask = waves == wave
            draws, _ = resample([r for r in rows if r["split"] == wave], terms[mask], rng, part)
            reps.append(draws)
        ci = np.quantile(np.mean(reps,axis=0), [.025,.975], axis=0).T
        means = terms.mean(axis=0)
        original_delta = earlier["by_dataset"][part]["all"]["paired_delta"]["log_loss"]
        assert np.allclose(means[-1], -original_delta["estimate"]/LN2)
        assert np.allclose(ci[-1], -np.array(original_delta["ci95"][::-1])/LN2)
        result["panels"][part] = {"questions":len(rows),"original_wrong":int(sum(wrong)),
            "alternative_bits_per_originally_wrong_question":float(terms[np.array(wrong),1].mean()),
            "terms":{k:{"mean":float(m),"ci95":interval.tolist()}
                     for k,m,interval in zip(TERMS,means,ci,strict=True)}}
    lock("bits_decomposition.json",result)
    print(json.dumps(result["panels"],indent=2))


if __name__ == "__main__":
    main()
