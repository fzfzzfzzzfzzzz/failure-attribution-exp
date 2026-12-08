"""Sensitivity audit for questions that reuse a historical or fresh numeric-wording template."""
from collections import Counter
import json
from pathlib import Path
import re

from choice_response_data import ROOT, as_jsonl, frozen_write, norm, rows, sha
from kev4b_invariance_data import prior_items
from kev4b_signal_newdata import candidates, shingles, similar, words


STUDY = ROOT / "results/kev4b_invariance_20261202"
ANALYSIS = STUDY / "template_audit"


def normalized(text):
    return words(re.sub(r"\d+(?:[.,]\d+)*", " zznumberzz ", norm(text)))


def main():
    ANALYSIS.mkdir(exist_ok=True)
    _, historical, _ = prior_items()
    test, _ = candidates("AQuA-RAT")
    historical["AQuA-RAT"].update(norm(q["question"]) for q in test)
    natural = rows(STUDY / "natural_inputs.jsonl")
    records, stats = [], {}
    for ds in ("AQuA-RAT", "CommonsenseQA"):
        past_tokens = {normalized(q) for q in historical[ds]}
        past_sh = [shingles(t) for t in past_tokens]
        previous, prev_sh = set(), []
        for r in (q for q in natural if q["dataset"] == ds):
            tok = normalized(r["evidence"])
            sig = shingles(tok)
            past = tok in past_tokens or similar(sig,past_sh)
            within = tok in previous or similar(sig,prev_sh)
            records.append(dict(dataset=ds,qid=r["qid"],split=r["split"],matches_historical=bool(past),
                                matches_earlier_fresh=bool(within),keep_numeric_template_sensitivity=not (past or within)))
            if tok not in previous:
                previous.add(tok)
                prev_sh.append(sig)
        part = [r for r in records if r["dataset"] == ds]
        stats[ds] = {k:sum(r[k] for r in part) for k in ("matches_historical","matches_earlier_fresh","keep_numeric_template_sensitivity")}
    frozen_write(ANALYSIS / "blind_mask.jsonl", as_jsonl(records))
    result = dict(n=640, rule="Without gold or predictions, replace numeric substrings by zznumberzz, then test exact tokens or four-word Jaccard >= .85 against historical stems and official AQuA dev/test. Also test against earlier selected items of the same fresh dataset; at most one from exact fresh duplicate templates remains. This does not identify all shared reasoning forms.",
                  stats=stats, code=sha(Path(__file__).read_bytes()), features=sha((ANALYSIS/"blind_mask.jsonl").read_bytes()))
    frozen_write(ANALYSIS/"summary.json", (json.dumps(result,indent=2) + "\n").encode())
    print(stats)


if __name__ == "__main__":
    main()
