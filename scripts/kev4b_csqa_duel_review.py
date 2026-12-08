"""Draw a prediction-blind review packet and join two independent judgments only after both are saved."""
import argparse
import json
from collections import Counter
from pathlib import Path

from kev4b_csqa_duel_score import OUT, PARTS, PRIMARY, STUDY, save
from kev4b_signal_design import dump, frozen, read, signature
from kev4b_three_design import sha


REVIEW = STUDY / "review"
IDS = "ABCDE"
SEED = "csqa-discordance-two-independent-readers-20261202"


def prepare(part):
    blind = OUT / f"{part}_blind.jsonl"
    assert sha(blind) == json.loads((OUT / f"{part}_manifest.json").read_bytes())["predictions"]
    all_rows = read(blind)
    changed = [q for q in all_rows if len({q["choices"][k] for k in ("original","wins","margin")}) > 1]
    public = {q["qid"]:q for q in read(STUDY / f"{part}_inputs.jsonl")}
    subset = sorted(changed, key=lambda q:signature(SEED,part,q["qid"]))[:24]
    data = [{k:public[q["qid"]][k] for k in ("qid","evidence","candidates")} for q in subset]
    frozen(REVIEW / f"{part}_questions.jsonl",dump(data))
    save(REVIEW / f"{part}_selection.json",{"available_changes":len(changed),"drawn":len(data),
         "predictions":sha(blind),"prompts":sha(REVIEW / f"{part}_questions.jsonl")})


def score():
    answer = {}
    for part in PARTS:
        qpath = REVIEW / f"{part}_questions.jsonl"
        public = read(qpath)
        keys = [q["qid"] for q in public]
        sel = json.loads((REVIEW / f"{part}_selection.json").read_bytes())
        assert sel["prompts"]==sha(qpath) and sel["predictions"]==sha(OUT/f"{part}_blind.jsonl")
        judgements = [read(REVIEW / f"{part}_{r}.jsonl") for r in ("one","two")]
        for rows in judgements:
            assert [q["qid"] for q in rows] == keys
            for q in rows:
                assert q["status"] in ("unique","ambiguous","invalid","unresolved") and q["reason"].strip()
                assert q["answer"] in list(IDS) if q["status"]=="unique" else q["answer"] is None
        predicted = {q["qid"]:q["choices"] for q in read(OUT/f"{part}_blind.jsonl")}
        gold = {q["qid"]:q["gold"][0] for q in read(STUDY/f"{part}_labels.jsonl")}
        joined = []
        for q, one,two in zip(public,*judgements,strict=True):
            k=q["qid"]
            agreement = one["answer"] if one["answer"] == two["answer"] and one["status"]==two["status"]=="unique" else None
            joined.append({**q,"reviewer_one":one,"reviewer_two":two,"agreed_best":agreement,
                           "official":gold[k],"choices":{a:predicted[k][a] for a in ("original","wins","margin")}})
        frozen(REVIEW/f"{part}_adjudicated.jsonl",dump(joined))
        certain = [q for q in joined if q["agreed_best"] is not None]
        def counts(qs, label):
            results={}
            for a,b in PRIMARY:
                delta=[int(q["choices"][a]==q[label])-int(q["choices"][b]==q[label]) for q in qs]
                tally=Counter(delta)
                results[f"{a} vs {b}"]={"rescue":tally[1],"harm":tally[-1],"net":sum(delta)}
            return results
        answer[part] = {"n":len(joined),"eligible":sel["available_changes"],"agreed_best_n":len(certain),
            "agreed_official_discrepancies":sum(q["agreed_best"]!=q["official"] for q in certain),
            "paired_under_official_all_sampled":counts(joined,"official"),
            "paired_under_official_agreed_subset":counts(certain,"official"),
            "paired_under_reviewers_agreed_subset":counts(certain,"agreed_best")}
    save(REVIEW/"summary.json",answer)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=("freeze","prepare","score"))
    p.add_argument("--part",choices=PARTS)
    args=p.parse_args()
    REVIEW.mkdir(parents=True,exist_ok=True)
    save(REVIEW/"plan.json",{"implementation":sha(Path(__file__)),"seed":SEED,
         "rule":"At most 24 per source where at least two of the three primary decisions differ. Two readers receive only question and choices. Mark unique if there is one best answer under ordinary commonsense and wording, even if another is remotely possible; mark ambiguous if rival options are comparably plausible. Only identical unique answers count as reviewer consensus. Do not extrapolate from this sample."})
    if args.action=="prepare":
        if not args.part: p.error("prepare requires --part")
        prepare(args.part)
    if args.action=="score":
        score()
