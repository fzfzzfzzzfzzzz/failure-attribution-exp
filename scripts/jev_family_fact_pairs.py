"""Replay the archived single-fact edits as a secondary, paired behavior check."""
import argparse
from collections import defaultdict
import json
import numpy as np

from jev_family_panel import OUT, RESULTS, ROOT, dump_rows, read, sha
from jev_family_score import MODELS, save_csv, vector, verified_run

SOURCE = RESULTS / "system_one_fact_following_20261203"
PUBLIC = OUT / "fact_public.jsonl"


def prepare():
    rows = []
    for q in read(SOURCE / "design/public.jsonl"):
        rows.append(dict(panel="fact_pairs", dataset="AQuA-RAT", qid=q["opaque_id"],
                         evidence=q["evidence"], instruction=q["instruction"], question_id=q["question_id"],
                         candidates=[dict(id=c["id"], description=c["text"]) for c in q["candidates"]]))
    assert len({r["qid"] for r in rows}) == len(rows) == 68
    dump_rows(PUBLIC, rows)
    print(sha(PUBLIC))


def score():
    from system_one_fact_following_score import checked_vector, option_id

    def by_id(rows, field):
        result = {r[field]: r for r in rows}
        if len(result) != len(rows):
            raise ValueError(f"Duplicate {field} in fact panel")
        return result

    config = json.loads((ROOT / "configs/jev_family_20261203.json").read_bytes())
    assert sha(PUBLIC) == config["fact_following"]["public_sha256"]
    items = by_id(read(PUBLIC), "qid")
    native = by_id([r for r in read(SOURCE / "online/predictions.jsonl") if r["method"] == "native"], "opaque_id")
    sources = {m: by_id(verified_run(m, PUBLIC, facts=True), "qid") for m in MODELS if m != "kev4b"}
    assert len(items) == 68 and items.keys() == native.keys() and all(items.keys() == s.keys() for s in sources.values())
    endpoints = {}
    for ident, q in items.items():
        ids = [c["id"] for c in q["candidates"]]
        z = checked_vector(native[ident], ids)
        p = np.exp(z - z.max())
        endpoints[ident] = {"kev4b": (dict(zip(ids, p / p.sum(), strict=True)), native[ident]["prediction"])}
        for name, predictions in sources.items():
            raw = predictions[ident]
            assert raw["dataset"] == q["dataset"] and raw["panel"] == q["panel"]
            probs, top = vector(raw, ids)
            endpoints[ident][name] = (dict(zip(ids, probs, strict=True)), top)
    rows = []
    for edit in read(SOURCE / "design/pairs.jsonl"):
        old, new = option_id(edit["gold_original"]), option_id(edit["gold_edited"])
        for m in MODELS:
            before, pick_before = endpoints[edit["original_id"]][m]
            after, pick_after = endpoints[edit["edited_id"]][m]
            rows.append(dict(family=edit["family"], panel=edit["panel"], qid=edit["qid"], model=m,
                             original_id=edit["original_id"], edited_id=edit["edited_id"],
                             old=old, new=new, pick_before=pick_before, pick_after=pick_after,
                             correct_switch=int(pick_before == old and pick_after == new),
                             direction=int(after[old] < before[old] and after[new] > before[new])))
    groups = defaultdict(list)
    for r in rows:
        groups[(r["family"], r["panel"], r["model"])].append(r)
    summary = [dict(family=f, panel=p, model=m, n=len(values),
                    correct_switch=sum(r["correct_switch"] for r in values), direction=sum(r["direction"] for r in values))
               for (f, p, m), values in groups.items()]
    save_csv(OUT / "fact_pairs.csv", rows)
    save_csv(OUT / "fact_summary.csv", summary)
    print(json.dumps(summary))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("prepare", "score"))
    if parser.parse_args().mode == "prepare":
        prepare()
    else:
        score()
