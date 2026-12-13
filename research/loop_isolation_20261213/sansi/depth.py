"""Retrospective study of SanSi's eight native readouts. No model or network access."""
import csv
import json
import math
from pathlib import Path
import sys

import numpy as np

OUT = Path(__file__).resolve().parent
SCRIPTS = OUT.parents[2] / "scripts"
sys.path.insert(0, str(SCRIPTS))
import abcd_c_score as c

MODEL = "sansi-2.6b"
DEPTHS = range(1, 9)
ARMS = ("original", "reverse", "single")
C = c.ROOT
D = C.parent / "D"


def load():
    inputs, labels, protocol = c.data()
    raw, meta = c.external(C / MODEL, MODEL, inputs, protocol)
    check = json.loads((C / "analysis/audit.json").read_bytes())
    for name in ("paired", "summary"):
        assert c.sha(C / f"analysis/{name}.csv") == check[name + "_sha256"]
    assert c.sha(SCRIPTS / "abcd_c_score.py") == check["scoring_sha256"]
    assert meta == check["runs"][MODEL]
    assert len(raw) == 134 * 3
    for (q, a), row in raw.items():
        assert a in ARMS and len(row["loop_probabilities"]) == 8
        for p in row["loop_probabilities"]:
            assert len(p) == len(inputs[q]["views"][a])
            assert all(math.isfinite(v) and 0 <= v <= 1 for v in p)
            assert abs(sum(p) - 1) < 2e-5
    # Compare the original menu only against D. SanSi's rendered option embeds
    # the step name; KEV gets that name as a key via its own request interface.
    lock = json.loads((D / "freeze.json").read_bytes())
    for name in ("inputs", "labels"):
        assert c.sha(D / f"{name}.jsonl") == lock[name + "_sha256"]
    for x, y in zip(c.rows(D / "inputs.jsonl"), c.rows(D / "labels.jsonl"), strict=True):
        q = y["qid"]
        assert x["qid"] == q and [y["gold"]] == labels[q]
        assert inputs[q]["group"] == y["group"]
        assert all(inputs[q][k] == x[k] for k in ("state", "instruction"))
        assert list(x["menu"]) == inputs[q]["views"]["original"]
        assert inputs[q]["options"] == {k: k+" | "+v for k,v in x["menu"].items()}
    tree = {}
    d_seals = {}
    for file in sorted((D / "gpu").glob("shard??.jsonl")):
        hdr = json.loads(file.with_suffix(".json").read_bytes())
        assert hdr["identity"]["inputs"] == lock["inputs_sha256"]
        assert c.sha(file) == hdr["sha256"]
        d_seals[file.name] = hdr["sha256"]
        for item in c.rows(file):
            q = item["qid"]
            assert q not in tree
            v = item["views"]["full"]
            assert v["order"] == inputs[q]["views"]["original"]
            z = v["tree"]["logits"]
            tree[q] = v["order"][z.index(max(z))]
            assert tree[q] == v["tree"]["choice"]
    assert tree.keys() == inputs.keys()
    return inputs, labels, raw, tree, dict(
        c_inputs=protocol["inputs_sha256"], c_labels=protocol["labels_sha256"],
        c_predictions=meta[0]["seal"]["predictions_sha256"], c_paired=check["paired_sha256"],
        d_inputs=lock["inputs_sha256"], d_labels=lock["labels_sha256"], d_shards=d_seals,
        model=MODEL, revision=meta[0]["settings"]["revision"], raw_rows=len(raw),
        readouts=len(raw)*8, groups=len({r["group"] for r in inputs.values()}))


def depth_rows(inputs, labels, raw, depth):
    choices = {}
    for key,r in raw.items():
        p = r["loop_probabilities"][depth-1]
        choices[key] = dict(r, probabilities=p, choice=r["order"][p.index(max(p))],
                            choice_index=p.index(max(p)))
    return c.paired(inputs, labels, {MODEL: choices})


def check_last(last):
    with (C / "analysis/paired.csv").open(encoding="utf-8-sig",newline="") as f:
        old = {(r["qid"],r["arm"]):r for r in csv.DictReader(f) if r["model"] == MODEL}
    assert len(last) == len(old) == 268
    for r in last:
        assert {k:str(v) for k,v in r.items()} == old[r["qid"],r["arm"]]


def contrast(depth, metric, ref, rows, left, right):
    assert len(rows) == len(left) == len(right)
    vals = [int(a)-int(b) for a,b in zip(left,right,strict=True)]
    vals_pct, lo, hi = c.interval(rows,vals)
    return dict(depth=depth, metric=metric, reference=ref, n=len(rows),
                groups=len({v["group"] for v in rows}), this_count=sum(left),
                reference_count=sum(right), zero_to_one=vals.count(1),one_to_zero=vals.count(-1),
                delta_pp=vals_pct,low_pp=lo,high_pp=hi)


def main():
    inputs, labels, raw, tree, audit = load()
    detail = {d:depth_rows(inputs,labels,raw,d) for d in DEPTHS}
    check_last(detail[8])
    dct = {(d,r["arm"],r["qid"]):r for d in DEPTHS for r in detail[d]}
    common = {q for q in inputs if all(dct[d,"single",q]["original_kept"] for d in DEPTHS)}
    counts, pairs, overview = [], [], []
    for d, rs in detail.items():
        rev = [r for r in rs if r["arm"]=="reverse"]
        single = [r for r in rs if r["arm"]=="single"]
        kept = [r for r in single if r["original_kept"]]
        fixed = [r for r in single if r["qid"] in common]
        for subset, group in (("all",rev),("all",single),("own_choice_kept",kept),
                              ("eight_depths_choice_kept",fixed)):
            counts.append(dict(depth=d,**c.summarize(group,subset)))
        assert len(rev)==len(single)==134
        origs = [r["a_correct"] for r in rev]
        refs = [int(tree[r["qid"]]==r["gold"]) for r in rev]
        pairs.append(contrast(d,"original_correct","tree_D_full",rev,origs,refs))
        for name, group, metric in (("original_correct",rev,"a_correct"),
                                   ("reverse_correct",rev,"c_correct"),
                                   ("single_correct",single,"c_correct"),
                                   ("reverse_switch",rev,"switch"),
                                   ("single_common_switch",fixed,"switch")):
            for ref in range(1,d):
                pairs.append(contrast(d,name,f"loop_{ref}",group,[r[metric] for r in group],
                                      [dct[ref,r["arm"],r["qid"]][metric] for r in group]))
        overview.append(dict(depth=d,original=sum(origs),
             original_correct_at_first=sum(dct[1,"single",r["qid"]]["a_correct"] for r in rev if r["a_correct"]),
             original_switched_since_first=sum(r["a"]!=dct[1,"single",r["qid"]]["a"] for r in rev),
             reverse=sum(r["c_correct"] for r in rev),reverse_switch=sum(r["switch"] for r in rev),
             single=sum(r["c_correct"] for r in single),
             single_kept_switch=sum(r["switch"] for r in kept),single_kept_n=len(kept),
             single_common_switch=sum(r["switch"] for r in fixed),single_common_n=len(fixed)))
    c.table(OUT/"summary.csv",overview)
    c.table(OUT/"strata.csv",counts)
    c.table(OUT/"paired.csv",pairs)
    c.table(OUT/"traces.csv",[dict(depth=d,**r) for d in detail for r in detail[d]])
    audit.update(round_8_verified_against_c_paired=268,common_survivors=len(common),
                 tree_correct=sum([tree[q]]==labels[q] for q in tree),
                 seed=20261213,replicates=10000,unit="original query group",
                 formula="This readout minus reference, percentile intervals in percentage points. Exploratory.",
                 score_sha256=c.sha(Path(__file__)),numpy=np.__version__)
    audit["files"] = {f.name:c.sha(f) for f in OUT.glob("*.csv")}
    c.write(OUT/"audit.json",audit)
    print((OUT/"summary.csv").read_text(encoding="utf-8-sig"))


if __name__=="__main__":
    main()
