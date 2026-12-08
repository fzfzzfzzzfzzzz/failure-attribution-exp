"""Describe native KEV's original top-two candidates using logged probes only."""
import argparse
import csv
import json
from collections import Counter, defaultdict
from itertools import product
from pathlib import Path


def rows(path):
    with path.open(encoding="utf-8-sig") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def scores(probe):
    return dict(zip(probe["order"], probe["logits"], strict=True))


def ranking(logits):
    return sorted(logits, key=lambda c: (-logits[c], c))


def measure(r):
    full = r["full"]
    original = scores(full[0])
    a, b = ranking(original)[:2]
    assert full[0]["order"] == r["pool"]
    eligible = crossed = copresent = 0
    parent_a = takes_over = None
    for d in r["deleted"]:
        parent = scores(full[d["parent"]])
        subset = scores(d)
        assert [x for x in parent if x in subset] == list(subset)
        if a in subset and b in subset:
            copresent += 1
            if parent[a] > parent[b]:
                eligible += 1
                crossed += int(subset[b] > subset[a])
        if parent.keys() - subset.keys() == {a}:
            if parent_a is not None:
                raise ValueError("expected at most one singleton deletion of A")
            parent_a = ranking(parent)[0] == a
            takes_over = ranking(subset)[0] == b
    return a,b,copresent,eligible,crossed,parent_a,takes_over,original[a] == original[b]


def main(args):
    gold = {(r["dataset"],r["qid"]): r["gold"] for r in rows(args.labels)}
    counts = defaultdict(Counter)
    seen = set()
    for r in rows(args.responses):
        if (r["model"],r["condition"]) != ("native","full"):
            continue
        key = r["dataset"],r["qid"]
        assert key not in seen
        seen.add(key)
        a,b,copresent,eligible,crossed,parent_a,takes_over,tied = measure(r)
        # These three descriptive bins are exclusive for this single-label cohort.
        if len(gold[key]) != 1:
            raise ValueError("three-bin gold attribution requires a unique gold")
        y, = gold[key]
        outcome = "A_true" if y==a else "B_true" if y==b else "other_true"
        co = "yes" if crossed else "no" if eligible else "unobserved"
        sub = "unobserved" if takes_over is None else "yes" if takes_over else "no"
        for split in (r["split"], "all"):
            c = counts[(r["dataset"],split,co,sub)]
            c.update({"n":1,outcome:1,"n_parent_A":int(parent_a is True),
                      "n_parent_A_" + outcome:int(parent_a is True),
                      "n_original_top2_tie":int(tied), "n_questions_AB_copresent":int(copresent>0),
                      "n_AB_copresent_probes":copresent, "n_parent_A_gt_B_copresent_probes":eligible,
                      "n_D_strict_crossings":crossed})
    for dataset, split in {(d,s) for d,s,_,_ in counts}:
        for co,sub in product(("yes","no"),repeat=2):
            counts[(dataset,split,co,sub)]  # Always include all four observed signal combinations.
    fields = ["n","A_true","B_true","other_true","n_parent_A","n_parent_A_A_true",
              "n_parent_A_B_true","n_parent_A_other_true","n_original_top2_tie","n_questions_AB_copresent",
              "n_AB_copresent_probes","n_parent_A_gt_B_copresent_probes","n_D_strict_crossings"]
    args.output.parent.mkdir(parents=True,exist_ok=True)
    with args.output.open("w",encoding="utf-8-sig",newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["dataset","split","coexist_B_crossed_A","singleton_drop_A_winner_B",*fields])
        for key,c in sorted(counts.items()):
            assert c["n"] == sum(c[k] for k in ("A_true","B_true","other_true"))
            writer.writerow([*key,*[c[k] for k in fields]])


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]/"results"
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--responses",type=Path,default=root/"choice_response_20261201"/"responses.jsonl")
    ap.add_argument("--labels",type=Path,default=root/"choice_response_20261201"/"labels.jsonl")
    ap.add_argument("--output",type=Path,default=root/"choice_pair_features_20261201"/"top2.csv")
    main(ap.parse_args())
