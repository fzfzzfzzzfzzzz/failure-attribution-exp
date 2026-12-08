"""Post-hoc check of two signed changes against the archived native KEV five-fold study."""
import argparse
import json
from pathlib import Path

from choice_pair_rerank import DEST, SOURCE, L2, NEW, SEED, TASKS, fold_by_group, old, read_performance

import numpy as np
from scipy.special import softmax


NET = "pair_real_plus_flip"
EXTRA = ("net_pair_flip_rate", "mean_log_odds_change")
REFERENCES = ("pair_real", "B3", "single")


def collect_features(source, pair_dir):
    # The archived edge records and full-menu logs come from the same baseline study.
    protocol = json.loads((pair_dir/"protocol.json").read_text(encoding="utf8"))
    if (protocol["l2"], protocol["fold_seed"], protocol["folds"]) != (L2, SEED, 5):
        raise ValueError("Unexpected baseline fit or fold definition")
    for name, digest_key in (("responses", "response_sha256"), ("labels", "label_sha256")):
        if old.digest(source/(name+".jsonl")) != protocol[digest_key]:
            raise ValueError(f"Baseline {name} digest changed")

    rows = {(b["dataset"], b["qid"]): old.features(b, None) for b in old.lines(source/"responses.jsonl")
            if b["model"] == "native" and b["condition"] == "full"}
    seen = set()
    for archive in old.lines(pair_dir/"directed_pairs.jsonl"):
        if archive["model"] != "native":
            continue
        key = archive["dataset"], archive["qid"]
        row = rows[key]
        if key in seen or any(row[k] != archive[k] for k in ("group", "pool", "split")):
            raise ValueError(f"Archived edges differ from question {key}")
        seen.add(key)
        anchored = [e for e in archive["edges"] if e["primary_opponent"]]
        index = {e["i"]:e for e in anchored}
        if len(index) != len(anchored) or set(index) != set(row["pool"]):
            raise ValueError(f"Missing or duplicated rival for {key}")
        anchored = [index[c] for c in row["pool"]]
        for name in ("order_pair", "real_pair"):
            row["blocks"][name] = {
                k:np.array([e[name][k] for e in anchored], dtype=float) for k in anchored[0][name]
            }
        row["blocks"]["matched_flip"] = {
            k:np.array([e[k] for e in anchored], dtype=float) for k in EXTRA
        }
    if seen != rows.keys():
        raise ValueError("Missing archived pair features")
    return rows


def run(source, pair_dir, output):
    rows = collect_features(source, pair_dir)
    old.BLOCKS["pair_real"] = NEW["pair_real"]
    old.BLOCKS[NET] = [*NEW["pair_real"], "matched_flip"]
    reference = {(r["dataset"],r["qid"]):r for r in old.lines(pair_dir/"predictions.jsonl")
                 if r["model"]=="native" and r["scheme"]=="group_oof"}
    if reference.keys() != rows.keys():
        raise ValueError("Frozen native group-out predictions do not match features")
    gold = {(r["dataset"], r["qid"]):set(r["gold"]) for r in old.lines(source/"labels.jsonl")}
    tables = []
    for ds in TASKS:
        task = sorted((r for k,r in rows.items() if k[0]==ds), key=lambda r:r["qid"])
        folds = fold_by_group(task)
        assess = []
        for fold in range(5):
            train = [r for r in task if folds[r["group"]] != fold]
            test = [r for r in task if folds[r["group"]] == fold]
            labels = {(ds,r["qid"]):gold[ds,r["qid"]] for r in train}
            # Refit the archived baseline to verify that loading features from edges
            # reproduces its candidate probabilities before evaluating the extension.
            fits = {m:old.fit(train, m, labels, L2) for m in ("pair_real", NET)}
            for row in test:
                rec = reference[ds,row["qid"]]
                if rec["fold"] != fold or rec["group"] != row["group"] or rec["pool"] != row["pool"]:
                    raise ValueError("Inconsistent archived fold or order")
                baseline = old.score(row, "pair_real", fits)
                if (old.winner(baseline,row["pool"]) != rec["pred"]["pair_real"] or
                        not np.allclose(softmax(baseline), rec["p"]["pair_real"], rtol=1.e-9, atol=1.e-12)):
                    raise ValueError("Edge-derived baseline did not reproduce the previous OOF scoring")
                score = old.score(row, NET, fits)
                prob = softmax(score)
                yy = np.array([c in gold[ds,row["qid"]] for c in row["pool"]],dtype=float)
                if yy.sum() != 1 or set(rec["gold"]) != gold[ds,row["qid"]]:
                    raise ValueError("The native comparison requires unique, matching gold")
                rec["pred"][NET] = old.winner(score, row["pool"])
                rec["nll"][NET] = -float(np.log(prob[yy.astype(bool)].sum().clip(min=1.e-300)))
                rec["brier"][NET] = float(np.sum((prob-yy)**2))
                assess.append(rec)
        if len(assess) != len(task) or len({r["qid"] for r in assess}) != len(task):
            raise ValueError("Held-out coverage mismatch")
        for ref in REFERENCES:
            tables.append(dict(dataset=ds, model="native", scheme="group_oof_post_hoc", reference=ref, method=NET,
                               fold_seed=SEED, l2=L2, added_features=" + ".join(EXTRA),
                               **read_performance(assess,NET,ref)))
    old.table(output, tables)
    print(f"Verified the archived pair_real probabilities and wrote {len(tables)} paired contrasts to {output}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", type=Path, default=SOURCE)
    p.add_argument("--pair-dir", type=Path, default=DEST)
    p.add_argument("--out", type=Path, default=DEST/"flip_check.csv")
    a = p.parse_args()
    run(a.source, a.pair_dir, a.out)
