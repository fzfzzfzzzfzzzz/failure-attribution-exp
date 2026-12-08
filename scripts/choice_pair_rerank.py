"""Post-hoc group-out study of directional pair features on frozen choice probes."""
from argparse import ArgumentParser
from collections import defaultdict
import hashlib
import json
import os
from pathlib import Path

for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[key] = "1"

import numpy as np
from scipy.special import softmax

import choice_response_analysis as old
from choice_pair_features import pair_features


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "results/choice_response_20261201"
DEST = ROOT / "results/choice_pair_features_20261201"
SEED = "choice-pair-source-fivefold-v1"
L2 = 0.1
MODELS = ("native","tree","ci")
TASKS = ("CommonsenseQA","AQuA-RAT","Who&When")
NEW = {
    "pair_order": ["base","perm","order_pair"],
    "pair_mask": ["base","perm","M","order_pair","mask_pair"],
    "pair_coexist": ["base","perm","D","order_pair","co_real"],
    "pair_real": ["base","perm","D","order_pair","real_pair"],
}
LEARNED = ["B0","B1","B2","B3","B4",*NEW]
FIXED = ["single","full_only"]
CONTRASTS = [
    ("single","pair_real"), ("B0","pair_real"), ("B3","pair_real"),
    ("B4","pair_real"), ("pair_mask","pair_real"), ("full_only","pair_real"),
    ("B1","pair_order"), ("B2","pair_mask"), ("B3","pair_coexist"),
    ("pair_coexist","pair_real")
]


def fold_by_group(records):
    groups = {r["group"] for r in records}
    key = lambda g: hashlib.sha256((SEED+"|"+g).encode()).digest()
    return {group:i%5 for i,group in enumerate(sorted(groups,key=key))}


def rows_for(runs, out):
    with (out/"directed_pairs.jsonl").open("w",encoding="utf8") as ef, (out/"candidate_features.jsonl").open("w",encoding="utf8") as cf:
        for b in runs:
            row = old.features(b, None)
            blocks,edges = pair_features(b["pool"], b["full"], b["deleted"], b["base_full"])
            assert list(blocks["mask_pair"]) == list(blocks["real_pair"])
            co = {name:v for name,v in blocks["real_pair"].items() if name.startswith("co_")}
            assert co and len(co)<len(blocks["real_pair"])
            keys = {k:row[k] for k in ("dataset","model","qid","group","split","pool")}
            old.write_line(ef,dict(**keys,edges=edges))
            old.write_line(cf,dict(**keys,blocks=blocks))
            row["blocks"].update(**blocks, co_real=co)
            yield row


def read_performance(records, method, reference):
    transitions = [(r["qid"],r["group"],r["pred"][reference],r["pred"][method],set(r["gold"])) for r in records]
    results = {**old.transition(transitions),**old.interval(transitions,20261201,2000)}
    for measure in ("nll","brier"):
        results[measure] = np.mean([r[measure][method] for r in records])
        results[measure+"_delta"] = np.mean([r[measure][method]-r[measure][reference] for r in records])
    return results


def evaluate(rows, gold, train_ids, test_ids):
    train = [r for r in rows if r["qid"] in train_ids]
    test = [r for r in rows if r["qid"] in test_ids]
    assert train and test and not ({r["group"] for r in train} & {r["group"] for r in test})
    train_gold = {(r["dataset"],r["qid"]):gold[r["dataset"],r["qid"]] for r in train}
    fits = {method:old.fit(train,method,train_gold,L2) for method in LEARNED}
    records = []
    for row in test:
        ids = row["pool"]
        correct = gold[row["dataset"],row["qid"]]
        assert len(correct)==1 and correct<=set(ids)
        yy = np.array([i in correct for i in ids],dtype=float)
        pred,distributions,nll,brier = {},{},{},{}
        for method in FIXED + LEARNED:
            s=old.score(row,method,fits)
            p=s if method in FIXED else softmax(s)
            assert np.isclose(sum(p),1) and min(p)>=0
            pred[method]=old.winner(s,ids)
            nll[method]=-float(np.log(p[yy.astype(bool)].sum().clip(min=1.e-300)))
            brier[method]=float(np.sum((p-yy)**2))
            distributions[method]=p
        records.append(dict(dataset=row["dataset"],model=row["model"],qid=row["qid"],group=row["group"],pool=ids,
                            gold=sorted(correct),pred=pred,p=distributions,nll=nll,brier=brier,
                            queries=row["costs"]["B3"]["queries"],mask_queries=row["costs"]["B2"]["queries"]))
        assert row["costs"]["full_only"]["queries"]==row["costs"]["B3"]["queries"]
    return fits,records


def main(args):
    out=args.out.resolve()
    out.mkdir(exist_ok=True,parents=True)
    protocol = dict(status="post-hoc exploration on previously studied data", primary="pair_real",
        data="only condition=full; no outer gold-conditioned menus; one question per source group",
        rival="highest original-logit other candidate; deterministic stable ID for exact ties",
        features=NEW, baselines=FIXED+LEARNED[:5], contrasts=CONTRASTS, l2=L2,
        folds=5, fold_seed=SEED, sample_weight="equal weight per question", bootstrap=2000,
        main="same five source-group folds within each dataset for every model and method; no tuning",
        secondary="previous train to previous test, identical fit size to original study; no validation selection",
        metrics="full-pool accuracy, rescue/harm; gold NLL and unscaled multiclass Brier after softmax",
        response_sha256=old.digest(args.source/"responses.jsonl"),label_sha256=old.digest(args.source/"labels.jsonl"))
    old.write_json(out/"protocol.json",protocol)
    # Reuse exactly the previous feature transform and listwise objective.
    # This process-local registry lists extra blocks and does not edit the original experiment.
    old.BLOCKS.update(NEW)
    bundles = [b for b in old.lines(args.source/"responses.jsonl") if b["condition"]=="full"]
    runs = defaultdict(list)
    for r in rows_for(bundles,out):
        runs[r["dataset"],r["model"]].append(r)
    gold={(r["dataset"],r["qid"]):set(r["gold"]) for r in old.lines(args.source/"labels.jsonl")}
    expected={(d,m) for d in TASKS for m in MODELS}
    assert set(runs)==expected
    metrics,comparisons,checkpoints = [],[],[]
    with (out/"predictions.jsonl").open("w",encoding="utf8") as f:
        for ds in TASKS:
            reference=runs[ds,"native"]
            identities={(r["qid"],r["group"],r["split"]) for r in reference}
            folds=fold_by_group(reference)
            for model in MODELS:
                rows=sorted(runs[ds,model],key=lambda r:r["qid"])
                assert len(rows)==len(identities) and identities=={(r["qid"],r["group"],r["split"]) for r in rows}
                for scheme in ("group_oof","original_split"):
                    all_records=[]
                    for fold in (range(5) if scheme=="group_oof" else [-1]):
                        if scheme=="group_oof":
                            train_ids={r["qid"] for r in rows if folds[r["group"]]!=fold}
                            test_ids={r["qid"] for r in rows if folds[r["group"]]==fold}
                        else:
                            train_ids={r["qid"] for r in rows if r["split"]=="train"}
                            test_ids={r["qid"] for r in rows if r["split"]=="test"}
                        fits,records=evaluate(rows,gold,train_ids,test_ids)
                        checkpoints.append(dict(dataset=ds,model=model,scheme=scheme,fold=fold,train=sorted(train_ids),
                                                assessed=sorted(test_ids),models=fits))
                        for rec in records:
                            old.write_line(f,dict(**rec,scheme=scheme,fold=fold))
                        all_records.extend(records)
                    expected_ids={r["qid"] for r in rows if scheme=="group_oof" or r["split"]=="test"}
                    assert len(all_records)==len(expected_ids) and {r["qid"] for r in all_records}==expected_ids
                    meta=dict(dataset=ds,model=model,scheme=scheme)
                    for method in FIXED+LEARNED:
                        metrics.append(dict(**meta,method=method,**read_performance(all_records,method,"single")))
                    for ref,alt in CONTRASTS:
                        comparisons.append(dict(**meta,reference=ref,method=alt,**read_performance(all_records,alt,ref)))
    old.write_json(out/"fits.json",checkpoints)
    old.table(out/"metrics.csv",metrics)
    old.table(out/"contrasts.csv",comparisons)
    # Reproduce the original split and original scoring definitions before interpreting the new blocks.
    import csv
    with (args.source/"analysis/main.csv").open(encoding="utf-8-sig") as f:
        before={(r["dataset"],r["model"],r["method"]):r for r in csv.DictReader(f)}
    for r in metrics:
        if r["scheme"]=="original_split" and r["method"] not in NEW:
            original=before[r["dataset"],r["model"],r["method"]]
            assert all(int(original[k])==r[k] for k in ("correct_after","rescue","harm","changed"))
    print(f"Verified {len(bundles)} full pools and replicated original top-1 baselines in nine settings.")


if __name__=="__main__":
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("--source",type=Path,default=SOURCE)
    parser.add_argument("--out",type=Path,default=DEST)
    main(parser.parse_args())
