"""Score within-question reassignments of evidence contexts, holding every option's native score fixed."""
import csv
import hashlib
import io
import json
from collections import defaultdict
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1] / "results/system_one_candidate_reader_20261203"
SEEDS = (101,211,307)


def read(path):
    return list(map(json.loads,path.read_bytes().splitlines()))


def fair_hash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def freeze(path,data):
    if path.exists():
        if path.read_bytes() != data:
            raise FileExistsError(path)
    else:
        with path.open("xb") as f:
            f.write(data)


def log_mass(logits,gold):
    all_z=np.asarray(list(logits.values()),dtype=float)
    return float(np.logaddexp.reduce(np.asarray([logits[k] for k in gold]))-np.logaddexp.reduce(all_z))


def interval(numbers,domains):
    draws=np.zeros(10000)
    rng=np.random.default_rng(20261203)
    domains=np.asarray(domains)
    for d in sorted(set(domains)):
        series=np.asarray(numbers)[domains==d]
        draws+=rng.choice(series,(len(draws),len(series))).sum(axis=1)
    return np.quantile(draws/len(numbers),[.025,.975]).tolist()


def collect():
    aff=ROOT/"online/interventions.jsonl"
    predictions=ROOT/"online/predictions.jsonl"
    preds={(r["panel"],r["dataset"],r["qid"],r["branch"],r["seed"]):r for r in read(predictions)}
    gold={}
    for panel in ("primary","archive"):
        for r in read(ROOT/"data/labels"/("dev_"+panel+".jsonl")):
            gold[panel,r["dataset"],r["qid"]]=r["gold"]
    indexed=defaultdict(dict)
    for row in read(aff):
        k=(row["panel"],row["dataset"],row["qid"],row["branch"],row["seed"])
        assert row["allocation"] not in indexed[k] and row["seed"] in SEEDS
        indexed[k][row["allocation"]]=row
    assert len(indexed)==68*2*3 and len(gold)==68
    out=[]
    for (panel,ds,qid,branch,seed),arms in sorted(indexed.items()):
        base=preds[panel,ds,qid,branch,seed]
        y=gold[panel,ds,qid]
        assert set(arms)=={"mean","cycle","identity"} and base["logits"]==arms["identity"]["logits"]
        for mode,r in arms.items():
            assert r["prediction"]==max(r["order"],key=r["logits"].__getitem__)
            assert r["native_logits"]==arms["identity"]["native_logits"] and r["order"]==base["order"]
            if branch=="shared":
                assert r["logits"]==base["logits"]
            before=base["prediction"]; after=r["prediction"]
            out.append(dict(panel=panel,dataset=ds,qid=qid,branch=branch,seed=seed,allocation=mode,gold=y,
                            before=before,after=after,correct_before=before in y,correct_after=after in y,
                            top1_changed=after!=before,repair=before not in y and after in y,
                            harm=before in y and after not in y,
                            delta_gold_logp=log_mass(r["logits"],y)-log_mass(base["logits"],y)))
    return out


def summarize(data):
    grouped=defaultdict(list)
    for row in data:
        grouped[row["dataset"],row["qid"]].append(row)
    metrics=defaultdict(list)
    domains=[]
    for (ds,_),xs in sorted(grouped.items()):
        assert {x["seed"] for x in xs}==set(SEEDS)
        domains.append(ds)
        for k in ("top1_changed","repair","harm","delta_gold_logp","correct_before","correct_after"):
            metrics[k].append(np.mean([r[k] for r in xs]))
    delta=np.asarray(metrics["correct_after"])-metrics["correct_before"]
    lo,hi=interval(delta,domains)
    return dict(n=len(domains),seeds=len(SEEDS),mean_correct_original=sum(metrics["correct_before"]),
                mean_correct_changed=sum(metrics["correct_after"]),mean_top1_flips=sum(metrics["top1_changed"]),
                mean_repairs=sum(metrics["repair"]),mean_harms=sum(metrics["harm"]),
                delta_accuracy=delta.mean(),ci_low=lo,ci_high=hi,delta_gold_logp=np.mean(metrics["delta_gold_logp"]),
                all_seeds_flipped=sum(x==1 for x in metrics["top1_changed"]))


def main():
    rows=collect()
    out=ROOT/"context_audit";out.mkdir(exist_ok=True)
    freeze(out/"scored.jsonl","".join(json.dumps(x,ensure_ascii=False,allow_nan=False)+"\n" for x in rows).encode())
    stats=[]
    for panel in ("primary","archive"):
        for branch in ("shared","candidate"):
            for mode in ("identity","mean","cycle"):
                sub=[r for r in rows if (r["panel"],r["branch"],r["allocation"])==(panel,branch,mode)]
                for task in ["all",*sorted({r["dataset"] for r in sub})]:
                    sample=sub if task=="all" else [r for r in sub if r["dataset"]==task]
                    stats.append(dict(panel=panel,branch=branch,allocation=mode,task=task,**summarize(sample)))
    stream=io.StringIO(newline="")
    writer=csv.DictWriter(stream,fieldnames=stats[0].keys(),lineterminator="\n")
    writer.writeheader();writer.writerows(stats)
    freeze(out/"summary.csv",stream.getvalue().encode())
    audit=dict(readouts=len(rows),original_predictions=fair_hash(ROOT/"online/predictions.jsonl"),
               intervention_input=fair_hash(ROOT/"online/interventions.jsonl"),
               identity_all_logits_exact=True,decision_reassignment_exact=True)
    freeze(out/"verification.json",(json.dumps(audit,indent=2)+"\n").encode())


if __name__=="__main__":
    main()
