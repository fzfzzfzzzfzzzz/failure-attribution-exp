"""Score the immutable native KEV export locally against the paired six-choice development key."""
from collections import Counter, defaultdict
import csv
import hashlib
import io
import json
import math
from pathlib import Path
import statistics

import numpy as np


BASE = Path(__file__).resolve().parents[1] / "results/system_one_native_value_choice_20261203"


def read(path):
    return [json.loads(line) for line in path.read_bytes().splitlines()]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def publish(path, data):
    if path.exists():
        assert path.read_bytes() == data
        return
    with path.open("xb") as f:
        f.write(data)


def write_rows(path, rows):
    content = "".join(json.dumps(r,ensure_ascii=False,allow_nan=False)+"\n" for r in rows)
    publish(path,content.encode())


def csv_file(path, rows):
    text = io.StringIO(newline="")
    w = csv.DictWriter(text,fieldnames=rows[0],lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
    publish(path,text.getvalue().encode())


def paired_summary(records):
    ordered = sorted(records, key=lambda r:r["pair_id"])
    flags = np.array([[p[m]["correct"] for m in ("direct","derived")] for p in ordered],dtype=np.int64)
    strata=defaultdict(list)
    for j,p in enumerate(ordered):
        strata[p["quantity"],p["template_id"]].append(j)
    rng=np.random.default_rng(20261203)
    draws=np.concatenate([rng.choice(i,(10000,len(i))) for k,i in sorted(strata.items())],axis=1)
    avg=flags[draws].mean(axis=1)
    rate=flags.mean(axis=0)
    bounds=np.quantile(np.column_stack([avg,avg[:,0]-avg[:,1]]),[.025,.975],axis=0)
    categories=Counter((int(a),int(b)) for a,b in flags)
    return dict(quantity=records[0]["quantity"] if len({p["quantity"] for p in records})==1 else "ALL",
                pairs=len(records),direct_correct=int(flags[:,0].sum()),derived_correct=int(flags[:,1].sum()),
                direct_accuracy=rate[0],direct_ci_low=bounds[0,0],direct_ci_high=bounds[1,0],
                derived_accuracy=rate[1],derived_ci_low=bounds[0,1],derived_ci_high=bounds[1,1],
                direct_minus_derived=rate[0]-rate[1],gap_ci_low=bounds[0,2],gap_ci_high=bounds[1,2],
                both=categories[1,1],direct_only=categories[1,0],derived_only=categories[0,1],neither=categories[0,0])


def main():
    pubfile, keyfile = (BASE/"design"/name for name in ("public.jsonl","key.jsonl"))
    predfile = BASE/"online/predictions.jsonl"
    freeze = json.loads((BASE/"design/freeze.json").read_bytes())
    receipt = json.loads((BASE/"online/complete.json").read_bytes())
    assert digest(pubfile)==receipt["public_sha256"]==freeze["public_sha"]
    assert digest(keyfile)==freeze["key_sha"] and digest(predfile)==receipt["predictions_sha256"]
    assert receipt["endpoints"]==receipt["backbone_forwards"]==receipt["pointer_calls"]==384
    qs={r["opaque_id"]:r for r in read(pubfile)}
    keys={r["opaque_id"]:r for r in read(keyfile)}
    predictions=read(predfile)
    assert len(qs)==len(keys)==len(predictions)==384
    assert set(qs)==set(keys)=={r["opaque_id"] for r in predictions}
    result, pairs = [], defaultdict(dict)
    top_ties=0
    for i,r in enumerate(predictions):
        q, k = qs[r["opaque_id"]],keys[r["opaque_id"]]
        menu = q["candidates"]
        assert q["opaque_id"]==r["opaque_id"] and r["input_order"]==i and r["candidates"]==menu
        ids=[c["id"] for c in menu]
        values=[float(c["text"]) for c in menu]
        assert ids==list("ABCDEF") and len(set(values))==6
        keysort=lambda v:hashlib.sha256(f"systemone-native-v1|{k['pair_id']}|{v:g}".encode()).digest()
        assert values==sorted(values,key=keysort)
        gold=ids.index(k["gold"])
        assert values[gold]==k["true_value"]
        z=r["logits"]; best=z.index(max(z))
        assert ids[best]==r["prediction"] and values[best]==float(r["predicted_value"])
        top_ties+=int(z.count(max(z))>1)
        offset=max(z)+math.log(math.fsum(math.exp(v-max(z)) for v in z))
        assert all(abs((t-offset)-lp)<1e-12 for t,lp in zip(z,r["logp"],strict=True))
        assert all(abs(math.exp(lp)-p)<1e-12 for lp,p in zip(r["logp"],r["probabilities"],strict=True))
        item=dict(**k,evidence=q["evidence"],prediction_letter=ids[best],prediction_value=values[best],
                  correct=best==gold,absolute_numeric_error=abs(values[best]-values[gold]),
                  gold_rank=1+sum(t>z[gold] for t in z),gold_logp=r["logp"][gold],
                  options=[dict(**c,logit=t,logp=lp,probability=p) for c,t,lp,p in
                           zip(menu,z,r["logp"],r["probabilities"],strict=True)])
        result.append(item)
        assert k["modality"] not in pairs[k["pair_id"]]
        pairs[k["pair_id"]][k["modality"]]=item
    assert len(pairs)==192
    paired=[]
    for pid,ends in sorted(pairs.items()):
        assert set(ends)=={"direct","derived"}
        x,y=ends["direct"],ends["derived"]
        assert all(x[k]==y[k] for k in ("quantity","template_id","true_value","gold"))
        assert [(o["id"],o["text"]) for o in x["options"]]==[(o["id"],o["text"]) for o in y["options"]]
        paired.append(dict(pair_id=pid,quantity=x["quantity"],template_id=x["template_id"],true_value=x["true_value"],
                           direct={k:x[k] for k in ("opaque_id","prediction_letter","prediction_value","correct","gold_logp")},
                           derived={k:y[k] for k in ("opaque_id","prediction_letter","prediction_value","correct","gold_logp")}))
    groups=defaultdict(list)
    templates=defaultdict(list)
    for r in paired:
        groups[r["quantity"]].append(r)
        templates[r["template_id"]].append(r)
    assert len(groups)==8 and all(len(v)==24 for v in groups.values()) and len(templates)==16
    summary=[paired_summary(paired),*[paired_summary(data) for q,data in sorted(groups.items())]]
    tmpl=[dict(template_id=t,**paired_summary(data)) for t,data in sorted(templates.items())]
    arm_stats=[]
    for q in ["ALL",*sorted(groups)]:
        for m in ("direct","derived"):
            subset=[r for r in result if (q=="ALL" or r["quantity"]==q) and r["modality"]==m]
            arm_stats.append(dict(quantity=q,modality=m,n=len(subset),mean_gold_logp=statistics.mean(r["gold_logp"] for r in subset),
                             mean_gold_rank=statistics.mean(r["gold_rank"] for r in subset),
                             # Errors in native units are comparable only within a quantity.
                             mean_absolute_numeric_error=statistics.mean(r["absolute_numeric_error"] for r in subset) if q!="ALL" else None))
    out=BASE/"analysis"
    out.mkdir(parents=True,exist_ok=True)
    write_rows(out/"scored.jsonl",result)
    write_rows(out/"paired_questions.jsonl",paired)
    csv_file(out/"by_quantity.csv",summary)
    csv_file(out/"by_template.csv",tmpl)
    csv_file(out/"arm_metrics.csv",arm_stats)
    report=dict(source_public_sha256=digest(pubfile),source_key_sha256=digest(keyfile),source_predictions_sha256=digest(predfile),
                native_runner=receipt["runner_sha256"],local_scorer=digest(Path(__file__)),paired_questions=len(paired),
                top_ties=top_ties,overall=summary[0],bootstrap="10000 paired source-question samples within quantity and template; seed 20261203, percentile 95% CI",
                chance_six_way=1/6, six_choices_and_hash_order_verified=True,identical_menu_within_every_pair=True,
                files={f:digest(out/f) for f in ("scored.jsonl","paired_questions.jsonl","by_quantity.csv","by_template.csv","arm_metrics.csv")})
    publish(out/"verification.json",(json.dumps(report,indent=2,allow_nan=False)+"\n").encode())
    print(json.dumps(summary))


if __name__=="__main__":
    main()
