"""Independently verify sealed model outputs, timing parity, and paired stability point estimates."""
import argparse
from collections import Counter, defaultdict
import csv
import hashlib
from itertools import combinations, product
import json
import math
from pathlib import Path
import re
from statistics import mean, median, quantiles


ROOT = Path(__file__).resolve().parents[1] / "results/kev_scale_stability_20261203"
MODELS = ("Kev-4B", "Kev-9B", "Kev-27B")
ARMS = ("original", "reverse", "reorder", "single", "double", "pair")
SUBSETS = ("all_gold_status", "gold_retained")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return [json.loads(s) for s in path.read_bytes().splitlines()]


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def item(r):
    return r["dataset"], r["qid"]


def position(r):
    return *item(r), tuple(r["order"])


def first_choice(r):
    values, order = r["logits"], r["order"]
    require(len(values) == len(order) and all(map(math.isfinite, values)), "Invalid logits")
    winner = max(range(len(values)), key=values.__getitem__)
    require(order[winner] == r["prediction"], f"Stored choice disagrees with logits: {position(r)}")
    return order[winner]


def indexed(rows, key):
    book = {key(r):r for r in rows}
    require(len(rows) == len(book), "Duplicate key")
    return book


def physical_panel(qs):
    names, waves = defaultdict(list), defaultdict(list)
    for k, q in qs.items():
        waves[k[0],q["wave"]].append(k)
        for v in q["views"]:
            names[(*k, tuple(v["order"]))].append((v["arm"],v["index"]))
    def rank(k):
        return hashlib.sha256(json.dumps(["timing", *k], ensure_ascii=False, separators=(",",":")).encode()).digest()
    timed_items = {k for group in waves.values() for k in sorted(group, key=rank)[:4]}
    timed = {k:{arm for arm,i in views if i == 0} for k,views in names.items()
             if k[:2] in timed_items and any(i == 0 for _,i in views)}
    return names, timed


def check_run(folder, qs, names, timed, public_hash, revisions):
    done, setup = (json.loads((folder/f).read_bytes()) for f in ("complete.json","setup.json"))
    model = setup["model"]
    require(setup["questions_sha256"] == done["questions_sha256"] == public_hash, "Run/panel mismatch")
    require(done["questions"] == len(qs) and done["rows"] == done["menus"] == len(names)
            and done["timings"] == len(timed), "Completion counts disagree")
    for shard in setup["shards"]:
        m = shard["identity"]
        require(not shard["anchor"] and m["model"] == model and m["revision"] == revisions[model] and
                m["precision"] == "bfloat16" and m["head_dtype"] == "torch.float32" and
                m["temperature"] == 1 and not m["merged"] and m["attention"] == "sdpa", "Changed model setup")
    pred_path, timing_path = (folder/f for f in ("predictions.jsonl","timings.jsonl"))
    require(sha(pred_path) == done["predictions_sha256"] and sha(timing_path) == done["timings_sha256"],
            "Predictions or timings differ from completion seal")
    data, times = (indexed(read(f), position) for f in (pred_path,timing_path))
    require(data.keys() == names.keys() and times.keys() == timed.keys(), "Missing or unregistered menu")
    for k,p in data.items():
        first_choice(p)
        require(p["model"] == model and isinstance(p["tokens"],int) and p["tokens"] > 0 and
                re.fullmatch("[0-9a-f]{64}",p["input_ids_sha256"]), "Invalid model/token identity")
        require(1 <= p["physical_batch"] <= 4 and (p["tokens"] <= 512 or p["physical_batch"] == 1), "Invalid batch")
    grouped, by_batch = defaultdict(list), defaultdict(list)
    for k,t in times.items():
        p = data[k]
        first_choice(t)
        require(t["model"] == model and t["warm"] and t["physical_batch"] == 1 and t["tokens"] == p["tokens"]
                and t["input_ids_sha256"] == p["input_ids_sha256"] and math.isfinite(t["seconds"]) and t["seconds"]>0,
                "Timing did not use the matched warm singleton input")
        delta = max(abs(x-y) for x,y in zip(p["logits"],t["logits"],strict=True))
        by_batch[p["physical_batch"]].append((delta,p["prediction"]!=t["prediction"]))
        for arm in {"all_unique",*timed[k]}:
            grouped[model,k[0],arm].append((k, t["seconds"]*1000))
    cost = {}
    for k, entries in grouped.items():
        ms = [t for _,t in entries]
        cost[k] = dict(requests=len(ms), unique_menus=len(entries), unique_questions=len({p[:2] for p,_ in entries}),
                       mean_ms=mean(ms), median_ms=median(ms), p95_ms=quantiles(ms,n=100,method="inclusive")[94]
                       if len(ms)>1 else ms[0])
    report = dict(completion_sha256=sha(folder/"complete.json"), setup_sha256=sha(folder/"setup.json"),
                  predictions_sha256=done["predictions_sha256"], timings_sha256=done["timings_sha256"],
                  argmax_checks=len(data)+len(times), physical_batch_sizes=dict(Counter(r["physical_batch"] for r in data.values())),
                  timed=len(times), singleton_vs_recorded={n:dict(n=len(entries), argmax_differences=sum(y for _,y in entries),
                      max_abs_logit_diff=max(v for v,_ in entries)) for n,entries in sorted(by_batch.items())})
    return model, data, cost, report


def question_counts(k, q, arm, models, tables, gold):
    """Return eligible menus and changes for one item, using the intersection across model baselines."""
    ids = tuple(c["id"] for c in q["candidates"])
    original = [tables[m][(*k,ids)]["prediction"] for m in models]
    orders = {tuple(v["order"]) for v in q["views"] if v["arm"] == arm}
    eligible = [o for o in orders if set(original) <= set(o) and (gold is None or not gold.isdisjoint(o))]
    changes = [sum(tables[m][(*k,o)]["prediction"] != start for o in eligible)
               for m,start in zip(models,original,strict=True)]
    return len(orders), len(eligible), changes, len(set(original)) == 1


def ratio(a,b):
    return a/b if b else None


def check_rows(file, fields, expected):
    with file.open(encoding="utf-8",newline="") as handle:
        observed = indexed(list(csv.DictReader(handle)), lambda r:tuple(r[f] for f in fields))
    require(observed.keys() == expected.keys(), f"Unexpected strata in {file.name}")
    n = 0
    for k, metrics in expected.items():
        for name,wanted in metrics.items():
            raw = observed[k][name]
            require((raw == "" if wanted is None else math.isclose(float(raw),wanted,rel_tol=1e-11,abs_tol=1e-12)),
                    f"{file.name} {k} {name}: observed={raw} computed={wanted}")
            n += 1
    return dict(rows=len(expected), numerical_fields_verified=n, sha256=sha(file))


def point_estimates(qs, tables, labels):
    scopes = defaultdict(list)
    for k,q in qs.items():
        for scope,value in (("all","all"),("wave",q["wave"]),("original_k",str(len(q["candidates"])))):
            scopes[k[0],scope,value].append(k)
    pri, pair, acc, original_pairs, grouped = {}, {}, {}, {}, {}
    for scope, ks in scopes.items():
        starts = {}
        for m in MODELS:
            starts[m] = {k:tables[m][(*k,tuple(c["id"] for c in qs[k]["candidates"]))]["prediction"] for k in ks}
            y = sum(starts[m][k] in labels[k] for k in ks)
            acc[(*scope,m)] = dict(questions=len(ks),correct=y,accuracy=y/len(ks))
            for arm,subset in product(ARMS,("all_gold_retained","gold_and_original_retained")):
                parts = []
                units = set()
                for k in ks:
                    orders = {tuple(v["order"]) for v in qs[k]["views"] if v["arm"]==arm and labels[k].intersection(v["order"])
                              and (subset=="all_gold_retained" or starts[m][k] in v["order"])}
                    if orders:
                        hits = sum(tables[m][(*k,o)]["prediction"] in labels[k] for o in orders)
                        parts.append((len(orders), hits, int(starts[m][k] in labels[k])))
                        units.add(qs[k]["group"] if k[0]=="Who&When" else k[1])
                initial = sum(b for _,_,b in parts)
                after = mean(h/n for n,h,_ in parts) if parts else None
                before = ratio(initial,len(parts))
                grouped[(*scope,m,arm,subset)] = dict(cohort_questions=len(ks),eligible_questions=len(parts),
                    eligible_resampling_units=len(units),eligible_views=sum(n for n,_,_ in parts),
                    original_correct_questions=initial,original_correct_views=sum(n*b for n,_,b in parts),
                    perturbed_correct_views=sum(h for _,h,_ in parts),original_accuracy=before,perturbed_accuracy=after,
                    delta=after-before if parts else None)
        for lo,hi in combinations(MODELS,2):
            c = Counter((starts[lo][k] in labels[k], starts[hi][k] in labels[k]) for k in ks)
            original_pairs[(*scope,lo,hi)] = dict(n=len(ks),resampling_units=len({
                qs[k]["group"] if k[0]=="Who&When" else k[1] for k in ks}),
                smaller_correct=c[1,0]+c[1,1],larger_correct=c[0,1]+c[1,1],wrong_to_correct=c[0,1],
                correct_to_wrong=c[1,0],delta=(c[0,1]-c[1,0])/len(ks))
        for group,arm,subset in product([*( (m,) for m in MODELS), *combinations(MODELS,2)],ARMS,SUBSETS):
            stats = [question_counts(k,qs[k],arm,group,tables,labels[k] if subset=="gold_retained" else None) for k in ks]
            for status in (("all",) if len(group)==1 else ("all","same","different")):
                part = [s for s in stats if status=="all" or s[-1]==(status=="same")]
                cover = [s for s in part if s[1]]
                counts = [sum(s[2][j] for s in cover) for j in range(len(group))]
                rates = [mean(s[2][j]/s[1] for s in cover) if cover else None for j in range(len(group))]
                n, views = len(cover),sum(s[1] for s in cover)
                if len(group)==1:
                    flips = sum(bool(s[2][0]) for s in cover)
                    pri[(*scope,*group,arm,subset)] = dict(cohort_questions=len(ks),eligible_questions=n,
                        eligible_views=views,changed_views=counts[0],ever_changed_questions=flips,
                        change_rate=rates[0],ever_changed_rate=ratio(flips,n))
                else:
                    pair[(*scope,*group,arm,subset,status)] = dict(cohort_questions=len(ks),stratum_questions=len(part),
                        stratum_views=sum(s[0] for s in part),common_views=views,eligible_questions=n,
                        larger_changes=counts[1],smaller_changes=counts[0],larger_rate=rates[1],smaller_rate=rates[0],
                        coverage_of_stratum=ratio(n,len(part)),coverage_of_cohort=n/len(ks),
                        delta=rates[1]-rates[0] if cover else None)
    return pri,pair,acc,original_pairs,grouped


def main(root, folders, analysis, target):
    public = root/"questions.jsonl"
    source = json.loads((root/"manifest.json").read_bytes())
    fingerprint = sha(public)
    require(fingerprint == source["questions_sha256"], "Public freeze changed")
    qs = indexed(read(public),item)
    names,timed = physical_panel(qs)
    require(len(names)==19030 and len(qs)==774, "Unexpected formal cohort")
    cfg = Path(__file__).resolve().parents[1]/"configs/kev_scale_stability_20261203.json"
    revisions = json.loads(cfg.read_bytes())["models"]
    tables, costs, checks = {}, {}, {}
    for folder in folders:
        m, table, cost, summary = check_run(folder,qs,names,timed,fingerprint,revisions)
        require(m not in tables, "Duplicate model")
        tables[m],checks[m] = table,summary
        costs.update(cost)
    require(set(tables)==set(MODELS), "Require three independently sealed model runs before scoring")
    parity = {}
    for a,b in combinations(MODELS,2):
        for field in ("tokens","input_ids_sha256","physical_batch"):
            equal = sum(tables[a][k][field]==tables[b][k][field] for k in names)
            parity[f"{a}/{b}/{field}"] = equal
            require(equal == len(names), f"{a}/{b} mismatched {field}")
    # First access to official keys happens only after all three complete panels pass the checks above.
    labelpath = root/"labels.jsonl"
    require(sha(labelpath)==source["labels_sha256"], "Gold freeze changed")
    labels = {k:set(r["gold"]) for k,r in indexed(read(labelpath),item).items()}
    require(labels.keys() == qs.keys(), "Unmatched official keys")
    pri,pair,acc,original_pairs,grouped = point_estimates(qs,tables,labels)
    base = ["dataset","scope","stratum"]
    outputs = {}
    for name,fields,expected in (
        ("primary",[*base,"model","arm","subset"],pri),
        ("paired_sizes",[*base,"smaller","larger","arm","subset","original_agreement"],pair),
        ("original",[*base,"model"],acc),
        ("original_paired",[*base,"smaller","larger"],original_pairs),
        ("grouped_accuracy",[*base,"model","arm","subset"],grouped),
        ("latency",["model","dataset","arm"],costs)):
        outputs[name] = check_rows(analysis/(name+".csv"),fields,expected)
    raw = (json.dumps(dict(auditor_sha256=sha(Path(__file__)),questions_sha256=fingerprint,
               labels_sha256=source["labels_sha256"], logical_views=sum(map(len,names.values())),
               unique_menus=len(names), timing_questions=len({k[:2] for k in timed}),timed_menus=len(timed),
               runs=checks, cross_scale_matching=parity, score_checks=outputs),indent=2,sort_keys=True)+"\n").encode()
    if target.exists():
        require(target.read_bytes()==raw,"Different previous independent audit")
    else:
        with target.open("xb") as f:
            f.write(raw)
    print("Verified",len(qs),"questions,",len(names),"unique menus per model,",sum(v["rows"] for v in outputs.values()),"score rows")


if __name__=="__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root",type=Path,default=ROOT)
    ap.add_argument("--runs",type=Path,nargs=3,required=True)
    ap.add_argument("--analysis",type=Path,default=ROOT/"analysis")
    ap.add_argument("--out",type=Path,default=ROOT/"independent_audit.json")
    obj=ap.parse_args()
    main(obj.root,obj.runs,obj.analysis,obj.out)
