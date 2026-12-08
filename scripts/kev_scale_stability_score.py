"""Question-weighted, content-ID aligned native KEV stability on frozen menu perturbations."""
import argparse
from collections import Counter, defaultdict
import csv
from itertools import combinations
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np

from kev_menu_paired_prepare import read_rows, sha


ARMS = ("original", "reverse", "reorder", "single", "double", "pair")
MODELS = ("Kev-4B", "Kev-9B", "Kev-27B")
DRAWS = 10000
SEED = 20261203
WHO = "Who&When"


def check(ok, message):
    if not ok:
        raise ValueError(message)


def key(r):
    return r["dataset"], r["qid"]


def menu_key(r):
    return *key(r), tuple(r["order"])


def unique(rows, fn, name):
    out = {}
    for r in rows:
        k = fn(r)
        check(k not in out, f"Duplicate {name}: {k}")
        out[k] = r
    return out


def write_csv(path, rows, fields=None):
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields or list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def encode(value):
    return json.dumps(value, ensure_ascii=False, separators=(",",":"))


def load_questions(path, anchor=False):
    questions = unique(read_rows(path), key, "question")
    menus = {}
    for k, q in questions.items():
        ids = tuple(c["id"] for c in q["candidates"])
        size = len(ids)
        check(size >= 4 and len(set(ids)) == size and q["wave"] and q["group"], f"Invalid question {k}")
        views = unique(q["views"], lambda v: (v["arm"],v["index"]), f"view {k}")
        arms = tuple(a for a in ARMS if not anchor or a != "reverse")
        check({a for a, _ in views} == set(arms), f"Missing arm {k}")
        check(tuple(views["original",0]["order"]) == ids, f"Original order mismatch {k}")
        if not anchor:
            check(tuple(views["reverse",0]["order"]) == ids[::-1], f"Reverse order mismatch {k}")
        for arm in arms:
            count = 1 if arm in ("original","reverse") else size
            check({i for a,i in views if a == arm} == set(range(count)), f"Invalid indices {k}, {arm}")
            size_after = {"single":size-1,"double":size-2,"pair":2}.get(arm, size)
            orders = [tuple(views[arm,i]["order"]) for i in range(count)]
            check(len(set(orders)) == count, f"Repeated menu within {k}, {arm}")
            for order in orders:
                check(len(order) == len(set(order)) == size_after and set(order) <= set(ids), f"Invalid menu {k}, {arm}")
                if size_after < size:
                    check(tuple(c for c in ids if c in order) == order, f"Deletion also reordered {k}, {arm}")
            if count == size:
                frequency = Counter(c for order in orders for c in order)
                check(all(frequency[c] == size_after for c in ids), f"Unbalanced candidate survival {k}, {arm}")
        for (arm, ix), view in views.items():
            menus.setdefault((*k,tuple(view["order"])), []).append((arm,ix))
        for pos in range(size):
            check({views["reorder",i]["order"][pos] for i in range(size)} == set(ids),
                  f"Unbalanced positions {k}, slot {pos}")
        for i in range(size):
            single, double, pair = (set(views[a,i]["order"]) for a in ("single","double","pair"))
            check(pair <= double <= single, f"Non-nested deletions {k}, index {i}")
    return questions, menus


def load_predictions(paths, menus, anchors):
    by_model = defaultdict(dict)
    for path in paths:
        for r in read_rows(path):
            m, k = r["model"], menu_key(r)
            check(m in MODELS and k not in by_model[m], f"Duplicate/unknown inference {m}, {k}")
            order = k[-1]
            z = np.asarray(r["logits"], dtype=float)
            check(z.shape == (len(order),) and np.isfinite(z).all() and order[int(z.argmax())] == r["prediction"],
                  f"Invalid logits or content prediction {m}, {k}")
            check(k in menus or k in anchors, f"Unregistered inference {m}, {k}")
            by_model[m][k] = r
    check(set(by_model) == set(MODELS), "Require complete 4B, 9B and 27B prediction panels")
    for m, values in by_model.items():
        check(menus.keys() <= values.keys(), f"Missing {len(menus.keys()-values.keys())} menus for {m}")
    return by_model


def intervals(samples):
    """Bootstrap complete questions or Who root groups, stratified by acquisition wave."""
    if not samples:
        return None, None, None
    by_wave = defaultdict(lambda: defaultdict(list))
    for q, val in samples:
        unit = unit_id(q)
        by_wave[q["wave"]][unit].append(float(val))
    rng = np.random.default_rng(SEED)
    numerator, denominator = np.zeros(DRAWS), np.zeros(DRAWS)
    for wave in sorted(by_wave):
        # Multinomial multiplicities over identical (cluster sum, cluster size) pairs give
        # the same bootstrap distribution as drawing labeled clusters with replacement.
        clusters = list(by_wave[wave].values())
        freq = Counter((round(sum(vals),14), len(vals)) for vals in clusters)
        cells = sorted(freq)
        weights = rng.multinomial(len(clusters), [freq[c]/len(clusters) for c in cells], size=DRAWS)
        numerator += np.einsum("ij,j->i", weights, np.array([s for s,_ in cells]))
        denominator += np.einsum("ij,j->i", weights, np.array([n for _,n in cells]))
    lo, hi = np.quantile(numerator/denominator, [.025,.975])
    return float(np.mean([v for _,v in samples])), float(lo), float(hi)


def unit_id(q):
    return q["group"] if q["dataset"] == WHO else q["qid"]


def scope_samples(questions):
    scopes = defaultdict(list)
    for k, q in sorted(questions.items()):
        ds, _ = k
        scopes[ds,"all","all"].append(k)
        scopes[ds,"wave",q["wave"]].append(k)
        scopes[ds,"original_k",len(q["candidates"])].append(k)
    return scopes


def transition(before, after, gold):
    if before == after:
        return "stable_correct" if before in gold else "stable_wrong"
    if before in gold:
        return "correct_to_other_correct" if after in gold else "correct_to_wrong"
    return "wrong_to_correct" if after in gold else "wrong_to_other_wrong"


def view_scores(questions, labels, predictions):
    question_rows, menu_rows = [], []
    cells = {}
    for k, q in sorted(questions.items()):
        ids = [c["id"] for c in q["candidates"]]
        label = labels[k]["gold"]
        gold = {label} if isinstance(label,str) else set(label)
        check(gold and gold <= set(ids), f"Invalid gold {k}")
        metadata = dict(dataset=k[0],qid=k[1],group=q["group"],wave=q["wave"],original_k=len(ids))
        for model in MODELS:
            table = predictions[model]
            base = table[*k,tuple(ids)]["prediction"]
            by_arm = defaultdict(list)
            for v in sorted(q["views"],key=lambda v:(ARMS.index(v["arm"]),v["index"])):
                order = v["order"]
                after = table[*k,tuple(order)]["prediction"]
                rec = dict(**metadata, model=model, arm=v["arm"], index=v["index"], order=encode(order),
                           remaining_k=len(order), removed_k=len(ids)-len(order), deleted=encode([c for c in ids if c not in order]),
                           original_prediction=base, prediction=after, gold=encode(sorted(gold)),
                           original_correct=base in gold, correct=after in gold, gold_retained=bool(gold.intersection(order)),
                           original_retained=base in order, changed=base != after, transition=transition(base,after,gold))
                by_arm[v["arm"]].append(rec)
                menu_rows.append(rec)
            for arm, rows in by_arm.items():
                cells[k,model,arm] = rows
                eligible = [r for r in rows if r["original_retained"]]
                gold_eligible = [r for r in eligible if r["gold_retained"]]
                check(eligible, f"No retained-original views {k}, {model}, {arm}")
                changes = sum(r["changed"] for r in eligible)
                question_rows.append(dict(**metadata,model=model,arm=arm,original_prediction=base,
                                         original_correct=base in gold, views=len(rows), forced=len(rows)-len(eligible),
                                         eligible=len(eligible), changes=changes, change_rate=changes/len(eligible),
                                         eligible_gold_retained=len(gold_eligible), changes_gold_retained=sum(r["changed"] for r in gold_eligible),
                                         ever_changed=bool(changes), always_same_wrong=base not in gold and changes==0,
                                         always_wrong=base not in gold and all(not r["correct"] for r in eligible),
                                         all_gold_retained_views_wrong=(base not in gold and all(not r["correct"] for r in gold_eligible)
                                                                       if gold_eligible else None)))
    return cells, question_rows, menu_rows


def by_model_summary(questions, scopes, cells):
    primary, quality, forced, original = [], [], [], []
    for (ds, typ, val), keys in scopes.items():
        info = dict(dataset=ds,scope=typ,stratum=val)
        for m in MODELS:
            scores = [(questions[k], int(cells[k,m,"original"][0]["original_correct"])) for k in keys]
            acc, lo, hi = intervals(scores)
            original.append(dict(**info,model=m,questions=len(scores),correct=sum(y for _,y in scores),
                                 resampling_units=len({unit_id(q) for q,_ in scores}),
                                 accuracy=acc,ci_low=lo,ci_high=hi))
            for arm in ARMS:
                views = [cells[k,m,arm] for k in keys]
                full_count = sum(map(len,views))
                removed = [r for rs in views for r in rs if not r["original_retained"]]
                forced.append(dict(**info,model=m,arm=arm,questions=len(keys),views=full_count,
                                   forced_views=len(removed),question_weighted_forced_rate=float(np.mean(
                                       [sum(not r["original_retained"] for r in rs)/len(rs) for rs in views])),
                                   forced_to_correct=sum(r["correct"] for r in removed),
                                   forced_gold_retained=sum(r["gold_retained"] for r in removed)))
                for subset in ("all_gold_status","gold_retained"):
                    rates, any_flips, all_rows = [], [], []
                    persist_wrong, stable_wrong, start_wrong, ever_changed = 0, 0, 0, 0
                    for k, rows in zip(keys, views, strict=True):
                        selected = [r for r in rows if r["original_retained"] and
                                    (subset=="all_gold_status" or r["gold_retained"])]
                        if not selected:
                            continue
                        changed = sum(r["changed"] for r in selected)
                        rates.append((questions[k], changed/len(selected)))
                        any_flips.append((questions[k], int(changed>0)))
                        all_rows.extend(selected)
                        ever_changed += changed>0
                        if not selected[0]["original_correct"]:
                            start_wrong += 1
                            persist_wrong += all(not r["correct"] for r in selected)
                            stable_wrong += changed==0
                    mean, lo, hi = intervals(rates)
                    ever_rate, ever_lo, ever_hi = intervals(any_flips)
                    t = Counter(r["transition"] for r in all_rows)
                    meta = dict(**info,model=m,arm=arm,subset=subset,cohort_questions=len(keys),eligible_questions=len(rates),
                                eligible_resampling_units=len({unit_id(q) for q,_ in rates}),eligible_views=len(all_rows))
                    primary.append(dict(**meta,changed_views=sum(r["changed"] for r in all_rows),ever_changed_questions=ever_changed,
                                        change_rate=mean,ci_low=lo,ci_high=hi,ever_changed_rate=ever_rate,
                                        ever_ci_low=ever_lo,ever_ci_high=ever_hi))
                    quality.append(dict(**meta,start_wrong_questions=start_wrong,always_wrong_questions=persist_wrong,
                                        always_same_wrong_questions=stable_wrong,eligible_gold_missing=sum(not r["gold_retained"] for r in all_rows),
                                        always_wrong_rate=persist_wrong/start_wrong if start_wrong else None,
                                        always_same_wrong_rate=stable_wrong/start_wrong if start_wrong else None,
                                        **{name:t[name] for name in ("correct_to_wrong","wrong_to_correct","wrong_to_other_wrong",
                                                                     "correct_to_other_correct","stable_wrong","stable_correct")}))
    return primary, quality, forced, original


def grouped_accuracy(questions, scopes, cells):
    table = []
    for (ds, typ, val), keys in scopes.items():
        for m in MODELS:
            for arm in ARMS:
                for subset in ("all_gold_retained","gold_and_original_retained"):
                    baseline, perturbed, differences = [], [], []
                    views, hits, initial_hits, distinct_correct = 0, 0, 0, 0
                    for k in keys:
                        rows = [r for r in cells[k,m,arm] if r["gold_retained"] and
                                (subset=="all_gold_retained" or r["original_retained"])]
                        if not rows:
                            continue
                        before = int(rows[0]["original_correct"])
                        correct = sum(r["correct"] for r in rows)
                        after = correct / len(rows)
                        q = questions[k]
                        baseline.append((q,before))
                        perturbed.append((q,after))
                        differences.append((q,after-before))
                        distinct_correct += before
                        views += len(rows)
                        hits += correct
                        initial_hits += before*len(rows)
                    base, base_lo, base_hi = intervals(baseline)
                    acc, lo, hi = intervals(perturbed)
                    net, net_lo, net_hi = intervals(differences)
                    table.append(dict(dataset=ds,scope=typ,stratum=val,model=m,arm=arm,subset=subset,
                                      cohort_questions=len(keys),eligible_questions=len(baseline),eligible_views=views,
                                      eligible_resampling_units=len({unit_id(q) for q,_ in baseline}),
                                      original_correct_questions=distinct_correct,original_correct_views=initial_hits,
                                      perturbed_correct_views=hits,original_accuracy=base,original_ci_low=base_lo,
                                      original_ci_high=base_hi,perturbed_accuracy=acc,perturbed_ci_low=lo,perturbed_ci_high=hi,
                                      delta=net,delta_ci_low=net_lo,delta_ci_high=net_hi))
    return table


def paired_summary(questions, scopes, cells):
    paired, depth, original = [], [], []
    for (ds, typ, val), keys in scopes.items():
        info = dict(dataset=ds,scope=typ,stratum=val)
        for smaller, larger in combinations(MODELS, 2):
            matched = [(questions[k],int(cells[k,larger,"original"][0]["correct"]),
                        int(cells[k,smaller,"original"][0]["correct"])) for k in keys]
            diff, low, high = intervals([(q,b-a) for q,b,a in matched])
            original.append(dict(**info,larger=larger,smaller=smaller,n=len(matched),
                                 resampling_units=len({unit_id(q) for q,_,_ in matched}),
                                 larger_correct=sum(b for _,b,_ in matched),smaller_correct=sum(a for _,_,a in matched),
                                 wrong_to_correct=sum(b>a for _,b,a in matched),correct_to_wrong=sum(b<a for _,b,a in matched),
                                 delta=diff,ci_low=low,ci_high=high))
            for arm in ARMS:
                blocks = defaultdict(list)
                for k in keys:
                    small, large = cells[k,smaller,arm], cells[k,larger,arm]
                    agree = small[0]["original_prediction"] == large[0]["original_prediction"]
                    agree = "same" if agree else "different"
                    for subset in ("all_gold_status","gold_retained"):
                        common = [(a,b) for a,b in zip(small,large,strict=True)
                                  if a["original_retained"] and b["original_retained"] and
                                  (subset=="all_gold_status" or a["gold_retained"])]
                        row = (questions[k], len(small), len(common), sum(a["changed"] for a,b in common),
                               sum(b["changed"] for a,b in common))
                        blocks["all",subset].append(row)
                        blocks[agree,subset].append(row)
                for status in ("all","same","different"):
                    for subset in ("all_gold_status","gold_retained"):
                        group = blocks[status,subset]
                        covered = [(q,n,l,h) for q,_,n,l,h in group if n]
                        rs = [(q,(h-l)/n) for q,n,l,h in covered]
                        effect, lo, hi = intervals(rs)
                        paired.append(dict(**info,arm=arm,larger=larger,smaller=smaller,original_agreement=status,
                                           subset=subset,cohort_questions=len(keys),stratum_questions=len(group),
                                           eligible_questions=len(rs),stratum_views=sum(b[1] for b in group),
                                           eligible_resampling_units=len({unit_id(q) for q,_ in rs}),
                                           common_views=sum(n for _,n,_,_ in covered),
                                           coverage_of_stratum=len(rs)/len(group) if group else None,
                                           coverage_of_cohort=len(rs)/len(keys),
                                           larger_changes=sum(h for _,_,_,h in covered),smaller_changes=sum(l for _,_,l,_ in covered),
                                           larger_rate=float(np.mean([h/n for _,n,_,h in covered])) if rs else None,
                                           smaller_rate=float(np.mean([l/n for _,n,l,_ in covered])) if rs else None,
                                           delta=effect,ci_low=lo,ci_high=hi))
        for m in MODELS:
            for first, second in (("reorder","single"),("single","double"),("double","pair"),("single","pair")):
                for subset in ("all_gold_status","gold_retained"):
                    effects = defaultdict(list)
                    view_counts = Counter()
                    for k in keys:
                        indexed = [{r["index"]:int(r["changed"]) for r in cells[k,m,a] if r["original_retained"] and
                                    (subset=="all_gold_status" or r["gold_retained"])} for a in (first,second)]
                        supports = [("arm_specific",list(indexed[0]),list(indexed[1]))]
                        if first != "reorder":
                            common = sorted(indexed[0].keys() & indexed[1].keys())
                            supports.append(("same_nested_index",common,common))
                        for support, earlier, later in supports:
                            if earlier and later:
                                delta = np.mean([indexed[1][i] for i in later]) - np.mean([indexed[0][i] for i in earlier])
                                effects[support].append((questions[k],delta))
                                view_counts[support,"first"] += len(earlier)
                                view_counts[support,"second"] += len(later)
                    for support in (("arm_specific",) if first=="reorder" else ("arm_specific","same_nested_index")):
                        items = effects[support]
                        difference, lo, hi = intervals(items)
                        depth.append(dict(**info,model=m,first=first,second=second,subset=subset,support=support,n=len(items),
                                          first_views=view_counts[support,"first"],second_views=view_counts[support,"second"],
                                          delta_second_minus_first=difference,ci_low=lo,ci_high=hi))
    return paired, depth, original


def latency_summary(paths, menus, anchors, predictions):
    groups, replay = defaultdict(list), []
    for path in paths:
        for r in read_rows(path):
            k, m = menu_key(r), r["model"]
            check(m in MODELS and k in predictions[m] and (k in menus or k in anchors), f"Unmatched timing {k}")
            check(r.get("physical_batch") == 1 and r.get("warm") is True, "Require warm singleton timing")
            sec = r["seconds"]
            check(np.isfinite(sec) and sec>0, f"Invalid latency {k}")
            if k not in menus:
                continue
            formal = predictions[m][k]
            live = np.asarray(r["logits"], dtype=float)
            check(live.shape == (len(k[-1]),) and np.isfinite(live).all()
                  and k[-1][int(live.argmax())] == r["prediction"], f"Invalid singleton scores {k}")
            check(formal["input_ids_sha256"] == r["input_ids_sha256"] and formal["tokens"] == r["tokens"],
                  f"Singleton replay encoding differs {m}, {k}")
            difference = float(np.abs(live-np.asarray(formal["logits"])).max())
            replay.append(dict(model=m,dataset=k[0],qid=k[1],order=encode(k[2]),formal_batch=formal.get("physical_batch"),
                               formal_choice=formal["prediction"],singleton_choice=r["prediction"],
                               changed=formal["prediction"] != r["prediction"],max_abs_logit_difference=difference))
            # The frozen latency schedule samples index zero in each arm. A different
            # index that aliases an already timed menu is not a second sample here.
            arms = {arm for arm, ix in menus[k] if ix==0}
            for which in ("all_unique", *sorted(arms)):
                groups[m,k[0],which].append((sec, k))
    out = []
    for (model,ds,arm), records in sorted(groups.items()):
        ms = [1000*s for s,_ in records]
        out.append(dict(model=model,dataset=ds,arm=arm,requests=len(ms),unique_menus=len({k for _,k in records}),
                        unique_questions=len({k[:2] for _,k in records}),mean_ms=float(np.mean(ms)),
                        median_ms=float(np.median(ms)),p95_ms=float(np.quantile(ms,.95))))
    return out, replay


def plots(out, primary):
    names = {"original":"Original","reverse":"Reverse","reorder":"Balanced\nreorders","single":"Drop one",
             "double":"Drop two","pair":"Keep two"}
    displayed = [r for r in primary if r["scope"] == "all" and r["subset"] == "all_gold_status"]
    ymax = min(1., max(.15, np.ceil(10*max(r["ci_high"] for r in displayed))/10))
    for ds in sorted({r["dataset"] for r in displayed}):
        fig, ax = plt.subplots(figsize=(8,4.3),layout="constrained")
        for i, (m,color,marker) in enumerate(zip(MODELS,("#225a85","#c46428","#177367"),("o","s","^"),strict=True)):
            data = {r["arm"]:r for r in displayed if r["dataset"]==ds and r["model"]==m}
            xs = np.arange(len(ARMS))+(i-1)*.10
            avg = np.array([data[a]["change_rate"] for a in ARMS])
            err = [np.maximum(0,avg-[data[a]["ci_low"] for a in ARMS]),
                   np.maximum(0,[data[a]["ci_high"] for a in ARMS]-avg)]
            ax.errorbar(xs,avg,yerr=err,ls="none",marker=marker,color=color,label=m,markersize=5,capsize=3)
        ax.axvline(2.5,color="#c4c8ca",lw=1,ls=":")
        ax.set(title=f"{ds} · {data['original']['cohort_questions']} questions",
               ylabel="Change from original choice\nwhen it remains available (95% CI)",xticks=range(len(ARMS)),
               xticklabels=[names[a] for a in ARMS],ylim=(-.018*ymax,1.025*ymax))
        ax.yaxis.set_major_formatter(PercentFormatter(1,decimals=0))
        ax.spines[["top","right"]].set_visible(False)
        ax.grid(axis="y",alpha=.25)
        fig.legend(*ax.get_legend_handles_labels(),frameon=False,ncols=3,loc="outside upper center")
        filename = {WHO:"who","CommonsenseQA":"csqa","AQuA-RAT":"aqua"}[ds]
        fig.savefig(out/f"{filename}_stability.png",dpi=175,bbox_inches="tight")
        plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--questions",type=Path,required=True)
    p.add_argument("--anchor-questions",type=Path)
    p.add_argument("--labels",type=Path,required=True)
    p.add_argument("--predictions",type=Path,nargs="+",required=True)
    p.add_argument("--timings",type=Path,nargs="*",default=[])
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    questions, menus = load_questions(a.questions)
    anchors = load_questions(a.anchor_questions,anchor=True)[1] if a.anchor_questions else {}
    check(menus.keys().isdisjoint(anchors), "Anchor overlap with main panel")
    labels = unique(read_rows(a.labels),key,"label")
    check(questions.keys() <= labels.keys(), "Missing test labels")
    predictions = load_predictions(a.predictions,menus,anchors)
    cells, question_rows, menu_rows = view_scores(questions,labels,predictions)
    scopes = scope_samples(questions)
    primary, quality, forced, original = by_model_summary(questions,scopes,cells)
    paired, depth, original_pairs = paired_summary(questions,scopes,cells)
    accuracy = grouped_accuracy(questions,scopes,cells)
    timing, replay = latency_summary(a.timings,menus,anchors,predictions)
    a.out.mkdir(parents=True, exist_ok=True)
    for filename, values in (("primary",primary),("gold_transitions",quality),("forced",forced),("original",original),
                             ("original_paired",original_pairs),
                             ("grouped_accuracy",accuracy),
                             ("paired_sizes",paired),("paired_depth",depth),("questions",question_rows),("views",menu_rows)):
        write_csv(a.out/f"{filename}.csv",values)
    write_csv(a.out/"latency.csv",timing,["model","dataset","arm","requests","unique_menus","unique_questions","mean_ms",
                                           "median_ms","p95_ms"])
    write_csv(a.out/"singleton_replay.csv",replay,["model","dataset","qid","order","formal_batch","formal_choice",
                                                 "singleton_choice","changed","max_abs_logit_difference"])
    plots(a.out,primary)
    parity = []
    for smaller,larger in combinations(MODELS,2):
        hashes = [(predictions[smaller][k].get("input_ids_sha256"), predictions[larger][k].get("input_ids_sha256")) for k in menus]
        pairs = [(x,y) for x,y in hashes if x and y]
        parity.append(dict(smaller=smaller,larger=larger,hash_pairs=len(pairs),identical_token_hashes=sum(x==y for x,y in pairs)))
    inputs = [a.questions,a.labels,*a.predictions,*a.timings]+([a.anchor_questions] if a.anchor_questions else [])
    raw_count = sum(len(r) for r in predictions.values())
    manifest = dict(questions=len(questions),logical_views=len(menu_rows)//len(MODELS),unique_menus=len(menus),
                    comparisons=len(menus)*len(MODELS),prediction_rows=raw_count,registered_anchor_menus=len(anchors),
                    excluded_anchor_predictions=raw_count-len(menus)*len(MODELS),
                    model_token_parity=parity,training="No fitting or threshold selection",
                    statistics="Physical menus are scored once per model. Count each frozen view within its own arm. "
                    "Within each question calculate the fraction of eligible views that change content ID; average over eligible "
                    "questions. Pair models on the intersection of menus retaining both original choices. Unadjusted 95% percentile "
                    f"intervals from {DRAWS} paired within-wave bootstrap replicates, seed {SEED}; Who resamples root groups. "
                    "A zero-eligible contrast is undefined. For K=4 drop-two and keep-two are the same physical menus. "
                    "Deletion-depth contrast arm_specific uses each arm's eligible views. same_nested_index pairs the "
                    "two scheduled nested menus only when both satisfy the eligibility condition. "
                    "Transitions are view counts. Gold-retained means at least one acceptable gold ID is available.",
                    inputs=[dict(file=f.as_posix(),sha256=sha(f)) for f in inputs],script_sha256=sha(Path(__file__)))
    (a.out/"summary.json").write_text(json.dumps(manifest,indent=2,ensure_ascii=False)+"\n",encoding="utf-8")
    print(f"{len(questions)} questions; {len(menus)} unique menus; {len(menu_rows)} scored model/view records.",flush=True)


if __name__=="__main__":
    main()
