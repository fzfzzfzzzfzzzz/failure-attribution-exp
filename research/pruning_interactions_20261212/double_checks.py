"""Read-only replay of frozen outputs. No fitting, inference or writes to earlier artifacts.
Run with python -B double_checks.py (Python 3.11, NumPy).
"""
from collections import defaultdict
import itertools
import json
from statistics import mean

import numpy as np
import replay as rp

MAC = rp.DEP / "macnet"
METHODS = ("old", "earlier", "later", "stronger", "mean", "additive")
ALERTS = METHODS + ("either_single",)


def verified(file, sha):
    assert rp.HASHES[file.relative_to(rp.RES).as_posix()] == sha


def datasets():
    questions = rp.who(rp.SCALE / "questions.jsonl")
    labels = rp.who(rp.SCALE / "labels.jsonl")
    meta = json.loads(rp.read(rp.SCALE / "manifest.json"))
    for field in ("questions", "labels"):
        verified(rp.SCALE / (field + ".jsonl"), meta[field + "_sha256"])
    assert len(questions) == 134 and set(questions) == set(labels)
    assert len({q["group"] for q in questions.values()}) == 124
    for model in ("kev4", "kev9", "kev27"):
        path = rp.SCALE / model / "predictions.jsonl"
        cache = rp.scores(path)
        assert json.loads(rp.read(path.parent / "complete.json"))["questions_sha256"] == meta["questions_sha256"]
        yield "Who&When", model, questions, labels, cache

    # Each of 175 chronological four-option lists was scored in all 6 two-option subsets.
    data, preds = [], {}
    for qpath, pred, n in (("questions", "kev4", 875), ("pair_questions", "pairs-out", 1050)):
        seal = json.loads(rp.read(MAC / pred / "complete.json"))
        path = MAC / (qpath + ".jsonl")
        data.append({q["qid"]: q for q in rp.records(path)})
        verified(path, seal["questions_sha256"])
        path = MAC / pred / "predictions.jsonl"
        rows = rp.records(path)
        verified(path, seal["predictions_sha256"])
        assert len(rows) == n == seal["rows"]
        for r in rows:
            k = r["qid"], tuple(r["order"])
            assert r["model"] == "Kev-4B" and r["dataset"] == "Who&When-Pro MacNet" and k not in preds
            preds[k] = dict(zip(r["order"], r["logits"], strict=True))
            assert rp.winner(preds[k], k[1]) == r["prediction"]
    questions, pairs = data
    labels = {q["qid"]: q for q in rp.records(MAC / "analysis_labels.jsonl")}
    assert set(questions) == set(labels) == set(pairs)
    assert len(questions) == len({q["group"] for q in questions.values()}) == 175
    for q, x in questions.items():
        y = pairs[q]
        assert {k:v for k,v in x.items() if k!="views"} == {k:v for k,v in y.items() if k!="views"}
        ids = tuple(item["id"] for item in x["candidates"])
        assert len(ids) == 4 and {tuple(v["order"]) for v in y["views"]} == set(itertools.combinations(ids, 2))
        x["views"] += [dict(v,arm="double") for v in y["views"]]
    yield "MacNet", "kev4", questions, labels, preds


def predict(ids, original, first, second):
    """Inputs include only the three pre-existing parent menus. No gold or double-deletion scores."""
    def span(menu):
        # Largest absolute change in a survivor pair's logit gap, invariant to a common shift.
        delta = [menu[i]-original[i] for i in ids]
        return max(delta)-min(delta)
    s1, s2 = span(first), span(second)
    scores = dict(old=original, earlier=first, later=second, stronger=first if s1 >= s2 else second,
                  mean={i: (first[i]+second[i])/2 for i in ids},
                  additive={i:first[i]+second[i]-original[i] for i in ids})
    return {key:rp.winner(z,ids) for key,z in scores.items()}, s1, s2


def all_pairs(dataset, model, questions, labels, cache):
    rows = []
    for q,case in questions.items():
        s = tuple(item["id"] for item in case["candidates"])
        z = cache[q,s]
        a = rp.winner(z,s)
        gold = set(labels[q]["gold"])
        assert gold and gold <= set(s)
        orders = [tuple(v["order"]) for v in case["views"] if v["arm"]=="double"]
        assert len(orders) == len(set(orders)) == (len(s) if dataset=="Who&When" else 6)
        for t in orders:
            assert t == tuple(i for i in s if i in t)
            j,k = [i for i in s if i not in t]  # chronological order
            x,y = [cache[q,tuple(i for i in s if i!=h)] for h in (j,k)]
            pred, sx, sy = predict(t,z,x,y)
            answer = rp.winner(cache[q,t],t)
            rows.append(dict(dataset=dataset,model=model,qid=q,group=case["group"],gold=" ".join(sorted(gold)),
                             full_choice=a,drop_first=j,drop_second=k,surviving=" ".join(t),
                             full_kept=int(a in t),gold_kept=int(gold<=set(t)),
                             full_correct=int(a in gold),gold_still_possible=int(bool(gold.intersection(t))),
                             all_remaining_correct=int(set(t)<=gold),double_choice=answer,double_correct=int(answer in gold),
                             earlier_change=sx,later_change=sy,**pred))
    return rows


def percent(a,b):
    return 100*a/b if b else None


def risk_ci(rows):
    """Cluster bootstrap of pooled deletion-pair ratios; skip draws with zero denominator."""
    groups = defaultdict(lambda: np.zeros(3, dtype=int))
    for group, harm, alarm in rows:
        groups[group] += [int(harm and alarm), int(harm), int(alarm)]
    if not rows:
        return {}
    values = np.asarray(list(groups.values()))
    rng = np.random.default_rng(rp.SEED)
    # Equal group sampling, each group brings all its observed traces and their deletion pairs.
    idx = rng.integers(len(values), size=(rp.R,len(values)))
    nums = values[:,0][idx].sum(axis=1)
    result = {}
    for col, label in [(1,"sensitivity"),(2,"ppv")]:
        den = values[:,col][idx].sum(axis=1)
        valid = den>0
        limits = np.quantile(100*nums[valid]/den[valid],[.025,.975]) if valid.any() else [None,None]
        result.update({label+"_low":limits[0],label+"_high":limits[1],label+"_valid":int(valid.sum())})
    return result


def estimate(rows, cohort, agreement, risk):
    assert rows and all(r["old"] == r["full_choice"] and r["full_kept"] for r in rows)
    traces = defaultdict(list)
    for r in rows:
        traces[r["qid"]].append(r)
    base = dict(dataset=rows[0]["dataset"],model=rows[0]["model"],cohort=cohort,traces=len(traces),
                groups=len({r["group"] for r in rows}),pairs=len(rows))
    switches = sum(r["double_choice"]!=r["old"] for r in rows)
    for method in METHODS:
        hits = sum(r[method]==r["double_choice"] for r in rows)
        recovered = sum(r[method]==r["double_choice"]!=r["old"] for r in rows)
        false_change = sum(r[method]!=r["double_choice"]==r["old"] for r in rows)
        with_additive_only = sum(r["additive"]==r["double_choice"]!=r[method] for r in rows)
        with_control_only = sum(r[method]==r["double_choice"]!=r["additive"] for r in rows)
        per_trace = []
        matched = []
        for t in traces.values():
            correct = mean(r[method]==r["double_choice"] for r in t)
            additive = mean(r["additive"]==r["double_choice"] for r in t)
            per_trace.append(correct*100)
            matched.append((t[0]["group"],100*(additive-correct)))
        pp,low,high = rp.interval(matched)
        agreement.append(dict(**base,method=method,matches=hits,pooled_pct=percent(hits,len(rows)),
                              mean_trace_pct=mean(per_trace),switches=switches,correct_changed_choice=recovered,
                              false_change=false_change,additive_only=with_additive_only,control_only=with_control_only,
                              additive_minus_method_pp=pp,cluster_low=low,cluster_high=high))
    for method in ALERTS:
        # Flag any predicted change without consulting the answer key.
        # Conditional and unfiltered PPVs differ because an unfiltered change may fix an error.
        alarms = [r["earlier"]!=r["old"] or r["later"]!=r["old"] if method=="either_single"
                  else r[method]!=r["old"] for r in rows]
        data = [(r["group"],bool(r["full_correct"] and not r["double_correct"]),flag)
                for r,flag in zip(rows,alarms,strict=True) if r["full_correct"]]
        tp = sum(harm and alarm for _,harm,alarm in data)
        nharm = sum(harm for _,harm,_ in data)
        nflag = sum(flag for _,_,flag in data)
        alarmed_rows = [r for r, flag in zip(rows, alarms, strict=True) if flag]
        gains = sum(not r["full_correct"] and r["double_correct"] for r in alarmed_rows)
        still_wrong = sum(not r["full_correct"] and not r["double_correct"] for r in alarmed_rows)
        assert nflag + gains + still_wrong == len(alarmed_rows)
        risk.append(dict(**base,method=method,initially_correct_pairs=len(data),initially_correct_traces=sum(
            t[0]["full_correct"] for t in traces.values()),harm=nharm,alarm_given_initially_correct=nflag,
            tp=tp,fp=nflag-tp,fn=nharm-tp,tn=len(data)-nharm-nflag+tp,sensitivity_pct=percent(tp,nharm),
            ppv_pct=percent(tp,nflag),**risk_ci(data),all_alarms=sum(alarms),
            ppv_harm_without_filter_pct=percent(tp,sum(alarms)),
            alarms_on_wrong_to_correct=gains,alarms_on_wrong_to_wrong=still_wrong))

def main():
    items, agreement, risk, pairs_n = [],[],[],{}
    previous = {r["model"]:r for r in json.loads((rp.OUT / "composition.json").read_text(encoding="utf8"))}
    for dataset,model,questions,labels,cache in datasets():
        rows = all_pairs(dataset,model,questions,labels,cache)
        items += rows
        pairs_n[dataset+"_"+model]=len(rows)
        kept = [r for r in rows if r["full_kept"]]
        strict = [r for r in kept if r["gold_kept"]]
        estimate(strict,"top_and_all_gold",agreement,risk)
        if dataset=="Who&When":
            p = previous[model]
            assert p["n"]==len(strict) and p["estimate_matches"]==agreement[-1]["matches"]
            assert p["joint_harm"]==risk[-2]["harm"] and p["orig_correct"]==risk[-2]["initially_correct_pairs"]
            assert p["switch_recovered"]==agreement[-1]["correct_changed_choice"]
        else:
            assert len(kept)==525 and len(rows)==1050
            assert all(r["all_remaining_correct"] for r in strict if r["full_correct"])
        estimate(kept,"top_kept",agreement,risk)
        if dataset=="MacNet":
            mixed = [r for r in kept if r["gold_still_possible"] and not r["all_remaining_correct"]]
            estimate(mixed,"top_and_one_gold_one_wrong",agreement,risk)
    rp.table("double_cases.csv",items)
    rp.table("double_agreement.csv",agreement)
    rp.table("double_risk.csv",risk)
    rp.dump("double_audit.json",dict(
        source="Archived ordered menus and logits only. Retrospective, no fitting or model execution.",
        estimand="Predict actual ordered double-deletion top choice, not the benchmark label.",
        controls={"old":"restrict original scores to both-deletion survivors",
                  "earlier":"restrict scores after dropping chronological earlier item",
                  "later":"restrict scores after dropping chronological later item",
                  "stronger":"pick the single drop changing any surviving pair margin most (tie: earlier)",
                  "mean":"average the two single-deletion logits",
                  "additive":"sum both single-deletion logits minus original logit",
                  "either_single":"risk-only baseline; at least one projected single-deletion top changes"},
        warning="Any predicted departure from the initial choice is flagged. Harm is initial hit -> double miss. "
                "Sensitivity and ppv_pct are pooled over initially correct eligible pairs only. "
                "ppv_harm_without_filter_pct also counts alarms on initially incorrect trials. "
                "MacNet strict original-hit cases all have two valid answers in the final pair; sensitivity undefined.",
        sample="Original: predefined hash-ring pairs, not exhaustive. MacNet: all six chronological pairs per trace. "
               "top_kept does not require the gold answer to survive; stricter subsets overlap.",
        uncertainty="Percentile cluster bootstrap by original task group. For agreement differences: equal traces, "
                    "then equal eligible pairs within trace. For risk ratios: pooled eligible pairs. "
                    "Intervals unadjusted for multiple comparisons. Empty denominators left blank.",
        bootstrap_seed=rp.SEED,resamples=rp.R,archived_doubles=pairs_n,input_hashes=rp.HASHES))
    print(pairs_n)


if __name__=="__main__":
    main()

