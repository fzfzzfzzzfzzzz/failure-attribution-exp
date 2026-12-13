"""Freeze all 134 A/B comparisons, then audit 27B rescoring on the strict Hybrid cohort."""
import argparse
from collections import Counter
import csv
import json
import math
from pathlib import Path

from external_pruning_analysis import sha
from kev_pruning_score_20261210 import bootstrap, require, rows, write_csv


ROOT = Path(__file__).resolve().parents[1]
OLD = ROOT / "results/kev_scale_stability_20261203"
HYBRID = ROOT / "results/hybrid_pruning_20261211/hybrid"
STUDY = ROOT / "results/hybrid27_review_20261212"
RUN = STUDY / "kev27"
OUT = STUDY / "analysis"


def load(path):
    return json.loads(path.read_bytes())


def save(path, obj):
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False)+"\n", encoding="utf8")


def predictions(path, model):
    result = {}
    for r in rows(path):
        if r["dataset"] != "Who&When":
            continue
        key = (r["qid"], tuple(r["order"]))
        values = r["logits"]
        require(key not in result and r["model"] == model and len(values) == len(r["order"])
                and all(math.isfinite(x) for x in values), "Invalid native prediction")
        require(r["prediction"] == r["order"][values.index(max(values))], "Native winner mismatch")
        result[key] = r
    return result


def rebuild():
    old_path = OLD/"kev27/predictions.jsonl"
    require(sha(old_path) == load(OLD/"kev27/complete.json")["predictions_sha256"], "Historical score hash")
    four_path = HYBRID/"kev4/predictions.jsonl"
    require(sha(four_path) == load(HYBRID/"kev4/complete.json")["predictions_sha256"], "4B score hash")
    old = predictions(old_path, "Kev-27B")
    four = predictions(four_path, "Kev-4B")
    questions = {q["qid"]: q for q in rows(OLD/"questions.jsonl") if q["dataset"] == "Who&When"}
    golds = {q["qid"]: q["gold"] for q in rows(OLD/"labels.jsonl") if q["dataset"] == "Who&When"}
    native_menus = {q["qid"]: q for q in rows(HYBRID/"menus.jsonl")}
    panel = [r for r in rows(HYBRID/"panels.jsonl") if r["arm"] == "hybrid"]
    require(len(panel) == len(questions) == len(golds) == 134, "Different population")
    records = []
    for p in panel:
        qid, full, short = p["qid"], tuple(p["original_order"]), tuple(p["order"])
        q = questions[qid]
        require(list(full) == [c["id"] for c in q["candidates"]] and q["group"] == p["group"] and
                list(short) == native_menus[qid]["order"] and short == tuple(s for s in full if s in short),
                f"Invalid shortlist: {qid}")
        subset = "Hand-Crafted" if q["subset"] == "handcrafted" else "Algorithm-Generated"
        source = ROOT/"vendor/who_when/Who&When"/subset/(str(int(qid.split("-")[-1]))+".json")
        benchmark = load(source)
        gold = f"s{int(benchmark['mistake_step'])+1:04}"
        require(golds[qid] == [gold] and gold in full, f"Gold mismatch: {qid}")
        r = dict(qid=qid, group=p["group"], question=benchmark["question"], gold=gold,
                 agent=native_menus[qid]["selected_agent"], n=len(full), k=len(short),
                 full_order=json.dumps(full), short_order=json.dumps(short), gold_retained=gold in short)
        for suffix, table in [("27", old), ("4", four)]:
            base = table[qid, full]
            scores = dict(zip(full, base["logits"], strict=True))
            a = base["prediction"]
            b = max(short, key=scores.get)
            eligible = a == gold and gold in short
            r.update({f"a{suffix}": a, f"b{suffix}": b,
                      f"strict{suffix}": eligible and 2 <= len(short) < len(full)})
        r["c4"] = four[qid, short]["prediction"] if len(short) >= 2 else short[0]
        r["historical_27b_exact_shortlist"] = (qid, short) in old
        records.append(r)
    records.sort(key=lambda r: r["qid"])
    return records, old, four, questions


def save_ab(records, questions):
    by_id = {r["qid"]: r for r in records}
    cohort = {r["qid"]: r for r in rows(RUN/"cohort.jsonl")}
    selected = [r for r in records if r["strict27"]]
    require({r["qid"] for r in selected} == set(cohort) and
            sum(r["historical_27b_exact_shortlist"] for r in selected) == 5, "Frozen selection differs")
    require(len(selected) == len({r["group"] for r in selected}) == 19, "Expected 19 distinct groups")
    queries = list(rows(RUN/"queries.jsonl"))
    require(len(queries) == len(cohort) and {q["qid"] for q in queries} == set(cohort), "Unexpected query cohort")
    for q in queries:
        qid = q["qid"]
        historical = questions[qid]
        require(q.keys() == historical.keys() and all(q[k] == historical[k] for k in q if k != "views"),
                f"Evidence or other public input changed: {qid}")
        r = by_id[qid]
        require([v["order"] for v in q["views"]] == [json.loads(r["full_order"]), json.loads(r["short_order"])],
                f"Query orders changed: {qid}")
        frozen = cohort[qid]
        require(frozen["group"] == r["group"] and frozen["gold"] == r["gold"] and
                frozen["historical_shortlist"] == r["historical_27b_exact_shortlist"], "Frozen roster mismatch")
    OUT.mkdir(exist_ok=True, parents=True)
    path = OUT/"all134_ab.csv"
    if path.exists():
        with path.open(encoding="utf8", newline="") as stream:
            saved = list(csv.DictReader(stream))
        expected = [{k:str(v) for k,v in r.items()} for r in records]
        require(saved == expected, "A/B table differed from freeze")
    else:
        write_csv(path, records)


def risk(rs, flag):
    n = len(rs)
    ids = [r["qid"] for r in rs if r[flag]]
    events = len(ids)
    groups = len({r["group"] for r in rs})
    result = dict(n=n, task_groups=groups, harmed=events, ids=ids)
    if n == 0:
        return result
    if 0 < events < n:
        rate, low, high = bootstrap(rs)([int(r[flag]) for r in rs])
        method = "eligible_task_group_bootstrap"
    elif groups == n:
        limit = .025 ** (1/n)
        rate = 100 * events/n
        low, high = (100*limit, 100) if events else (0, 100*(1-limit))
        method = "exact_binomial_assuming_independent_tasks"
    else:
        rate, low, high = 100*events/n, None, None
        method = "boundary_with_repeated_groups_interval_omitted"
    return dict(result, rate_pct=rate, ci_low_pct=low, ci_high_pct=high, method=method)


def cases(strict, fresh):
    chosen = [r for r in strict if r["harm27"]]
    for source in ("replayed_historical_short", "new_short"):
        stable = next((r for r in strict if not r["harm27"] and r["c27_source"] == source), None)
        if stable:
            chosen.append(stable)
    examples = []
    for r in chosen:
        subset = "Hand-Crafted" if r["qid"].startswith("ww-handcrafted-") else "Algorithm-Generated"
        path = Path("vendor/who_when/Who&When")/subset/(str(int(r["qid"].split("-")[-1]))+".json")
        original = load(ROOT/path)
        steps = []
        for sid in dict.fromkeys([r["gold"],r["c27"]]):
            s = original["history"][int(sid[1:])-1]
            steps.append(dict(step_id=sid, actor=s.get("name") or s["role"], excerpt=s["content"][:550]))
        qid = r["qid"]
        full, short = tuple(json.loads(r["full_order"])), tuple(json.loads(r["short_order"]))
        full_scores = dict(zip(full, fresh[qid, full]["logits"], strict=True))
        short_scores = dict(zip(short, fresh[qid, short]["logits"], strict=True))
        rival = max((s for s in short if s != r["gold"]), key=short_scores.get)
        examples.append(dict(qid=r["qid"],question=r["question"],harm27=r["harm27"],gold=r["gold"],
                             shortlist=json.loads(r["short_order"]),a27=r["a27"],b27=r["b27"],c27=r["c27"],
                             a4=r["a4"],c4=r["c4"],native_short_source=r["c27_source"],
                             strongest_shortlist_alternative=rival,
                             full_gold_minus_rival=full_scores[r["gold"]]-full_scores[rival],
                             short_gold_minus_rival=short_scores[r["gold"]]-short_scores[rival],
                             benchmark_reason=original.get("mistake_reason"),steps=steps,source=path.as_posix()))
    return examples


def finish(records, old, four):
    directory = RUN/"native"
    path = directory/"predictions.jsonl"
    seal = load(directory/"complete.json")
    protocol = load(RUN/"protocol.json")
    require(sha(path) == seal["predictions_sha256"] and
            sha(RUN/"queries.jsonl") == seal["questions_sha256"] == protocol["questions_sha256"]
            and sha(RUN/"cohort.jsonl") == protocol["cohort_sha256"], "Runner seals disagree")
    setup = load(directory/"setup.json")
    before = [s["identity"] for s in load(OLD/"kev27/setup.json")["shards"]]
    settings = ("model","base","revision","base_revision","release_files","base_digests",
                "precision","head_dtype","merged","temperature","attention","fused","cuda_graphs",
                "native_sources","peft","torch","transformers","placement")
    require(setup["runner_sha256"] == protocol["source_hashes"]["runner"] and
            all(any(all(i["identity"][k] == hist[k] for k in settings) for hist in before)
                for i in setup["shards"]), "Incompatible release, runtime or runner")
    fresh = predictions(path, "Kev-27B")
    require(len(fresh) == 38 == seal["rows"], "Incomplete 27B job")
    anchors, paired, hits = [], [], Counter()
    for item in records:
        r = item.copy()
        qid, gold = r["qid"], r["gold"]
        full, short = tuple(json.loads(r["full_order"])), tuple(json.loads(r["short_order"]))
        r.update(c27=None, c27_source="unmeasured", replay_a27=None, replay_b27=None,
                 newly_forwarded=False, harm4=r["strict4"] and r["c4"] != gold, harm27=False)
        if r["strict27"]:
            for menu, name in [(full,"full"),(short,"short")]:
                new = fresh[qid, menu]
                reference = four[qid, menu]
                require(new["input_ids_sha256"] == reference["input_ids_sha256"] and
                        new["tokens"] == reference["tokens"], f"Input hash differs on {qid} {name}")
                hits["input_hashes"] += 1
                if (qid, menu) in old:
                    original = old[qid, menu]
                    require(original["input_ids_sha256"] == new["input_ids_sha256"] and
                            original["tokens"] == new["tokens"], "Historical encoding mismatch")
                    anchors.append(dict(qid=qid, menu=name, historic=original["prediction"],
                                        new=new["prediction"], logits_exact=new["logits"] == original["logits"],
                                        max_abs_diff=max(abs(a-b) for a,b in zip(original["logits"],new["logits"],strict=True))))
            base, rescored = fresh[qid, full], fresh[qid, short]
            scores = dict(zip(full, base["logits"], strict=True))
            r.update(replay_a27=base["prediction"], replay_b27=max(short, key=scores.get),
                     c27=rescored["prediction"], newly_forwarded=True,
                     c27_source="replayed_historical_short" if (qid, short) in old else "new_short")
        elif (qid, short) in old:
            r.update(c27=old[qid, short]["prediction"], c27_source="historical_native")
        elif len(short) == 1:
            r.update(c27=short[0], c27_source="forced_singleton_no_model_call")
        r["harm27"] = r["a27"] == gold and r["gold_retained"] and r["c27"] not in (None, gold)
        paired.append(r)
    require(Counter(r["menu"] for r in anchors) == {"full":19,"short":5}, "Missing native anchors")
    require(all(r["historic"] == r["new"] for r in anchors), "An original or cached winner changed")
    strict = [r for r in paired if r["strict27"]]
    require(all(r["a27"] == r["replay_a27"] == r["b27"] == r["replay_b27"] == r["gold"] for r in strict),
            "An A/B winner changed during native replay")
    inclusive = [r for r in paired if r["a27"] == r["gold"] and r["gold_retained"]]
    require(all(r["c27"] is not None for r in inclusive), "Unobserved eligible 27B outcome")
    strict4 = [r for r in paired if r["strict4"]]
    common = [r for r in strict if r["strict4"]]
    summary = dict(
        population=134, groups=len({r["group"] for r in paired}), gold_covered=sum(r["gold_retained"] for r in paired),
        full_a_correct=sum(r["a27"] == r["gold"] for r in paired),
        masked_b_correct=sum(r["b27"] == r["gold"] for r in paired),
        ab_gains=sum(r["a27"] != r["gold"] == r["b27"] for r in paired),
        ab_losses=sum(r["a27"] == r["gold"] != r["b27"] for r in paired),
        strictly_reduced_k2plus_27=risk(strict,"harm27"),
        k2plus_including_full_27=risk([r for r in inclusive if r["k"] >= 2],"harm27"),
        all_k_including_forced_27=risk(inclusive,"harm27"),
        strictly_reduced_k2plus_4=risk(strict4,"harm4"),
        common_eligible_4=risk(common,"harm4"), common_eligible_27=risk(common,"harm27"),
        common_eligible_ids=[r["qid"] for r in common],
        available_c_sources=dict(Counter(r["c27_source"] for r in paired)),
        strict_c_sources=dict(Counter(r["c27_source"] for r in strict)),
        harms_by_prior_availability={name:dict(n=len(block),harmed=sum(r["harm27"] for r in block))
                                     for name,block in (("previously_available", [r for r in strict if r["historical_27b_exact_shortlist"]]),
                                                        ("newly_completed", [r for r in strict if not r["historical_27b_exact_shortlist"]]))},
        missing_unconditional_c=sum(r["c27"] is None for r in paired),
        full_population_c_accuracy=None,
        interpretation="C was completed only for all strictly eligible trajectories. Full-panel C accuracy and unconditional 4B/27B contrasts cannot be estimated from this job.")
    write_csv(OUT/"paired.csv", paired)
    write_csv(OUT/"strict19.csv", strict)
    write_csv(OUT/"native_anchors.csv", anchors)
    save(OUT/"examples.json",cases(strict, fresh))
    save(OUT/"summary.json",summary)
    save(OUT/"audit.json", dict(paired_records=len(paired), verified_query_encodings=hits["input_hashes"],
                                historical_native_anchors=len(anchors),
                                anchors_matching_all_logits=sum(r["logits_exact"] for r in anchors),
                                maximum_anchor_logit_difference=max(r["max_abs_diff"] for r in anchors),
                                draws=10000, seed=20261210, protocol_sha256=sha(RUN/"protocol.json"),
                                native_sha256=sha(path), all_ab_sha256=sha(OUT/"all134_ab.csv"),
                                paired_sha256=sha(OUT/"paired.csv")))
    print(json.dumps(summary,ensure_ascii=False))


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--freeze-only",action="store_true")
    args = cli.parse_args()
    records, old, four, questions = rebuild()
    save_ab(records, questions)
    if not args.freeze_only:
        finish(records, old, four)


if __name__ == "__main__":
    main()
