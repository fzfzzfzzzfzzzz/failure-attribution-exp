"""Paired, seed-aware accuracy and case analysis of the two candidate-reader development panels."""
from collections import Counter, defaultdict
import csv
import io
import json

import numpy as np

from system_one_partial_prefix_score import ROOT, frozen, json_bytes, key, rows, sha
from system_one_partial_prefix_position_score import bootstrap_indices, N_BOOT, SEED


BASE = ROOT / "results/system_one_candidate_reader_20261203"
ONLINE = BASE / "online"
PROTOCOL = ROOT / "configs/system_one_candidate_reader_20261203.json"
SEEDS = (101, 211, 307)
ARMS = ("native", "decision", "candidate")
PAIRS = (("decision", "native"), ("candidate", "native"), ("candidate", "decision"))
PANEL_N = {"primary": 48, "archive": 20}


def source_ref(path, n):
    return f"{path.relative_to(ROOT).as_posix()}:{n}"


def as_json(obj):
    return json.dumps(obj, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def flat_csv(records, fields=None):
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=fields or list(records[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(records)
    return stream.getvalue().encode()


def index_inputs(path):
    source = rows(path)
    index = {key(r): (r, i) for i,r in enumerate(source, 1)}
    assert len(index) == len(source)
    return index


def score_row(r, order, gold):
    assert r["order"] == order and len(set(order)) == len(order) and set(r["logits"]) == set(order)
    assert gold and set(gold) <= set(order)
    z = np.array([r["logits"][c] for c in order])
    assert np.isfinite(z).all()
    logp = z - np.logaddexp.reduce(z)
    pred = order[z.argmax()]
    assert pred == r["prediction"]
    lp = float(np.logaddexp.reduce([logp[order.index(c)] for c in gold]))
    return dict(prediction=pred, correct=int(pred in gold), gold_logp=lp,
                gold_probability=float(np.exp(lp)), logits=r["logits"])


def attention_stats(r):
    # Head-averaged query TV and head-wise TV answer different descriptive questions.
    a = np.asarray(r["attention"], dtype=float)
    assert a.ndim == 3 and np.isfinite(a).all() and a.min() >= 0
    n_head, n_query, n_slots = a.shape
    assert n_head == 4 and n_query == (len(r["order"]) if r["branch"] == "candidate" else 1)
    assert n_slots > 0 and np.allclose(a.sum(axis=-1), 1, rtol=0, atol=0.005)
    mean = a.mean(axis=0)
    if r.get("attention_mean_heads") is not None:
        assert np.allclose(mean, np.asarray(r["attention_mean_heads"]), rtol=0, atol=0.005)
    # Normalize any finite-precision mass error before calculating TV.
    a = a / a.sum(axis=-1, keepdims=True)
    pooled = a.mean(axis=0)
    if n_query == 1:
        return dict(n_head=n_head, n_slots=n_slots, n_queries=n_query)
    left, right = np.triu_indices(n_query, 1)
    tv = np.abs(pooled[left] - pooled[right]).sum(axis=-1)/2
    head_tv = np.abs(a[:, left] - a[:, right]).sum(axis=-1)/2
    different = np.argmax(pooled[left], axis=-1) != np.argmax(pooled[right], axis=-1)
    return dict(n_head=n_head, n_slots=n_slots, n_queries=n_query, n_candidate_pairs=len(tv),
                mean_pair_tv=float(tv.mean()), max_pair_tv=float(tv.max()), mean_headwise_pair_tv=float(head_tv.mean()),
                different_top_slot_pairs=int(different.sum()), fraction_pairs_different_top_slot=float(different.mean()))


def collect():
    predictions = ONLINE / "predictions.jsonl"
    marker = ONLINE / "predictions_complete.json"
    complete = json.loads(marker.read_bytes())
    digest = sha(predictions)
    assert complete["predictions_sha256"] == digest 
    assert complete["rows"] == 476 and complete["n_questions"] == complete["backbone_forwards"] == 68
    manifest_file = BASE / "data/manifest.json"
    manifest = json.loads(manifest_file.read_bytes())
    protocol = json.loads(PROTOCOL.read_bytes())
    assert protocol["train"]["seeds"] == list(SEEDS)
    groups = defaultdict(dict)
    for ln,r in enumerate(rows(predictions), 1):
        d = groups[(r["panel"], *key(r))]
        slot = (r["branch"], r["seed"])
        assert slot not in d
        d[slot] = (r, ln)
    paths = [predictions, marker, manifest_file, PROTOCOL]
    scored = []
    expected = {("native", None), *((b,s) for b in ("shared","candidate") for s in SEEDS)}
    for panel, n in PANEL_N.items():
        panel_file = BASE / f"data/dev_{panel}.jsonl"
        label_file = BASE / f"data/labels/dev_{panel}.jsonl"
        part = manifest["parts"][f"dev_{panel}"]
        assert part["public_sha"] == sha(panel_file) and part["labels_sha"] == sha(label_file)
        public, labels = index_inputs(panel_file), index_inputs(label_file)
        paths.extend((panel_file, label_file))
        assert all(r["split"] == f"dev_{panel}" for r, _ in public.values())
        assert len(public) == part["n"] == n and public.keys() == labels.keys()
        assert Counter(k[0] for k in public) == part["counts"]
        for k in sorted(public):
            raw = groups.pop((panel,*k))
            question, question_line = public[k]
            label, label_line = labels[k]
            order = [c["id"] for c in question["candidates"]]
            assert raw.keys() == expected
            q = dict(panel=panel, dataset=k[0], stratum=k[0], qid=k[1], gold=label["gold"],
                     evidence=question["evidence"], instruction=question["instruction"],
                     candidates=question["candidates"], question_source=source_ref(panel_file, question_line),
                     label_source=source_ref(label_file, label_line), arms={})
            base = raw["native",None][0]
            native = base["logits"]
            for (b, seed), (r, ln) in raw.items():
                assert r["native_logits"] == native
                for field in ("ids_sha256","tokens","layers","candidate_positions","memory_positions","evidence_spans"):
                    assert r[field] == base[field]
                arm = score_row(r, order, q["gold"])
                arm["source"] = source_ref(predictions, ln)
                if b != "native":
                    arm["attention"] = attention_stats(r)
                    assert arm["attention"]["n_slots"] == len(base["memory_positions"])
                    assert set(r["fusion_residual"]) == set(order)
                    expected_z = np.array([native[c] for c in order], dtype=np.float32)
                    expected_z += np.array([r["fusion_residual"][c] for c in order], dtype=np.float32)
                    assert np.array_equal(expected_z, [r["logits"][c] for c in order])
                name = "decision" if b == "shared" else b
                q["arms"][name if seed is None else f"{name}_{seed}"] = arm
            scored.append(q)
    assert not groups and len(scored) == sum(PANEL_N.values())
    assert len({key(q) for q in scored}) == len(scored)
    return scored, {f.relative_to(ROOT).as_posix():sha(f) for f in paths}


def resolve(q, name, seed):
    return q["arms"][name if name == "native" else f"{name}_{seed}"]


def mean_ci(values, draw):
    v = np.asarray(values, dtype=float)
    low, high = np.quantile(v[draw].mean(axis=1), [0.025,0.975])
    return float(v.mean()), float(low), float(high)


def add_stats(row, metric, values, draw):
    row[metric], row[metric+"_lo"], row[metric+"_hi"] = mean_ci(values, draw)


def change(left, right):
    if left["prediction"] == right["prediction"]:
        return "unchanged"
    if left["correct"] and not right["correct"]:
        return "fix"
    if right["correct"] and not left["correct"]:
        return "harm"
    return "correct_to_other_correct" if left["correct"] else "wrong_to_other_wrong"


def score_scope(data, panel, scope):
    draw = bootstrap_indices(data)
    standalone, paired = [], []
    for seedset in (*[(s,) for s in SEEDS], SEEDS):
        tag = str(seedset[0]) if len(seedset)==1 else "within_item_seed_mean"
        meta = dict(panel=panel, scope=scope, seed=tag, n_questions=len(data))
        for name in ARMS:
            if name == "native" and len(seedset)==1:
                continue
            row = dict(**meta, arm=name)
            values = [[resolve(q,name,s) for s in seedset] for q in data]
            correct = [np.mean([v["correct"] for v in qs]) for qs in values]
            row["correct_questions_or_seed_mean"] = float(np.sum(correct))
            add_stats(row, "accuracy", correct, draw)
            add_stats(row, "gold_logp", [np.mean([v["gold_logp"] for v in qs]) for qs in values], draw)
            standalone.append(row)
        for left, right in PAIRS:
            row = dict(**meta, left=left, right=right)
            grouped = [[(resolve(q,left,s),resolve(q,right,s)) for s in seedset] for q in data]
            n = len(seedset)
            transitions = [change(a,b) for item in grouped for a,b in item]
            c = Counter(transitions)
            row["mean_n_flips"] = (len(transitions)-c["unchanged"])/n
            row["mean_n_fix"] = c["fix"]/n
            row["mean_n_fix_eligible"] = sum(1-b["correct"] for item in grouped for _,b in item)/n
            row["mean_n_harm"] = c["harm"]/n
            row["mean_n_harm_eligible"] = len(data)-row["mean_n_fix_eligible"]
            row["mean_n_wrong_to_other_wrong"] = c["wrong_to_other_wrong"]/n
            row["mean_n_correct_to_other_correct"] = c["correct_to_other_correct"]/n
            row["fix_rate"] = row["mean_n_fix"]/row["mean_n_fix_eligible"] if row["mean_n_fix_eligible"] else None
            row["harm_rate"] = row["mean_n_harm"]/row["mean_n_harm_eligible"] if row["mean_n_harm_eligible"] else None
            for field, metric in (("correct","accuracy_delta"),("gold_logp","gold_logp_delta")):
                add_stats(row, metric, [np.mean([a[field]-b[field] for a,b in item]) for item in grouped], draw)
            assert abs(row["accuracy_delta"]*len(data)-row["mean_n_fix"]+row["mean_n_harm"]) < 1e-9
            paired.append(row)
    return standalone, paired


def case_records(data):
    """Every item and comparison, plus every non-identical prediction as a traceable CSV row."""
    stability, transitions = [], []
    for q in data:
        for left,right in PAIRS:
            tally = Counter()
            changed_pairs = Counter()
            before, after = [], []
            for seed in SEEDS:
                a,b = resolve(q,left,seed),resolve(q,right,seed)
                kind = change(a,b)
                tally[kind] += 1
                before.append(b["prediction"])
                after.append(a["prediction"])
                if kind != "unchanged":
                    changed_pairs[b["prediction"], a["prediction"]] += 1
                    transitions.append(dict(panel=q["panel"],dataset=q["dataset"],qid=q["qid"],
                        left=left,right=right,seed=seed,change=kind,gold=as_json(q["gold"]),
                        before=b["prediction"],after=a["prediction"],gold_logp_before=b["gold_logp"],
                        gold_logp_after=a["gold_logp"],gold_logp_delta=a["gold_logp"]-b["gold_logp"],
                        question_source=q["question_source"],before_scores_source=b["source"],after_scores_source=a["source"]))
            stability.append(dict(panel=q["panel"],dataset=q["dataset"],qid=q["qid"],left=left,right=right,
                flip=3-tally["unchanged"],fix=tally["fix"],harm=tally["harm"],wrong_to_other_wrong=tally["wrong_to_other_wrong"],
                right_wrong=sum(not resolve(q,right,s)["correct"] for s in SEEDS),
                same_ordered_flip=max(changed_pairs.values(), default=0),before=as_json(before),after=as_json(after),
                gold=as_json(q["gold"]),question_source=q["question_source"]))
    return stability, transitions


def stable_summary(stability, panel, scope):
    sub = [r for r in stability if r["panel"]==panel and scope in ("all",r["dataset"])]
    results = []
    for left,right in PAIRS:
        records = [r for r in sub if (r["left"],r["right"])==(left,right)]
        for threshold in (2,3):
            t = dict(panel=panel,scope=scope,left=left,right=right,min_seeds=threshold,n_questions=len(records))
            for field in ("flip","fix","harm","wrong_to_other_wrong","same_ordered_flip"):
                t[field] = sum(r[field] >= threshold for r in records)
            t["fix_eligible"] = sum(r["right_wrong"] >= threshold for r in records)
            t["harm_eligible"] = sum(3-r["right_wrong"] >= threshold for r in records)
            results.append(t)
    return results


def examples(data, stability):
    lookup = {(q["panel"],q["dataset"],q["qid"]):q for q in data}
    cases = []
    for panel in PANEL_N:
        for right, kind in (("native","fix"),("native","harm"),("decision","flip")):
            pool = [r for r in stability if r["panel"]==panel and r["left"]=="candidate" and r["right"]==right
                    and r[kind]>=2]
            groups = sorted({q["dataset"] for q in data if q["panel"]==panel})
            for dataset in groups:
                chosen = sorted((r for r in pool if r["dataset"]==dataset),
                                key=lambda r:(-r[kind], -r["same_ordered_flip"], r["qid"]))[:1]
                if not chosen:
                    cases.append(dict(panel=panel,dataset=dataset,reference=right,criterion=kind,
                                      n_qualifying=0,case=None))
                    continue
                r = chosen[0]
                q = lookup[panel,dataset,r["qid"]]
                cases.append(dict(panel=panel,dataset=dataset,reference=right,criterion=kind,
                    n_qualifying=sum(v["dataset"]==dataset for v in pool),case=dict(qid=r["qid"],seed_count=r[kind],
                    gold=q["gold"],instruction=q["instruction"],evidence=q["evidence"],candidates=q["candidates"],
                    question_source=q["question_source"], arms=q["arms"])))
    return cases


def example_text(cases):
    headings = {"fix":"候选读取修正原生错答", "harm":"候选读取改错原生正答", "flip":"候选读取与决策读取的首选不同"}
    panels = {"primary":"主开发集", "archive":"历史开发集"}
    lines = ["# 逐题案例", "",
        "每项比较在每个面板、任务内各取一题。先比较出现该转移的种子数，再比较同一有序选项对重复的次数，最后按题号排列。表中三个位置依次对应种子 101、211、307。", ""]
    for kind, heading in headings.items():
        lines.extend(["## "+heading, "", "| 面板 | 数据集 | 题号 | 金标 | 对照首选 | 候选读取首选 | 符合条件的种子 | 同类题数 |",
                      "|---|---|---|---|---|---|---:|---:|"])
        section = [entry for entry in cases if entry["criterion"] == kind]
        for e in section:
            q = e["case"]
            if q is None:
                lines.append(f"| {panels[e['panel']]} | {e['dataset']} | — | — | — | — | — | 0 |")
                continue
            before = " / ".join(resolve(q,e["reference"],s)["prediction"] for s in SEEDS)
            after = " / ".join(resolve(q,"candidate",s)["prediction"] for s in SEEDS)
            lines.append(f"| {panels[e['panel']]} | {e['dataset']} | {q['qid']} | {', '.join(q['gold'])} | {before} | {after} | {q['seed_count']}/3 | {e['n_qualifying']} |")
        lines.append("")
        for e in section:
            q = e["case"]
            if q is None:
                continue
            stem = " ".join(q["evidence"].split())
            if len(stem)>400:
                stem = stem[:400]+"…"
            options = {c["id"]: " ".join(c["text"].split()) for c in q["candidates"]}
            selected = set(q["gold"]) | {resolve(q,arm,s)["prediction"] for arm in (e["reference"],"candidate") for s in SEEDS}
            choices = "；".join(f"{k}＝{v}" for k,v in options.items() if k in selected)
            lines.extend([f"- **{q['qid']}**　{stem}　{choices}。", ""])
    return ("\n".join(lines)+"\n").encode()


def main():
    data, hashes = collect()
    rows_by_arm, paired, stable, attention = [], [], [], []
    stability, transitions = case_records(data)
    for panel in PANEL_N:
        group = [q for q in data if q["panel"]==panel]
        for scope in ["all", *sorted({q["dataset"] for q in group})]:
            sample = [q for q in group if scope in ("all",q["dataset"])]
            arms, comparisons = score_scope(sample,panel,scope)
            rows_by_arm.extend(arms)
            paired.extend(comparisons)
            stable.extend(stable_summary(stability,panel,scope))
            for s in SEEDS:
                measurements = [resolve(q,"candidate",s)["attention"] for q in sample]
                attention.append(dict(panel=panel,scope=scope,seed=s,n_questions=len(sample),
                    mean_within_item_pair_tv=float(np.mean([v["mean_pair_tv"] for v in measurements])),
                    mean_within_item_headwise_pair_tv=float(np.mean([v["mean_headwise_pair_tv"] for v in measurements])),
                    mean_within_item_fraction_top_slots_differ=float(np.mean([v["fraction_pairs_different_top_slot"] for v in measurements])),
                    any_pair_changes_top_slot=sum(v["different_top_slot_pairs"]>0 for v in measurements)))
    meta = dict(development_only=True,inputs=hashes,panels=PANEL_N,
        seed_handling="No ensemble. For the mean, average three paired outcomes within the same question before bootstrapping questions.",
        bootstrap=dict(seed=SEED,repetitions=N_BOOT,unit="question",strata="dataset within panel",
                       interval="Percentile 95%; preserves each task count. Conditional on these trained seeds."),
        metrics="Natural log probability sums gold-set softmax mass. Each averaged transition count is the arithmetic mean over seeds; eligible counts use the right-hand model's initial correctness.",
        stable="Threshold counts over the same three seeds. same_ordered_flip requires the same (before,after) candidate IDs. Examples prefer more supporting seeds, more identical ordered changes, then smallest qid within task.",
        attention="Descriptive four-head memory distributions. Pairwise TV is half the L1 distance. Numeric differences in attention do not establish evidence use or causal necessity.",
        arms=[r for r in rows_by_arm if r["seed"]=="within_item_seed_mean" and r["scope"]=="all"],
        paired=[r for r in paired if r["seed"]=="within_item_seed_mean" and r["scope"]=="all"],
        stability=[r for r in stable if r["scope"]=="all"])
    dest=BASE/"analysis"
    dest.mkdir(exist_ok=True)
    frozen(dest/"scored.jsonl",b"".join(json_bytes(q) for q in data))
    frozen(dest/"arms.csv",flat_csv(rows_by_arm))
    frozen(dest/"paired.csv",flat_csv(paired))
    frozen(dest/"stability_by_question.csv",flat_csv(stability))
    frozen(dest/"stability.csv",flat_csv(stable))
    transition_fields = ["panel","dataset","qid","left","right","seed","change","gold","before","after","gold_logp_before",
                         "gold_logp_after","gold_logp_delta","question_source","before_scores_source","after_scores_source"]
    frozen(dest/"transitions.csv",flat_csv(transitions, transition_fields))
    frozen(dest/"corrections_regressions.csv",flat_csv([r for r in transitions if r["change"] in ("fix","harm")], transition_fields))
    frozen(dest/"attention.csv",flat_csv(attention))
    cases = examples(data,stability)
    frozen(dest/"cases.jsonl",b"".join(json_bytes(r) for r in cases))
    frozen(dest/"cases.md",example_text(cases))
    frozen(dest/"summary.json",(json.dumps(meta,indent=2,ensure_ascii=False,allow_nan=False)+"\n").encode())


if __name__ == "__main__":
    main()
