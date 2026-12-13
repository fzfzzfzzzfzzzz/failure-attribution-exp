"""Rebuild the 4B cross-run deletion and matched-K comparisons from archived logits."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
from statistics import mean

from external_pruning_analysis import ARMS, family_files
from kev_deletion_pilot_score import estimate as deletion_interval
from kev_pruning_panels_20261210 import RANDOM_SEED, ROOT, sha
from kev_pruning_score_20261210 import DRAWS, SEED, bootstrap, rows
from kev_recursive_full_run import complete_state


OLD = ROOT / "results/kev_original_8k_deletion"
SCALE = ROOT / "results/kev_scale_stability_20261203"
DEST = ROOT / "results/hybrid27_review_20261212/review"
SINGLE_SEED = 20261128
CASE_SPECS = {
    ("ww-algorithm_generated-0048", "s0001"): ("s0007", "s0005"),
    ("ww-algorithm_generated-0048", "s0005"): ("s0007", "s0004"),
    ("ww-handcrafted-0043", "s0016"): ("s0013", "s0014"),
}


def jsonl(path, values):
    path.write_bytes(b"".join((json.dumps(r, ensure_ascii=False, allow_nan=False) + "\n").encode()
                              for r in values))


def index(path, key):
    items = list(rows(path))
    indexed = {r[key]: r for r in items}
    assert len(indexed) == len(items), path
    return indexed


def prediction_index(path):
    scores = {}
    for r in rows(path):
        if r["dataset"] != "Who&When":
            continue
        order = tuple(r["order"])
        assert len(order) == len(set(order)) and len(order) == len(r["logits"])
        assert r["model"] == "Kev-4B" and r["physical_batch"] == 1
        assert r["prediction"] == order[r["logits"].index(max(r["logits"]))]
        key = (r["qid"], order)
        assert key not in scores, (path, key)
        scores[key] = dict(zip(order, r["logits"], strict=True))
    return scores


def winner(scores, order):
    return max(order, key=scores.__getitem__)


def margins(qid, removed, engine, full, short, gold, rival):
    return dict(qid=qid, removed=removed, engine=engine, order=list(short), gold=gold, rival=rival,
                full_gold_score=full[gold], full_rival_score=full[rival], short_gold_score=short[gold],
                short_rival_score=short[rival], full_margin=full[gold]-full[rival],
                short_margin=short[gold]-short[rival], full_winner=winner(full, full),
                mask_winner=winner(full, short), short_winner=winner(short, short))


def single_events(inputs, labels, old_scores, scale):
    events, cases, baseline_changes = [], [], []
    for qid, q in inputs.items():
        full = tuple(q["criteria"])
        gold, = labels[qid]["gold_ids"]
        old = old_scores[qid]
        current = scale[qid, full]
        old_full = old["full"]
        assert tuple(old_full) == full and set(old["deleted"]) == set(q["drop_ids"])
        new_a, old_a = winner(current, full), winner(old_full, full)
        baseline_changes.append(dict(qid=qid, gold=gold, old_a=old_a, new_a=new_a,
                                     logits_identical=old_full == current))
        for drop in full:
            if drop == gold:
                continue
            keep = tuple(s for s in full if s != drop)
            new_short = scale[qid, keep]
            entry = dict(qid=qid, group=labels[qid]["group_id"], gold=gold, dropped=drop,
                         original_order=full, order=keep, sampled_nov=drop in old["deleted"],
                         nonlast=drop != full[-1], dec_f=new_a, dec_m=winner(current, keep),
                         dec_d=winner(new_short, keep))
            if entry["sampled_nov"]:
                scores = old["deleted"][drop]
                assert tuple(scores["D"]) == keep
                entry.update(nov_f=old_a, nov_m=winner(old_full, keep), nov_d=winner(scores["D"], keep),
                             nov_tail_mask=winner(scores["T_full"], keep),
                             nov_blank_mask=winner(scores["P_blank"], keep),
                             nov_unused_mask=winner(scores["P_unused"], keep))
            events.append(entry)
            spec = CASE_SPECS.get((qid, drop))
            if spec:
                assert gold == spec[0] and entry["sampled_nov"]
                cases.extend([margins(qid, drop, "nov_segmented", old_full, scores["D"], *spec),
                              margins(qid, drop, "dec_full_sequence", current, new_short, *spec)])
    return events, cases, baseline_changes


def single_summary(data, prefix):
    groups = defaultdict(list)
    per_trace_hits = defaultdict(list)
    counts = Counter()
    harmed = set()
    any_orig_correct = set()
    for e in data:
        f, m, d = [e[f"{prefix}_{s}"] for s in ("f", "m", "d")]
        assert f == e["dropped"] or f == m
        gold = e["gold"]
        counts.update(dict(comparisons=1, original_correct=f == gold, mask_correct=m == gold,
                           deleted_correct=d == gold, forced_change=f == e["dropped"],
                           mask_to_deleted_switch=m != d, mask_to_deleted_harm=m == gold and d != gold,
                           mask_to_deleted_rescue=m != gold and d == gold,
                           mask_to_deleted_wrong_switch=m != d and gold not in (m, d),
                           original_to_deleted_harm=f == gold and d != gold,
                           original_to_deleted_rescue=f != gold and d == gold,
                           rescue_original_still_in=f != gold and d == gold and f != e["dropped"]))
        if f == gold:
            any_orig_correct.add(e["qid"])
            if d != gold:
                harmed.add(e["qid"])
        groups[e["qid"]].append((int(d == gold)-int(m == gold), int(m != d), e["group"]))
        per_trace_hits[e["qid"]].append((int(f == gold), int(m == gold), int(d == gold)))
    vectors = [(es[0][2], mean(x[0] for x in es), mean(x[1] for x in es)) for es in groups.values()]
    delta, switches = deletion_interval(vectors, 10000, SINGLE_SEED)
    original_groups = [(es[0][2], mean(x[1] for x in es), float(qid in harmed))
                       for qid, es in groups.items() if qid in any_orig_correct]
    # Each original-correct trace has one gold. Its nongold deletions keep the original winner under M.
    harm_rate, any_harm = deletion_interval(original_groups, 10000, SINGLE_SEED)
    rates = {name: mean(mean(t[i] for t in hits) for hits in per_trace_hits.values())
             for i,name in enumerate(("f","m","d"))}
    return dict(counts={k:int(v) for k,v in counts.items()}, trace_weighted_accuracy=rates,
                traces=len(groups), groups=len({v[0] for v in vectors}),
                originally_correct_traces=len(any_orig_correct), harmed_trace_count=len(harmed),
                harmed_originally_correct_traces=sorted(harmed), within_original_correct_harm_rate=harm_rate,
                fraction_originally_correct_traces_ever_harmed=any_harm,
                accuracy_delta_d_minus_m=delta, mask_to_deleted_switch_rate=switches)


def november_position(data):
    selected = [e for e in data if e["nonlast"]]
    agg = defaultdict(list)
    for e in selected:
        original = int(e["nov_d"] != e["nov_m"])
        tail = int(e["nov_d"] != e["nov_tail_mask"])
        agg[e["qid"]].append((tail - original, e["group"]))
    intervals = deletion_interval([(v[0][1], mean(x[0] for x in v), 0) for v in agg.values()],
                                 10000, SINGLE_SEED)
    return dict(nonlast=len(selected), d_vs_original_mask=sum(e["nov_d"] != e["nov_m"] for e in selected),
                d_vs_tail_mask=sum(e["nov_d"] != e["nov_tail_mask"] for e in selected),
                tail_minus_original_switch_rate=intervals[0],
                blank_vs_mask_all=sum(e["nov_blank_mask"] != e["nov_m"] for e in data),
                unused_vs_mask_all=sum(e["nov_unused_mask"] != e["nov_m"] for e in data))


def make_controls(family, qs, labels, scale, cases):
    panel_path, score_path = family_files(family)
    source, top, random = ARMS[family]
    panel = {(r["qid"], r["arm"]): r for r in rows(panel_path)}
    scores = prediction_index(score_path)
    data = []
    for qid, q in qs.items():
        full = tuple(q["criteria"])
        baseline = scores[qid, full]
        assert baseline == scale[qid, full]
        orig_winner = winner(baseline, full)
        gold, = labels[qid]["gold_ids"]
        choices = {}
        for arm in (source, top, random):
            p = panel[qid, arm]
            order = tuple(p["order"])
            assert tuple(p["original_order"]) == full and p["group"] == labels[qid]["group_id"]
            assert tuple(s for s in full if s in order) == order and order
            c = order[0] if len(order) == 1 else winner(scores[qid, order], order)
            choices[arm] = (order, winner(baseline, order), c)
        menu, b, c = choices[source]
        k = len(menu)
        ranked = sorted(full, key=baseline.__getitem__, reverse=True)
        def random_key(sid):
            return hashlib.sha256(f"{RANDOM_SEED}|{qid}|{sid}".encode()).digest()
        sampled = sorted(full, key=random_key)
        assert set(choices[top][0]) == set(ranked[:k]) and set(choices[random][0]) == set(sampled[:k])
        assert choices[top][1] == orig_winner
        if family == "hybrid" and (qid, "s0005") in CASE_SPECS:
            assert gold == "s0007"
            cases.append(margins(qid, list(s for s in full if s not in menu), "dec_hybrid",
                                 baseline, scores[qid, menu], gold, "s0004"))
        for control in (top, random):
            other_menu, other_b, other_c = choices[control]
            data.append(dict(qid=qid, group=labels[qid]["group_id"], selector=source, control=control, k=k,
                             gold=gold, full_size=len(full), a=orig_winner, source_menu=menu,
                             control_menu=other_menu, source_b=b, source_c=c, control_b=other_b,
                             control_c=other_c, identical_menu=menu == other_menu,
                             source_keeps_gold=gold in menu, control_keeps_gold=gold in other_menu,
                             source_keeps_a=orig_winner in menu, control_keeps_a=orig_winner in other_menu))
    return data


def control_summary(data, intervals):
    stats = Counter()
    for r in data:
        gold = r["gold"]
        s, t = r["source_c"] == gold, r["control_c"] == gold
        stats.update(dict(traces=1, k_one=r["k"] == 1, identical_menu=r["identical_menu"],
                          original_correct=r["a"] == gold, source_gold=r["source_keeps_gold"],
                          control_gold=r["control_keeps_gold"], source_b=r["source_b"] == gold,
                          control_b=r["control_b"] == gold, source_c=s, control_c=t,
                          both_c_correct=s and t, only_source_c=s and not t, only_control_c=t and not s,
                          neither_c_correct=not s and not t, same_final=r["source_c"] == r["control_c"],
                          source_original_harmed=r["a"] == gold and not s,
                          control_original_harmed=r["a"] == gold and not t,
                          both_original_harmed=r["a"] == gold and not (s or t),
                          source_mask_to_final_rescue=r["source_b"] != gold and s,
                          source_mask_to_final_harm=r["source_b"] == gold and not s,
                          control_mask_to_final_rescue=r["control_b"] != gold and t,
                          control_mask_to_final_harm=r["control_b"] == gold and not t))
    result = dict(counts={k:int(v) for k,v in stats.items()}, groups=len({r["group"] for r in data}))
    if intervals and data:
        estimator = bootstrap(data)
        for stage in ("b", "c"):
            vals = [int(r["source_"+stage] == r["gold"]) - int(r["control_"+stage] == r["gold"]) for r in data]
            result["source_minus_control_"+stage+"_pp"] = estimator(vals)
    return result


def partition_controls(data):
    groups = defaultdict(list)
    for r in data:
        source_gold = r["source_keeps_gold"]
        control_gold = r["control_keeps_gold"]
        groups["all"].append(r)
        groups["identical_menu" if r["identical_menu"] else "different_menu"].append(r)
        groups[{(True,True):"both_gold", (True,False):"only_source_gold", (False,True):"only_control_gold",
                (False,False):"neither_gold"}[source_gold,control_gold]].append(r)
        if source_gold and control_gold and r["a"] == r["gold"] and r["k"] >= 2:
            groups["both_gold_original_correct_k2plus"].append(r)
            if r["identical_menu"]:
                groups["both_gold_original_correct_k2plus_identical"].append(r)
            else:
                groups["both_gold_original_correct_k2plus_different"].append(r)
    return {name:control_summary(items, name in {"all","both_gold"}) for name,items in groups.items()}


def audit_evidence(inputs, labels):
    audit_path = ROOT / "results/p3_formal_v1/input_audit.jsonl"
    processed_path = ROOT / "data/processed/traces.jsonl"
    inclusion = defaultdict(Counter)
    selected = set()
    for r in rows(audit_path):
        if r["split"] == "ww_locked":
            keep = not r["truncated"]
            assert keep == (r["full_input_tokens"] <= 8192)
            inclusion[r["subset"]].update(all=1, included=int(keep))
            if keep:
                selected.add(r["trace_id"])
    assert selected == inputs.keys()
    raw_digests = {}
    turns = 0
    for trace in rows(processed_path):
        qid = trace["trace_id"]
        if qid not in selected:
            continue
        _, subset, number = qid.split("-")
        folder = {"algorithm_generated":"Algorithm-Generated", "handcrafted":"Hand-Crafted"}[subset]
        raw_path = ROOT / "vendor/who_when/Who&When" / folder / f"{int(number)}.json"
        raw = json.loads(raw_path.read_bytes())
        assert raw["question"] == trace["task_query"]
        assert [s["content"] for s in raw["history"]] == [s["content"] for s in trace["steps"]]
        assert complete_state(trace) == inputs[qid]["state"]
        assert labels[qid]["gold_ids"] == [f"s{int(raw['mistake_step'])+1:04d}"]
        assert qid not in raw_digests
        raw_digests[qid] = sha(raw_path)
        turns += len(raw["history"])
    assert raw_digests.keys() == selected
    combined = json.dumps(sorted(raw_digests.items()),separators=(",",":")).encode()
    return dict(original_rows=sum(v["all"] for v in inclusion.values()), eligible=len(selected), limits=inclusion,
                all_raw_history_contents_matched=turns, raw_gold_rows_matched=len(selected),
                evidence_definition="Original question and text of every recorded message in order. Binary attachments are not submitted to KEV.",
                sha256_of_sorted_qid_and_raw_hash_pairs=hashlib.sha256(combined).hexdigest(),
                inclusion_audit_sha256=sha(audit_path), processed_traces_sha256=sha(processed_path))


def audit_runtime():
    old_paths = sorted(OLD.glob("part_*.jsonl.manifest.json"))
    old = [json.loads(p.read_bytes()) for p in old_paths]
    new_manifest = ROOT / "results/hybrid_pruning_20261211/hybrid/kev4/setup.json"
    new = json.loads(new_manifest.read_bytes())["shards"]
    assert len(old) == 4 and new
    for a in old:
        for shard in new:
            b = shard["identity"]
            assert a["model_revision"] == b["revision"] and a["base_revision"] == b["base_revision"]
            assert all(a[key] == b[key] for key in ("torch","transformers","peft","cuda"))
            assert all(b["release_files"][name] == h for name,h in a["weights_sha256"].items())
            assert all(a["kev_sha256"][name] == h for name,h in b["native_sources"].items())
            assert a["precision"] == "BF16 backbone, FP32 pointer"
            assert b["precision"] == "bfloat16" and b["head_dtype"] == "torch.float32" and not b["merged"]
    return dict(model_revision=old[0]["model_revision"], base_revision=old[0]["base_revision"],
                release_weights_sha256=old[0]["weights_sha256"], nov_runner_sha256=old[0]["runner_sha256"],
                dec_runner_sha256=new[0]["runner_sha256"], precision=old[0]["precision"],
                forward_paths={"november":"probs_batch with separately processed state prefix and candidate branch",
                               "december":"forward_batch with a full untruncated sequence"},
                old_manifests_sha256={p.name:sha(p) for p in old_paths}, dec_setup_sha256=sha(new_manifest))


def write_readout(out, deletion, controls, evidence):
    lines = ["# KEV-4B 单删与同 K 对照复核", "",
             f"按原始轨迹核对了 {evidence['eligible']} 道题和 {evidence['all_raw_history_contents_matched']} 条消息正文。11 月用分段前向，12 月用整序列前向。每个统计均使用同一计算路径的完整名单和删后分数。",
             "", "## 删除非标注步骤", "",
             "| 运行和删法 | 实删次数 | 原本正确的删法 | M→D 改错 / 改对 / 错换错 | 原对受损轨迹 | M → D 轨迹等权正确率 | D−M 百分点［95%区间］ |",
             "|---|---:|---:|---:|---:|---:|---:|"]
    for key, name in [("nov_sampled","11月预定抽样"), ("dec_same_sampled","12月相同删法"), ("dec_exhaustive","12月穷举")]:
        r = deletion[key]
        c = r["counts"]
        value = r["accuracy_delta_d_minus_m"]
        rates = r["trace_weighted_accuracy"]
        lo,hi = value["ci95"]
        lines.append(f"| {name} | {c['comparisons']} | {c['original_correct']} | "
                     f"{c['mask_to_deleted_harm']} / {c['mask_to_deleted_rescue']} / {c['mask_to_deleted_wrong_switch']} | "
                     f"{r['harmed_trace_count']}/{r['originally_correct_traces']} | "
                     f"{rates['m']*100:.2f}% → {rates['d']*100:.2f}% | {value['estimate']*100:+.2f}［{lo*100:+.2f}，{hi*100:+.2f}］ |")
    lines.extend(["", "M 只在完整名单的原分数上屏蔽被删项，D 重新计算删后名单的分数。最后一列先在同题内对删法取平均，再按任务组重采样。",
                  "", "## 同 K 对照", "",
                  "| 名单来源 | 对照 | 同名单轨迹 | 双方都保留标注 | 共同保留时 B 正确数（来源 / 对照） | 共同保留时 C 正确数（来源 / 对照） | 全部轨迹 C 正确数（来源 / 对照） |",
                  "|---|---|---:|---:|---:|---:|---:|"])
    for family, comps in controls.items():
        for arm,stats in comps.items():
            all_counts = stats["all"]["counts"]
            both = stats["both_gold"]["counts"]
            title={"topk":"KEV 初排","random":"固定随机"}[arm]
            lines.append(f"| {family} | {title} | {all_counts['identical_menu']} | {both['traces']} | "
                         f"{both['source_b']} / {both['control_b']} | {both['source_c']} / {both['control_c']} | {all_counts['source_c']} / {all_counts['control_c']} |")
    m = controls["masprism"]["topk"]["both_gold"]["counts"]
    by_dep = controls["dependency"]["topk"]
    totals = by_dep["all"]["counts"]
    ident = by_dep["identical_menu"]["counts"]
    both = by_dep["both_gold_original_correct_k2plus"]["counts"]
    different = by_dep["both_gold_original_correct_k2plus_different"]["counts"]
    overlap = deletion["harmful_pair_overlap"]["both_count"]
    lines.extend(["", "同 K 初排保留 KEV 原始分数最高的 K 项，K 至少为 1 时必然保住原首选。固定随机对照在每题用同一个冻结种子抽取 K 项，估计区间条件于该次抽取。两项比较均控制候选数、轨迹、终判模型及呈现顺序。各名单的筛选成本仍有差异。",
                  "", f"MASPrism 与初排在共同保留标注的 {m['traces']} 条上，最终两者都对 {m['both_c_correct']} 条，仅 MASPrism 对 {m['only_source_c']} 条，仅初排对 {m['only_control_c']} 条，都错 {m['neither_c_correct']} 条。二者在屏蔽阶段已经分别答对 {m['source_b']}、{m['control_b']} 条。这个交集由两种筛选结果共同决定。",
                  "", f"依赖追查与初排有 {ident['traces']}/{totals['traces']} 条给出相同的名单。依赖名单从 B 到 C 的 {totals['source_mask_to_final_rescue']} 个改对、{totals['source_mask_to_final_harm']} 个改错中，分别有 {ident['source_mask_to_final_rescue']} 个和 {ident['source_mask_to_final_harm']} 个也使用了初排给出的相同名单。两边均保留标注、原本正确且 K 至少为 2 的 {both['traces']} 条中，两边最终选择相同的有 {both['same_final']} 条，共同改错 {both['both_original_harmed']} 条。其中 {different['traces']} 对名单不同，这些名单有 {different['both_original_harmed']} 条共同改错。",
                  "", f"在相同的 533 个单删配对中，两条计算路径共同观察到 {overlap} 个原对改错的配对。步骤编号从 1 开始。",
                  "", "逐项数据见 [单删记录](single_deletions.jsonl)、[同 K 对照](matched_k_traces.jsonl)、[几何题与车站题的原始分数和分差](case_margins.jsonl) 和 [统计摘要与输入哈希](summary.json)。"])
    (out/"readout.md").write_bytes(("\n".join(lines)+"\n").encode())


def main(out):
    inputs_path = OLD / "pilot_inputs.jsonl"
    gold_path = OLD / "pilot_labels.jsonl"
    old_path = OLD / "predictions.jsonl"
    new_path = SCALE / "kev4/predictions.jsonl"
    inputs = index(inputs_path, "id")
    labels = index(gold_path, "id")
    old = index(old_path, "id")
    scale = prediction_index(new_path)
    new_inputs = {r["qid"]:r for r in rows(SCALE/"questions.jsonl") if r["dataset"] == "Who&When"}
    new_labels = {r["qid"]:r for r in rows(SCALE/"labels.jsonl") if r["dataset"] == "Who&When"}
    assert inputs.keys() == labels.keys() == old.keys() == new_inputs.keys() == new_labels.keys()
    assert len(inputs) == 134
    evidence = audit_evidence(inputs, labels)
    runtime = audit_runtime()
    for qid, q in inputs.items():
        n = new_inputs[qid]
        assert (q["state"], q["instructions"], q["question_id"]) == (n["evidence"], n["instruction"], n["question_id"])
        assert list(q["criteria"].items()) == [(c["id"],c["text"]) for c in n["candidates"]]
        assert labels[qid]["gold_ids"] == new_labels[qid]["gold"] and labels[qid]["group_id"] == n["group"]
    events, cases, baseline = single_events(inputs, labels, old, scale)
    matched = [r for r in events if r["sampled_nov"]]
    assert len(events) == 1081 and len(matched) == 533
    harmful_by_run = {run:{(r["qid"], r["dropped"]) for r in matched
                           if r[run+"_f"] == r["gold"] and r[run+"_d"] != r["gold"]}
                      for run in ("nov","dec")}
    nov, dec = harmful_by_run["nov"], harmful_by_run["dec"]
    deletion = dict(nov_sampled=single_summary(matched,"nov"), dec_same_sampled=single_summary(matched,"dec"),
                    dec_exhaustive=single_summary(events,"dec"), nov_position=november_position(matched),
                    original_inputs_matched=len(inputs), full_logits_identical=sum(b["logits_identical"] for b in baseline),
                    original_winner_changes=[b for b in baseline if b["old_a"] != b["new_a"]],
                    harmful_pair_overlap=dict(both_count=len(nov & dec), both=sorted(nov & dec),
                                              november_only=sorted(nov - dec), december_only=sorted(dec - nov)),
                    d_matches_on_shared=sum(r["nov_d"] == r["dec_d"] for r in matched),
                    m_matches_on_shared=sum(r["nov_m"] == r["dec_m"] for r in matched))
    controls, summaries = [], {}
    for family, arms in ARMS.items():
        records = make_controls(family, inputs, labels, scale, cases)
        controls.extend(records)
        summaries[family] = {k:partition_controls([r for r in records if r["control"] == arm])
                             for k,arm in zip(("topk","random"),arms[1:])}
    assert len(controls) == 4*2*134 and len(cases) == 7
    sources = [inputs_path, gold_path, old_path, new_path, SCALE/"questions.jsonl", SCALE/"labels.jsonl",
               *(file for family in ARMS for file in family_files(family))]
    protocol = dict(deletion="F original; M output mask; D real single deletion. Same-sample excludes all gold steps and samples <=4 per trace. Exhaustive covers each nongold deletion once. Traces weighted equally before task-group resampling. Deletion intervals are fractions [0,1].",
                    matched_k="Same trace, K and reader. Top-k retains the highest full-menu KEV scores; when K>=1 its masked B is always A. Fixed random uses a deterministic SHA256 rank of eligible steps under one seed. Both sets return to original chronological order. Intervals condition on the realized menus; neither control equates candidate identity, selector cost, or label coverage unless explicitly conditioned.",
                    subgroup="both_gold conditions on output from both selection rules. both_gold_original_correct_k2plus further requires A correct and at least two surviving candidates. Conditional comparisons are descriptive; zero discordant pairs do not establish general equality.",
                    intervals="Within each method pair resample complete original task groups. Control intervals are percentage points [estimate, low, high]. Single-deletion summaries resample groups after averaging over sampled/all drops per trace.",
                    deletion_seed=SINGLE_SEED, matched_bootstrap_seed=SEED, resamples=DRAWS,
                    random_menu_seed=RANDOM_SEED, source_sha256={x.relative_to(ROOT).as_posix():sha(x) for x in sources})
    out.mkdir(parents=True, exist_ok=True)
    jsonl(out/"single_deletions.jsonl", events)
    jsonl(out/"matched_k_traces.jsonl", controls)
    jsonl(out/"case_margins.jsonl", cases)
    summary = dict(protocol=protocol, evidence=evidence, runtime=runtime, single_deletions=deletion, matched_controls=summaries,
                   output_sha256={f:sha(out/f) for f in ("single_deletions.jsonl","matched_k_traces.jsonl","case_margins.jsonl")})
    (out/"summary.json").write_bytes((json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False)+"\n").encode())
    write_readout(out, deletion, summaries, evidence)
    print(out, sha(out/"summary.json"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=DEST)
    main(parser.parse_args().out)
