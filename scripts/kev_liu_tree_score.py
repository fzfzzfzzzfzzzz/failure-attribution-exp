"""Validate and compare frozen, precision-matched Kev runs on the previous 300 MCQs."""
import hashlib
import json
from collections import Counter
from itertools import combinations
from pathlib import Path

from guy_amit_mcq_score import ARMS, DATA, PRIOR, evaluate, rows, summarize, winners


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/kev_liu_tree_mcq"
MODELS = ("native_fp32", "tree_fp32")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def summarize_model(selected):
    stats = summarize(selected)
    for key in ("initially_correct_on_both_models", "prior_bad_trials",
                "prior_bad_trials_eligible", "prior_bad_trials_again_harmful"):
        del stats[key]
    changes = Counter()
    for row in selected:
        gold = row["gold"]
        for drop, final in row["post_delete"].items():
            if drop == gold or len(row["initial"]) != 1:
                continue
            if row["initial"] != [gold] and final == [gold]:
                condition = "removed_original_winner" if drop == row["initial"][0] else "kept_original_winner"
                changes[condition] += 1
    stats["wrong_to_correct_after_wrong_option_removed"] = dict(changes)
    stats["questions_with_any_reorder_change"] = sum(r["reorder_changes"] > 0 for r in selected)
    stats["standard_reorders"] = sum(r["standard_reorders"] for r in selected)
    stats["standard_reorder_changes"] = sum(r["standard_reorder_changes"] for r in selected)
    if "drop_unique_longest" in selected[0]:
        geometry = {}
        for name in ("same_decision_position", "earlier_decision_position"):
            trials = [(r, drop) for r in selected if r["correct"] for drop in r["post_delete"]
                      if drop != r["gold"] and (drop == r["drop_unique_longest"]) == (name == "earlier_decision_position")]
            geometry[name] = dict(eligible=len(trials), harmful=sum(drop in r["harmful"] for r,drop in trials))
        stats["by_decision_position_after_deletion"] = geometry
    return stats


def compare_pairs(pairs):
    shared_correct = [(a,b) for a,b in pairs if a["correct"] and b["correct"]]
    deletion_changes = Counter()
    for a,b in shared_correct:
        assert a["eligible"] == b["eligible"] and a["gold"] == b["gold"]
        for k in a["post_delete"]:
            if k == a["gold"]:
                continue
            deletion_changes[(k in a["harmful"], k in b["harmful"])] += 1
    return dict(n=len(pairs), both_initial_correct=len(shared_correct),
                native_only_correct=sum(a["correct"] and not b["correct"] for a,b in pairs),
                tree_only_correct=sum(b["correct"] and not a["correct"] for a,b in pairs),
                matched_deletions=sum(deletion_changes.values()),
                native_harmed_questions=sum(bool(a["harmful"]) for a,b in shared_correct),
                tree_harmed_questions=sum(bool(b["harmful"]) for a,b in shared_correct),
                only_native_harm=deletion_changes[True,False], only_tree_harm=deletion_changes[False,True],
                both_harm=deletion_changes[True,True], neither_harm=deletion_changes[False,False])


def old_group(selected, model):
    originally_right = [r for r in selected if r[model]["correct"]]
    eligible_old = sum(len(r["old_harmful_drops"]) for r in originally_right)
    repeated = sum(k in r[model]["harmful"] for r in originally_right for k in r["old_harmful_drops"])
    same_rival = sum(r[model]["post_delete"][k] == [wrong] for r in originally_right
                     for k, wrong in r["old_harmful_drops"].items())
    return dict(n=len(selected), initially_correct=len(originally_right),
                original_17_eligible=eligible_old, original_17_repeated=repeated,
                original_17_same_rival=same_rival,
                harmed_questions_all_deletions=sum(bool(r[model]["harmful"]) for r in originally_right),
                harmful_all_deletions=sum(len(r[model]["harmful"]) for r in originally_right),
                eligible_all_deletions=sum(r[model]["eligible"] for r in originally_right))


def write_record(report, detail):
    arms = {"stem_only":"仅题干", "full_options_in_state":"题干附原始选项表"}
    models = {"native_fp32":"原版 Kev", "tree_fp32":"树形 Kev"}
    lines = [
        "# Kev-4B 冻结权重的树形推理实验",
        "",
        "对同一个公开 Kev-4B 检查点分别运行原始前向计算和参照 Liu 等人设计的树形前向计算。"
        "两个版本均使用 FP32，关闭 TF32，保留原始打分头。每个数据集使用上一轮固定的 100 道验证题。",
        "",
        "两种输入中的候选表都带原始标签和候选文字。每次只改这张表，题干、指令和保留选项的标签及文字均固定。"
        "第二种输入还在共享正文里固定保留最初的完整选项表。每次删除都从完整候选集开始。",
        "",
        "## 全样本结果",
        "",
        "| 正文 | 数据集 | 模型 | 初答正确 / 题数 | 常规换序改选 / 次数 | 全部换序改选 / 次数 | 删错项后改错的题数 | 改错次数 / 初答正确题的错项删除次数 |",
        "|---|---|---|---:|---:|---:|---:|---:|",
    ]
    for arm, display in arms.items():
        for dataset in ("all", "ARC-Challenge", "CommonsenseQA", "OpenBookQA"):
            group = report[arm][dataset]
            for model, name in models.items():
                r = group[model]
                lines.append(f"| {display} | {'合计' if dataset=='all' else dataset} | {name} | "
                             f"{r['initial_correct']}/{r['n']} | {r['standard_reorder_changes']}/{r['standard_reorders']} | "
                             f"{r['top_changes_after_reorder']}/{r['reordered_menus']} | {r['harmed_questions']} | "
                             f"{r['harmful_deletions']}/{r['eligible_deletions']} |")
    lines += [
        "",
        "常规换序包括将各非末位选项移至末尾，以及整体逆序，重复排列只计一次。仅题干组对上次出现有害删除的 13 题另做全排列。"
        "换序改选按答案身份判断。删错项改错只计原本唯一选中标准答案、删去一个其他选项之后唯一选中了错误答案的试验。",
        "",
        "## 两版初答均正确的同题比较",
        "",
        "| 正文 | 共同答对 | 同一批错项删除 | 仅原版改错 | 仅树形版改错 | 两版均改错 | 两版均未改错 |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for arm, name in arms.items():
        p = report[arm]["all"]["paired"]
        lines.append(f"| {name} | {p['both_initial_correct']} | {p['matched_deletions']} | "
                     f"{p['only_native_harm']} | {p['only_tree_harm']} | {p['both_harm']} | {p['neither_harm']} |")
    lines += ["", "树形版的决策标记放在最长保留分支之后。删去唯一最长项才会让它的位置提前。", ""]
    for arm, name in arms.items():
        g = report[arm]["all"]["tree_fp32"]["by_decision_position_after_deletion"]
        same, earlier = g["same_decision_position"], g["earlier_decision_position"]
        lines.append(f"- {name}中，决策位置保持原位时有 {same['harmful']}/{same['eligible']} 次删错项后改错，"
                     f"位置提前时有 {earlier['harmful']}/{earlier['eligible']} 次。")
    lines += ["", "## 上次 BF16 实验的 13 道题与 17 次有害删除", ""]
    for model, name in models.items():
        r = report["stem_only"]["previous_13"][model]
        lines.append(f"- {name} 在完整菜单下答对 {r['initially_correct']}/13 题。原来的 17 次删除中，"
                     f"{r['original_17_eligible']} 次符合该版初答正确的前提，其中 {r['original_17_repeated']} 次再次改错。")
    affected = [r["stem_only"] for r in detail if r["stem_only"]["native_fp32"]["harmful"]]
    retained = [r for r in affected if r["tree_fp32"]["correct"]]
    protected = sum(len(set(r["native_fp32"]["harmful"])-set(r["tree_fp32"]["harmful"])) for r in retained)
    lines += ["", f"本次 FP32 原版复现有害删除的 {len(affected)} 题中，树形版在完整菜单下答对 {len(retained)} 题，"
                   f"保住了这些题上原来会改错的 {protected} 次删除。其余 {len(affected)-len(retained)} 题在树形版完整菜单下已答错。"]
    lines += ["", "| 数据集 | 原题号 | 标准答案 | 原版初答 | 树形版初答 | 历史有害删项 → 本次原版 / 树形版答案 |",
              "|---|---|---|---|---|---|"]
    for r in detail:
        a, b = (r["stem_only"][m] for m in MODELS)
        trials = "，".join(f"删 {k} → {'/'.join(a['post_delete'][k])} / {'/'.join(b['post_delete'][k])}"
                          for k in r["old_harmful_drops"])
        lines.append(f"| {r['dataset']} | {r['id']} | {r['gold']} | {'/'.join(a['initial'])} | "
                     f"{'/'.join(b['initial'])} | {trials} |")
    lines += ["", "## 删去错项后，幸存选项之间的排名有没有变化", "",
              "对两种正文分别遍历 300 题，逐个删除错误选项，逐对比较幸存选项的原始分数。下表列出树形版出现的全部严格逆转。", "",
              "| 正文 | 原题号 | 删除项 | 比较项 | 删前分差 | 删后分差 | 删前 → 删后首选 |",
              "|---|---|---|---|---:|---:|---|"]
    for r in report["tree_pair_reversals_after_wrong_option_deletion"]:
        lines.append(f"| {arms[r['arm']]} | {r['id']} | {r['drop']} | {r['left']} 减 {r['right']} | "
                     f"{r['gap_before']:+.6f} | {r['gap_after']:+.6f} | "
                     f"{'/'.join(r['winner_before'])} → {'/'.join(r['winner_after'])} |")
    lines += [
        "",
        "## 结构与复核",
        "",
        "各候选从同一位置开始，各自只读共享前缀和自己。最终决策标记位于最长保留分支的下一位置。"
        "在 8 层全注意力中，它能看见全部保留分支。在 24 层 Gated DeltaNet 中，用同一决策输入分别读取各分支的卷积与递归状态，"
        "在该层做残差连接前对输出取平均。这一步是对 Kev 混合骨干的适配。"
        "换序保持候选集合，删项会改变决策标记可读的证据，也可能改变它的位置。"
        "参见 [Liu 等人附录 E](https://arxiv.org/html/2611.31174v1#A5)。",
        "",
        f"用以前保存的 22 个 FP32 删除案例复核原版输出，完整和删项菜单原始分数的最大绝对差为 {report['max_anchor_logit_delta']:.3g}。"
        "另用真实题上的独立逐层实现检查单分支与原版的一致性、换序以及删项，并与缓存实现和重新编码逐项比较。",
        "",
        "[树形实现](../../scripts/kev_liu_tree.py) · [运行脚本](../../scripts/kev_liu_tree_run.py) · "
        "[逐层复核](uncached_parity.json) · [指标和配对分解](summary.json) · [历史 13 题逐题记录](previous_13.jsonl)",
        "",
        "[原版原始分数](native_fp32/predictions.jsonl) · [树形原始分数](tree_fp32/predictions.jsonl) · "
        "[原版运行信息](native_fp32/inference_manifest.json) · [树形运行信息](tree_fp32/inference_manifest.json)",
    ]
    (OUT/"实验记录.md").write_text("\n".join(lines)+"\n", encoding="utf-8")


def main():
    assert sha(DATA) == "35593dcd32c5ad7d9aee33f478e6f7123b87c2f8cbf267fd648380e567256dda"
    assert sha(PRIOR) == "e9a3d35013c7d183d87ac7fa7ba2a5eaf696180644f0d1e97f91ca192d3b575c"
    inputs = {(r["dataset"],r["id"]):r for r in rows(DATA)}
    baseline = {(r["dataset"],r["id"],r["arm"]):r for r in rows(PRIOR)}
    old = {k[:2]:v for k,v in baseline.items() if k[2] == "stem_only" and v["events"]}
    assert len(inputs) == 300 and len(old) == 13
    assert sum(len(v["events"]) for v in old.values()) == 17
    scores, protocols, evidence = {}, {}, {}
    tree_reversals = []
    forward_check = json.loads((OUT/"uncached_parity.json").read_text(encoding="utf-8"))
    optimized_sha = sha(ROOT/"scripts/kev_liu_tree.py")
    assert forward_check["optimization_source_sha256"] == optimized_sha and len(forward_check["cases"]) == 3
    assert forward_check["sample_sha256"] == sha(DATA)
    previous_fp32 = json.loads((ROOT/"results/kev_mcq_deletion/fp32_replay.json").read_text(encoding="utf-8"))
    anchors = {}
    for event in previous_fp32["events"]:
        key = event["dataset"], event["id"], event["arm"]
        anchors.setdefault(key, []).append(event)
    replay_errors = []
    for model in MODELS:
        path = OUT/model/"predictions.jsonl"
        manifest = json.loads((OUT/model/"inference_manifest.json").read_text(encoding="utf-8"))
        assert manifest["predictions_sha256"] == sha(path) and manifest["inputs_sha256"] == sha(DATA)
        assert manifest["variant"] == model and manifest["revision"] == previous_fp32["model_revision"]
        if model == "tree_fp32":
            assert manifest["source"]["kev_liu_tree.py"] == optimized_sha
        assert all(m["dtype"] == "float32" and m["tf32"] is False for m in manifest["shards"])
        evidence[model] = dict(predictions_sha256=sha(path), manifest_sha256=sha(path.with_name("inference_manifest.json")))
        for row in rows(path):
            key = row["dataset"], row["id"], row["arm"]
            if model == "native_fp32":
                for event in anchors.get(key, []):
                    errors = [abs(row["full"]["logits"][k]-v) for k,v in event["full"]["logits"].items()]
                    errors.extend(abs(row["deleted"][event["removed"]]["logits"][k]-v)
                                  for k,v in event["reduced"]["logits"].items())
                    replay_errors.append(max(errors))
            assert key in baseline and (model,key) not in scores
            assert row["labels"] == [c["label"] for c in inputs[key[:2]]["choices"]]
            tests = [tuple(o["order"]) for o in row["reordered"]]
            protocol = (row["state_sha256"], sorted(tests), sorted(row["deleted"]), row["full"]["n_tokens"])
            if key in protocols:
                assert protocols[key] == protocol
            protocols[key] = protocol
            scores[model,key] = evaluate(row,inputs[key[:2]],baseline[key])
            labels = row["labels"]
            common_orders = {tuple([k for k in labels if k != moved]+[moved]) for moved in labels[:-1]}
            common_orders.add(tuple(reversed(labels)))
            shared = [s for s in row["reordered"] if tuple(s["order"]) in common_orders]
            assert len(shared) == len(common_orders)
            initial = set(scores[model,key]["initial"])
            scores[model,key]["standard_reorders"] = len(shared)
            scores[model,key]["standard_reorder_changes"] = sum(set(winners(s["logits"])) != initial for s in shared)
            if model == "tree_fp32":
                lengths = {k:row["full"]["n_tokens"]-v["n_tokens"] for k,v in row["deleted"].items()}
                longest = winners(lengths)
                scores[model,key]["drop_unique_longest"] = longest[0] if len(longest) == 1 else None
                full = row["full"]["logits"]
                for drop, deletion in row["deleted"].items():
                    if drop == row["answerKey"]:
                        continue
                    after = deletion["logits"]
                    for left, right in combinations(after, 2):
                        before_gap = full[left] - full[right]
                        after_gap = after[left] - after[right]
                        if before_gap * after_gap < 0:
                            tree_reversals.append(dict(dataset=key[0], id=key[1], arm=key[2],
                                gold=row["answerKey"], drop=drop, left=left, right=right,
                                gap_before=before_gap, gap_after=after_gap, winner_before=winners(full), winner_after=winners(after)))
    assert len(scores) == 1200 and set(protocols) == set(baseline)
    assert len(replay_errors) == 22 and max(replay_errors) < 0.001, replay_errors
    report = dict(input_sha256=sha(DATA), prior_bf16_sha256=sha(PRIOR), evidence=evidence,
                  tree_pair_reversals_after_wrong_option_deletion=tree_reversals,
                  independent_forward_check_sha256=sha(OUT/"uncached_parity.json"),
                  native_fp32_anchor_replays=len(replay_errors), max_anchor_logit_delta=max(replay_errors))
    detail = []
    for (d,i),ref in old.items():
        record = dict(dataset=d, id=i, gold=ref["gold"], choices=inputs[d,i]["choices"],
                      question=inputs[d,i]["question"], old_harmful_drops={e["removed"]:e["rival"] for e in ref["events"]})
        for arm in ARMS:
            record[arm] = {m:scores[m,(d,i,arm)] for m in MODELS}
        detail.append(record)
    for arm in ARMS:
        results = {}
        for d in ["all",*sorted({k[0] for k in inputs})]:
            keys = [(ds,i,arm) for ds,i in inputs if d in ("all",ds)]
            results[d] = {m:summarize_model([scores[m,k] for k in keys]) for m in MODELS}
            results[d]["paired"] = compare_pairs([(scores[MODELS[0],k],scores[MODELS[1],k]) for k in keys])
        subset = [dict(old_harmful_drops=r["old_harmful_drops"], **r[arm]) for r in detail]
        results["previous_13"] = {m:old_group(subset,m) for m in MODELS}
        report[arm] = results
    (OUT/"summary.json").write_text(json.dumps(report,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    (OUT/"previous_13.jsonl").write_text("".join(json.dumps(r,ensure_ascii=False)+"\n" for r in detail),encoding="utf-8")
    write_record(report, detail)
    print(json.dumps({a:[report[a]["all"]["paired"],report[a]["previous_13"]] for a in ARMS},ensure_ascii=False))


if __name__ == "__main__":
    main()
