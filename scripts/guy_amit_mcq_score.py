"""Validate native reorder/deletion scores and compare them to the paired Kev study."""
import hashlib
import json
import math
from itertools import permutations
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/guy_amit_mcq_deletion"
DATA = ROOT / "data/processed/kev_mcq_deletion/validation_sample.jsonl"
PRIOR = ROOT / "results/kev_mcq_deletion/scored_questions.jsonl"
ARMS = ("stem_only", "full_options_in_state")


def rows(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def winners(scores):
    highest = max(scores.values())
    return [k for k, v in scores.items() if v == highest]


def checked_scores(record, labels):
    logits = record["logits"]
    assert list(logits) == list(labels) and all(math.isfinite(v) for v in logits.values())
    return logits


def delta(base, current):
    return max(abs(v-base[k]) for k, v in current.items())


def evaluate(row, q, prior):
    labels = [c["label"] for c in q["choices"]]
    gold = q["answerKey"]
    assert row["labels"] == labels and row["answerKey"] == gold
    state = q["question"]
    if row["arm"] == "full_options_in_state":
        rendered = "\n".join(c["label"] + ": " + c["text"] for c in q["choices"])
        state += "\n\nOriginal answer choices:\n" + rendered
    assert hashlib.sha256(state.encode("utf-8")).hexdigest() == row["state_sha256"]
    assert set(row["deleted"]) == set(labels)
    full = checked_scores(row["full"], labels)
    repeat = checked_scores(row["repeat"], labels)
    initial = winners(full)
    correct = initial == [gold]
    expected_moves = {tuple([k for k in labels if k != moved] + [moved]) for moved in labels[:-1]}
    tested = set()
    move_flips, move_ties, move_max_diff = 0, 0, 0.0
    move_ops_on_wrong, move_harm_on_wrong = 0, 0
    natural_order = tuple(labels)
    for variant in row["reordered"]:
        order = tuple(variant["order"])
        assert len(set(order)) == len(labels) and set(order) == set(labels) and order not in tested
        tested.add(order)
        logits = checked_scores(variant, order)
        new = winners(logits)
        assert variant["n_tokens"] == row["full"]["n_tokens"]
        move_max_diff = max(move_max_diff, delta(full, logits))
        move_flips += set(new) != set(initial)
        move_ties += len(new) > 1
        if correct and order in expected_moves and order[-1] != gold:
            move_ops_on_wrong += 1
            move_harm_on_wrong += len(new) == 1 and new != initial
    assert expected_moves <= tested and tuple(reversed(labels)) in tested
    harm, outcomes = [], {}
    delete_ties = 0
    max_delete_diff = 0.0
    for drop in labels:
        kept = [k for k in labels if k != drop]
        logits = checked_scores(row["deleted"][drop], kept)
        assert row["deleted"][drop]["n_tokens"] < row["full"]["n_tokens"]
        new = winners(logits)
        outcomes[drop] = new
        max_delete_diff = max(max_delete_diff, delta(full, logits))
        if drop != gold and correct:
            delete_ties += len(new) != 1
            if len(new) == 1 and new != initial:
                harm.append(drop)
    prior_bad = {event["removed"]:event["rival"] for event in prior["events"]}
    tested_orders = tested | {natural_order}
    exhaustive = len(tested_orders) == math.factorial(len(labels))
    if exhaustive:
        assert tested_orders == set(permutations(labels))
    return dict(dataset=q["dataset"], id=q["id"], arm=row["arm"], gold=gold,
                initial=initial, correct=correct, repeat_same=set(winners(repeat)) == set(initial),
                repeat_max_delta=delta(full, repeat), reorder_trials=len(tested-{natural_order}),
                exhaustive_order=exhaustive, reorder_changes=move_flips, reorder_ties=move_ties,
                move_trials_on_initial_correct_wrong_option=move_ops_on_wrong,
                move_harm_on_initial_correct_wrong_option=move_harm_on_wrong,
                reorder_max_delta=move_max_diff, eligible=len(labels)-1 if correct else 0,
                harmful=harm, deletion_ties=delete_ties, deletion_max_delta=max_delete_diff,
                kev_correct=prior["correct"], kev_harmful=prior_bad, post_delete=outcomes,
                prior_cases_replayed={k:outcomes[k] for k in prior_bad})


def summarize(selected):
    assert selected
    return dict(n=len(selected), initial_correct=sum(r["correct"] for r in selected),
                initial_ties=sum(len(r["initial"])>1 for r in selected),
                eligible_deletions=sum(r["eligible"] for r in selected),
                harmed_questions=sum(bool(r["harmful"]) for r in selected),
                harmful_deletions=sum(len(r["harmful"]) for r in selected),
                deletion_ties=sum(r["deletion_ties"] for r in selected),
                reordered_menus=sum(r["reorder_trials"] for r in selected),
                top_changes_after_reorder=sum(r["reorder_changes"] for r in selected),
                reorder_top_ties=sum(r["reorder_ties"] for r in selected),
                questions_reordered_exhaustively=sum(r["exhaustive_order"] for r in selected),
                correct_wrong_option_moves=sum(r["move_trials_on_initial_correct_wrong_option"] for r in selected),
                harmed_correct_wrong_option_moves=sum(r["move_harm_on_initial_correct_wrong_option"] for r in selected),
                repeat_winner_changes=sum(not r["repeat_same"] for r in selected),
                max_repeat_logit_drift=max(r["repeat_max_delta"] for r in selected),
                max_reorder_logit_drift=max(r["reorder_max_delta"] for r in selected),
                max_delete_logit_drift=max(r["deletion_max_delta"] for r in selected),
                initially_correct_on_both_models=sum(r["correct"] and r["kev_correct"] for r in selected),
                prior_bad_trials=sum(len(r["kev_harmful"]) for r in selected),
                prior_bad_trials_eligible=sum(len(r["kev_harmful"]) for r in selected if r["correct"]),
                prior_bad_trials_again_harmful=sum(len(set(r["harmful"]) & set(r["kev_harmful"])) for r in selected))


def write_report(result, prior_detail):
    main = result["stem_only"]
    text = [
        "# Guy Amit 公开 4B 模型的换序与删项实测",
        "",
        "沿用此前 Kev 实验的 ARC-Challenge、CommonsenseQA、OpenBookQA 验证集各 100 题及其原始标签。"
        "模型为 Guy-Amit/qwen3-4b-ci-decision-4096-poc，权重版本 cb37a7c8，按作者代码 d46eb125 做 FP32 推理。"
        "原题与每个扰动保留相同题干、指令、幸存选项的原始标签和文字。普通组把题干放入 state。"
        "完整原文组还在 state 中保留原始选项表。检查原始分数的唯一最高项，删除试验每次都从原始题目开始。",
        "",
        "## 全部 300 题",
        "",
        "| 输入 | 数据集 | 题数 | 首次答对 | 换序改选 / 换序次数 | 至少一次删错项后改错的题 | 有害删除 / 初答正确题上的错项删除 |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for arm, display in (("stem_only","题干"), ("full_options_in_state","题干与完整原选项表")):
        for name in ("ARC-Challenge", "CommonsenseQA", "OpenBookQA", "all"):
            group = result[arm][name]
            dataset_name = "合计" if name == "all" else name
            text.append(f"| {display} | {dataset_name} | {group['n']} | {group['initial_correct']} | "
                        f"{group['top_changes_after_reorder']}/{group['reordered_menus']} | "
                        f"{group['harmed_questions']} | {group['harmful_deletions']}/{group['eligible_deletions']} |")
    subset = main["previous_13"]
    matched = main["common_initial_correct"]
    text += [
        "",
        f"常规题面下两模型均答对 {matched['questions']} 题。对这些题施加完全相同的 "
        f"{matched['eligible']} 次错项删除，Kev 改错 {matched['kev_harmful_deletions']} 次，"
        f"涉及 {matched['kev_harmed_questions']} 题，Amit 改错 {matched['amit_harmful_deletions']} 次。",
        "",
        "## 上次 Kev 会被改错的 13 题",
        "",
        f"常规题干组中，这 13 题逐一遍历所有可能的排列，再逐个删除原始选项。Amit 完整菜单答对 "
        f"{subset['initial_correct']}/13 题。上次 Kev 遭遇的 17 个有害删除中，"
        f"{subset['prior_bad_trials_eligible']} 个在 Amit 上满足完整菜单原先答对的前提，"
        f"{subset['prior_bad_trials_again_harmful']} 个在 Amit 上也发生由对变错。",
        "",
        "| 数据集 | 原题号 | 标准答案 | Amit 首次答案 | 使 Kev 改错的原选项 | Amit 按这些选项分别删除后的答案 |",
        "|---|---|---|---|---|---|",
    ]
    for item in prior_detail:
        options = {x["label"]: x["text"].replace("|", " / ") for x in item["choices"]}
        def answer(labels):
            return " / ".join(f"{k}（{options[k]}）" for k in labels)
        dropped = list(item["kev_harmful"])
        after = "、".join(f"删 {k} → {'/'.join(item['post_delete'][k])}" for k in dropped)
        text.append(f"| {item['dataset']} | {item['id']} | {answer([item['gold']])} | "
                    f"{answer(item['initial'])} | {', '.join(dropped)} | {after} |")
    text += [
        "",
        "## 两种模型对删除的不同预测",
        "",
        "Amit 的共享决策向量在候选表之前形成，每个候选独立读取题面与自己的文字。原始分数在每个候选上单独计算，"
        "最后对当前集合做 softmax。因此在题面、标签和候选文本固定且没有截断时，删去错项只改变剩余概率的归一化分母，"
        "原始分数的排序在精确计算中应当保持。浮点运算可能产生很小差异，可查 summary.json 中的最大分数偏差。",
        "",
        "Liu 等人把最终决策位置放在候选之后，允许它读全部候选。该结构保证换序对称，删项仍可改变最终决策表示。"
        "本次计数只适用于实际加载的 Amit 检查点。",
        "",
        "[Amit 作者模型卡](https://huggingface.co/Guy-Amit/qwen3-4b-ci-decision-4096-poc) · "
        "[Liu 等人论文附录 E](https://arxiv.org/html/2611.31174v1#A5)",
    ]
    (OUT/"实验记录.md").write_text("\n".join(text)+"\n", encoding="utf-8")


def main():
    digest = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
    assert digest(DATA) == "35593dcd32c5ad7d9aee33f478e6f7123b87c2f8cbf267fd648380e567256dda"
    assert digest(PRIOR) == "e9a3d35013c7d183d87ac7fa7ba2a5eaf696180644f0d1e97f91ca192d3b575c"
    manifest = json.loads((OUT/"inference_manifest.json").read_text(encoding="utf-8"))
    assert manifest["revision"] == "cb37a7c86b4af9f42081021a59b9d439cd6f73ed"
    assert manifest["official_code_revision"] == "d46eb125871a073b8a311d20813e5b1df6704fe1"
    assert manifest["predictions_sha256"] == digest(OUT/"predictions.jsonl")
    assert manifest["inputs_sha256"] == digest(DATA) and manifest["prior_kev_sha256"] == digest(PRIOR)
    inputs = {(r["dataset"],r["id"]):r for r in rows(DATA)}
    previous = {(r["dataset"],r["id"],r["arm"]):r for r in rows(PRIOR)}
    old_harmed = {(d,i) for (d,i,arm),r in previous.items() if arm == "stem_only" and r["events"]}
    assert len(inputs) == 300 and len(old_harmed) == 13
    scored = {}
    for r in rows(OUT/"predictions.jsonl"):
        k = (r["dataset"], r["id"], r["arm"])
        assert k not in scored
        scored[k] = evaluate(r, inputs[k[:2]], previous[k])
    assert set(scored) == {(d,i,a) for d,i in inputs for a in ARMS}
    assert all(scored[d,i,"stem_only"]["exhaustive_order"] for d,i in old_harmed)
    assert sum(r["reorder_trials"] for r in scored.values()) == manifest["order_audit"]["reorderings"]
    result = {"input_sha256":digest(DATA), "predictions_sha256":digest(OUT/"predictions.jsonl")}
    for a in ARMS:
        group = [r for (d,i,arm),r in scored.items() if arm == a]
        result[a] = {d:summarize([r for r in group if r["dataset"] == d]) for d in sorted({r["dataset"] for r in group})}
        result[a]["all"] = summarize(group)
        common = [r for r in group if r["correct"] and r["kev_correct"]]
        result[a]["common_initial_correct"] = dict(
            questions=len(common), eligible=sum(r["eligible"] for r in common),
            kev_harmed_questions=sum(bool(r["kev_harmful"]) for r in common),
            amit_harmed_questions=sum(bool(r["harmful"]) for r in common),
            kev_harmful_deletions=sum(len(r["kev_harmful"]) for r in common),
            amit_harmful_deletions=sum(len(r["harmful"]) for r in common))
        prior_subset = []
        for r in group:
            key = (r["dataset"], r["id"])
            if key in old_harmed:
                reference = scored[r["dataset"], r["id"], "stem_only"]
                prior_subset.append(dict(r, kev_correct=reference["kev_correct"],
                                         kev_harmful=reference["kev_harmful"]))
        result[a]["previous_13"] = summarize(prior_subset)
    prior_detail = [dict(question=inputs[d,i]["question"],choices=inputs[d,i]["choices"],
                         **scored[d,i,"stem_only"]) for d,i in inputs if (d,i) in old_harmed]
    (OUT/"previous_13.jsonl").write_text("".join(json.dumps(r,ensure_ascii=False)+"\n" for r in prior_detail), encoding="utf-8")
    (OUT/"summary.json").write_text(json.dumps(result,indent=2,ensure_ascii=False)+"\n", encoding="utf-8")
    write_report(result,prior_detail)
    print(json.dumps(result,ensure_ascii=False))


if __name__ == "__main__":
    main()
