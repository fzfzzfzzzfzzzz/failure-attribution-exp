"""Paired final-judge comparison on the original Who&When development trajectories."""
import json
import random
import sqlite3

from kev_liu_tree_who_freeze import ARMS, OUT, SRC, rows, save, sha
from kev_unfinetuned_dev_score import paired


NAMES = {
    "full_dependency_guard":"依赖路径，只选终点",
    "full_temporal_guard":"时间相邻路径，只选终点",
    "end_full":"依赖路径，初始 Top3＋终点",
    "all_full":"依赖路径，全部到访步骤",
}
LABELS = {"gold_steps":"严格归因（责任步骤及执行者匹配）", "benchmark_gold_steps":"Who&When 步骤标注"}


def summarize(items, field, draws):
    ids = sorted(r["trace_id"] for r in items)
    before = {r["trace_id"]:r["native"] in r[field] for r in items}
    after = {r["trace_id"]:r["tree"] in r[field] for r in items}
    groups = {r["trace_id"]:r["group_id"] for r in items}
    change = paired(before, after, ids, groups, draws)
    called = [r for r in items if r["request_key"]]
    oracle = sum(bool(set(r["candidates"]) & set(r[field])) for r in called)
    fixed = sum(before[r["trace_id"]] for r in items if not r["request_key"])
    outside = [r for r in items if not set(r["top3"]).intersection(r[field])]
    return dict(n=len(ids), native=sum(before.values()), tree=sum(after.values()), **change,
                changed_choice=sum(r["native"] != r["tree"] for r in items),
                both_wrong_switched=sum(r["native"] != r["tree"] and not before[r["trace_id"]]
                                        and not after[r["trace_id"]] for r in items),
                both_correct_switched=sum(r["native"] != r["tree"] and before[r["trace_id"]]
                                          and after[r["trace_id"]] for r in items),
                actual_decisions=len(called), fixed_correct=fixed, correct_in_callable_pool=oracle,
                attainable_with_frozen_policy=oracle+fixed, outside_top3=len(outside),
                native_outside_top3=sum(before[r["trace_id"]] for r in outside),
                tree_outside_top3=sum(after[r["trace_id"]] for r in outside))


def write_report(result, details):
    lines = ["# Who&When 开发集上的树形 Kev 终判实验", "",
             "沿用原版 Kev-4B 在 140 条轨迹上的初排、追查路径及终判候选。对每个曾向模型提问的终判，"
             "重新提交相同的完整任务与轨迹、归因指令、有序候选 ID 及对应描述。原版与树形版均使用冻结的公开权重和 BF16 骨干。"
             "三路均未移动时保留原初排；只选终点且终点唯一时直接返回该终点。", "",
             f"共 66 个任务组。四组历史设置共有 430 次终判调用，经相同请求去重后，两版分别实跑 263 个请求。"
             f"原版本次首选与存档相同 {result['replay']['matched']}/263，"
             f"序列化候选概率逐项相同 {result['replay']['same_distribution']}/263。"
             "所有改错、追回及净差均以相应候选集合下原版 Kev 的最后裁决为配对基准。"]
    for field, title in LABELS.items():
        lines += ["", "## " + title, "", "| 路径与候选 | 原版正确 / 140 | 树形正确 / 140 | 对→错 | 错→对 | 净增条数 | 准确率差（百分点） | 95% 任务组区间（百分点） |",
                  "|---|---:|---:|---:|---:|---:|---:|---|"]
        for arm in ARMS:
            z = result[field][arm]
            lo, hi = z["group_bootstrap_95_pp"]
            lines.append(f"| {NAMES[arm]} | {z['native']}（{z['native']/140:.1%}） | {z['tree']}（{z['tree']/140:.1%}） | "
                         f"{z['harms']} | {z['gains']} | {z['net']:+d} | {z['delta_percentage_points']:+.2f} | [{lo:+.1f}, {hi:+.1f}] |")
    lines += ["", "区间沿用原开发集分析，对 66 个整个任务组有放回重采样 3,000 次，再按轨迹计算准确率差。"
              "这批开发数据此前也用于提示词选择。", "",
              "## 终判有多少机会选对", "",
              "| 路径与候选 | 实际交给模型裁决的轨迹 | 全流程理论最多判对 / 140 | 初始 Top3 全错的 39 条中，原版 / 树形最终找对 |",
              "|---|---:|---:|---:|"]
    for arm in ARMS:
        z = result["gold_steps"][arm]
        lines.append(f"| {NAMES[arm]} | {z['actual_decisions']} | {z['attainable_with_frozen_policy']} | "
                     f"{z['native_outside_top3']} / {z['tree_outside_top3']} |")
    lines += ["", "这里的上限固定原旁路结果，假设每次交给模型的候选中只要有标注，就能选对。"
              "用来对照的两个较大候选集合在 137/140 条轨迹上相同。各行使用同一批 140 条轨迹。"]
    outside_recovered = [r for r in details if r["arm"] == "full_temporal_guard" and
                         not set(r["top3"]).intersection(r["gold_steps"]) and
                         r["native"] not in r["gold_steps"] and r["tree"] in r["gold_steps"]]
    for r in outside_recovered:
        lines += ["", f"时间相邻路径的 {r['trace_id']} 初始 Top3 为 {', '.join(r['top3'])}，"
                      f"三支终点为 {', '.join(r['candidates'])}。原版终判选 {r['native']}，"
                      f"树形版选 {r['tree']}，属于严格标注 {', '.join(r['gold_steps'])}。"]
    main = [r for r in details if r["arm"] == "full_dependency_guard" and
            ((r["native"] in r["gold_steps"]) != (r["tree"] in r["gold_steps"]))]
    if main:
        lines += ["", "## 仅在依赖终点中选择时，所有严格对错翻转", "",
                  "| 轨迹 | 严格标注步骤 | 候选步骤 | 原版 | 树形 | 变化 |", "|---|---|---|---|---|---|"]
        for r in main:
            lines.append(f"| {r['trace_id']} | {', '.join(r['gold_steps'])} | {', '.join(r['candidates'])} | "
                         f"{r['native']} | {r['tree']} | {'追回' if r['tree'] in r['gold_steps'] else '改错'} |")
    lines += ["", "[逐轨迹配对](paired.jsonl) · [统计结果](summary.json) · [输入与路径核验](freeze_manifest.json) · "
              "[原始模型输出](predictions.jsonl) · [独立核验](independent_audit.json) · [树形实现复核](inference_parity.json)"]
    (OUT/"实验记录.md").write_text("\n".join(lines)+"\n", encoding="utf-8")


def main():
    manifest = json.loads((OUT/"freeze_manifest.json").read_text(encoding="utf-8"))
    assert manifest["menus_sha256"] == sha(OUT/"frozen_menus.jsonl") and manifest["policies_sha256"] == sha(OUT/"policies.jsonl")
    labfile = SRC/"evaluation/dev_labels.jsonl"
    assert manifest["labels_sha256"] == sha(labfile)
    labels = {r["trace_id"]:r for r in rows(labfile)}
    rankings = {r["sample_id"]:r for r in rows(OUT/"predictions.jsonl")}
    menus = {r["sample_id"]:r for r in rows(OUT/"frozen_menus.jsonl")}
    runtime = json.loads((OUT/"inference_manifest.json").read_text(encoding="utf-8"))
    assert runtime["predictions_sha256"] == sha(OUT/"predictions.jsonl") and runtime["frozen_sha256"] == manifest["menus_sha256"]
    assert set(menus) == set(rankings) and len(rankings) == 263
    for k,r in rankings.items():
        assert r["tokens"] == menus[k]["expected_tokens"] and r["labels"] == list(menus[k]["menu"])
    with sqlite3.connect((SRC/"walks/decisions.sqlite3").as_uri()+"?mode=ro&immutable=1", uri=True) as db:
        original_probs = {k:json.loads(v)["probabilities"] for k,v in db.execute("select key,response from decisions") if k in menus}
    assert set(original_probs) == set(rankings)
    details, replays = [], {}
    for policy in rows(OUT/"policies.jsonl"):
        tid, key, old = policy["trace_id"], policy["request_key"], policy["archived_choice"]
        if key:
            run = rankings[key]
            native, tree = run["native"]["choice"], run["tree"]["choice"]
            assert {old,native,tree} <= set(policy["candidates"])
            replays[key] = (native == old)
        else:
            native = tree = old
        label = labels[tid]
        assert set(label["gold_steps"]) <= set(label["benchmark_gold_steps"])
        details.append(dict(**policy, native=native, tree=tree, group_id=label["group_id"],
                            gold_steps=label["gold_steps"], benchmark_gold_steps=label["benchmark_gold_steps"]))
    assert len(details) == 560 and set(replays) == set(menus)
    rng = random.Random(42)
    draws = [rng.choices(range(66),k=66) for _ in range(3000)]
    result = dict(traces=140, groups=66, distinct_requests=len(menus), raw_sha256=sha(OUT/"predictions.jsonl"),
                  replay=dict(matched=sum(replays.values()), mismatched=[k for k,v in replays.items() if not v],
                              same_distribution=sum(v == rankings[k]["native"]["probabilities"] for k,v in original_probs.items())))
    for field in LABELS:
        result[field] = {arm:summarize([r for r in details if r["arm"] == arm],field,draws) for arm in ARMS}
    save(OUT/"paired.jsonl", details)
    (OUT/"summary.json").write_text(json.dumps(result,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    write_report(result,details)
    print(json.dumps(result["gold_steps"], ensure_ascii=False))


if __name__ == "__main__":
    main()
