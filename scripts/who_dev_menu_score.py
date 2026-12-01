"""Score identical, physically presented menus and pool all-three-correct interventions."""
from collections import defaultdict
import json
import math

from who_dev_menu_freeze import OUT, SRC, rows, save, sha

MODELS = ("native", "tree", "amit")
LABELS = ("gold_steps", "benchmark_gold_steps")
NAMES = {"native":"原版 Kev", "tree":"树形 Kev", "amit":"Amit 4B"}


def read_runs():
    requests = {r["sample_id"]:r for r in rows(OUT/"requests.jsonl")}
    all_scores = defaultdict(dict)
    amit_tokens = {}
    sources = {}
    for file, models in (("kev_predictions.jsonl", ("native", "tree")), ("amit_predictions.jsonl", ("amit",))):
        path = OUT/file
        side = "kev" if "native" in models else "amit"
        model_manifest = json.loads((OUT/(side+"_manifest.json")).read_text(encoding="utf-8"))
        assert model_manifest["predictions_sha256"] == sha(path)
        assert model_manifest["requests_sha256" if side=="kev" else "input_sha256"] == sha(OUT/"requests.jsonl")
        predictions = rows(path)
        assert len(predictions) == len(requests) and {r["sample_id"] for r in predictions} == set(requests)
        sources[file] = sha(path)
        for row in predictions:
            k = row["sample_id"]
            labels = list(requests[k]["menu"])
            assert row["labels"] == labels
            if "amit" in models:
                amit_tokens[k] = row["tokens"]
            for model in models:
                v = row[model]
                assert list(v["logits"]) == labels and all(map(math.isfinite,v["logits"].values()))
                assert v["logits"][v["choice"]] == max(v["logits"].values())
                all_scores[k][model] = v
    return requests, all_scores, amit_tokens, sources


def total(records, model, field):
    number = flips = eligible = harms = correct = 0
    order_harms = eligible_orders = changed_after_removing_other = kept_winner = 0
    tied_orders = deletions = max_reorder_drift = 0
    distinct = defaultdict(set)
    for r in records:
        gold = set(r[field])
        base = r["choices"][model]
        right = base in gold
        correct += right
        for op in r["operations"]:
            choice = op["choices"][model]
            if op["op"] == "permutation":
                number += 1
                eligible_orders += right
                order_harms += right and choice not in gold
                max_reorder_drift = max(max_reorder_drift, op["max_logit_delta"][model])
                tied_orders += len(op["tied_for_first"][model]) > 1
                if choice != base:
                    flips += 1
                    distinct["order_menus"].add(r["base_id"])
                    distinct["order_traces"].add(r["trace_id"])
            elif op["op"] == "deletion":
                deletions += 1
                if op["drop"] != base:
                    kept_winner += 1
                    changed_after_removing_other += choice != base
                if right:
                    eligible += 1
                    distinct["eligible_traces"].add(r["trace_id"])
                    distinct["eligible_menus"].add(r["base_id"])
                    if choice not in gold:
                        harms += 1
                        distinct["harm_menus"].add(r["base_id"])
                        distinct["harm_traces"].add(r["trace_id"])
    return dict(menus=len(records), traces=len({r["trace_id"] for r in records}), initial_correct=correct,
                reorders=number, reorder_changes=flips, menus_with_reorder_change=len(distinct["order_menus"]),
                traces_with_reorder_change=len(distinct["order_traces"]), order_correct_to_wrong=order_harms,
                reorders_on_initial_correct=eligible_orders, tied_reorders=tied_orders,
                max_reorder_logit_drift=max_reorder_drift, harmful_deletions=harms, deletions=deletions,
                eligible_deletions=eligible, menus_with_eligible_deletion=len(distinct["eligible_menus"]),
                traces_with_eligible_deletion=len(distinct["eligible_traces"]), menus_harmed=len(distinct["harm_menus"]),
                traces_harmed=len(distinct["harm_traces"]), deletions_retaining_first=kept_winner,
                changes_after_deleting_nonwinner=changed_after_removing_other)


def summarize(subset):
    result = {}
    for field in LABELS:
        shared = [r for r in subset if all(r["choices"][m] in r[field] for m in MODELS)]
        common = {m:total(shared,m,field) for m in MODELS}
        assert len({entry["eligible_deletions"] for entry in common.values()}) == 1
        result[field] = dict(models={m:total(subset,m,field) for m in MODELS}, common=common,
                             common_menus=len(shared), common_traces=len({r["trace_id"] for r in shared}),
                             common_ids=[r["base_id"] for r in shared])
    return result


def write_report(summary, detail):
    lines = ["# Who&When 开发集的换序与单项删除实验", "",
             "沿用开发集的 140 条公开轨迹及冻结依赖路径。主表为每条轨迹的初始 Top3 与三条依赖路径终点的并集。"
             "9 条原先按无移动规则返回初排的轨迹，这次也提交菜单打分，以便直接测量模型的反应。"
             "每次只改变候选表，保留原始步骤编号、描述、完整轨迹与归因指令。", "",
             "每个菜单遍历所有非原始排列。每次删项从原始顺序出发，逐一删除 Who&When 原始责任步骤列表中没有标注的步骤。"
             "三者先答对按同一菜单上各自初选均被相应标注接受判定。对错按步骤身份核对。", ""]
    scopes = (("primary","140 条轨迹，每条一个菜单"),("archived","上轮实际裁决的 263 个不同菜单"),
              ("all_frozen","四种旧策略中全部不同的多候选菜单"))
    for name, title in scopes:
        lines += ["## " + title, ""]
        for field, metric in (("gold_steps","严格归因，步骤与执行者均匹配"),("benchmark_gold_steps","Who&When 原始步骤标注")):
            s = summary["scopes"][name][field]
            lines += [f"**{metric}**", "",
                      "| 模型 | 初始答对 / 菜单 | 换序改选 / 操作 | 有换序改选的轨迹 | 删未标注项，对→错 / 合格删除 | 有此改错的轨迹 | 三者共同答对的菜单中，对→错 / 合格删除 |",
                      "|---|---:|---:|---:|---:|---:|---:|"]
            for m in MODELS:
                z,c = s["models"][m],s["common"][m]
                lines.append(f"| {NAMES[m]} | {z['initial_correct']}/{z['menus']} | {z['reorder_changes']}/{z['reorders']} | "
                             f"{z['traces_with_reorder_change']} | {z['harmful_deletions']}/{z['eligible_deletions']} | "
                             f"{z['traces_harmed']} | {c['harmful_deletions']}/{c['eligible_deletions']} |")
            lines += ["", f"三者共同初选正确的菜单有 {s['common_menus']} 个，涉及 {s['common_traces']} 条轨迹。"
                          f"其中 {s['common']['native']['menus_with_eligible_deletion']} 个菜单有可以删除的未标注步骤。", ""]
            if name == "primary":
                lines += ["| 仅看三者原本都答对 | 换序改选 / 次数 | 其中换序由对变错 | 删项由对变错 / 次数 |",
                          "|---|---:|---:|---:|"]
                for m in MODELS:
                    c = s["common"][m]
                    lines.append(f"| {NAMES[m]} | {c['reorder_changes']}/{c['reorders']} | {c['order_correct_to_wrong']} | "
                                 f"{c['harmful_deletions']}/{c['eligible_deletions']} |")
                lines.append("")
    lines += ["## 共同答对后又改错的具体删除", ""]
    harmful = []
    for r in detail:
        if not r["primary"] or not all(r["choices"][m] in r["gold_steps"] for m in MODELS):
            continue
        for op in r["operations"]:
            if op["op"] == "deletion" and any(op["choices"][m] not in r["gold_steps"] for m in MODELS):
                harmful.append((r,op))
    if harmful:
        lines += ["| 轨迹 | 严格标注 | 删除步骤 | 原版 Kev 删前→删后 | 树形 Kev 删前→删后 | Amit 删前→删后 |",
                  "|---|---|---|---|---|---|"]
        for r,op in harmful:
            change = " | ".join(f"{r['choices'][m]} → {op['choices'][m]}" for m in MODELS)
            lines.append(f"| {r['trace_id']} | {', '.join(r['gold_steps'])} | {op['drop']} | {change} |")
    else:
        lines.append("在主表中，三者初答均严格正确的菜单上，实际测试的删除均保住了三者的正确答案。")
    lines.append("")
    short, long = (summary["scopes"][s]["gold_steps"]["models"]["amit"] for s in ("primary_within_4096","primary_over_4096"))
    lines += ["## 长轨迹与数值核验", "",
              f"Amit 的训练长度为 4,096 token。本次根据实际长度读取完整输入。按 Amit 分词器计算，主表中 "
              f"{short['menus']} 个原始菜单在训练长度以内，严格初选命中 {short['initial_correct']} 个；"
              f"其余 {long['menus']} 个超过训练长度，严格初选命中 {long['initial_correct']} 个。"
              f"训练长度内换序改选 {short['reorder_changes']}/{short['reorders']} 次，超过训练长度后换序改选 "
              f"{long['reorder_changes']}/{long['reorders']} 次。原版与树形版共用 Kev 的公开权重，Amit 使用作者另行训练的检查点。"
              "三个模型都使用 BF16 骨干与 FP32 打分头。对每个有序输入单独读出分数，按步骤 ID 比较首选。", "",
              "[Amit 官方模型卡](https://huggingface.co/Guy-Amit/qwen3-4b-ci-decision-4096-poc) · "
              "[输入范围和哈希](freeze_manifest.json) · [逐菜单及扰动结果](paired_menus.jsonl) · [完整统计](summary.json) · "
              "[Kev 原始分数](kev_predictions.jsonl) · [Amit 原始分数](amit_predictions.jsonl)"]
    probe = OUT/"amit_0061_precision.json"
    if probe.is_file():
        cases = json.loads(probe.read_text(encoding="utf-8"))["cases"].values()
        lines += ["", "### GPQA Dylan 0061 的同权重精度复测", "",
                  "这条轨迹严格标注第 6 步。表内分差为第 6 步的原始分数减去第 3 步的原始分数。", "",
                  "| 候选呈现顺序 | BF16 首选 | BF16 分差 | FP32 首选 | FP32 分差 |", "|---|---|---:|---|---:|"]
        for case in cases:
            old, new = case["bf16_repeat"], case["fp32"]
            assert old["labels"] == new["labels"]
            table = [r["amit"] for r in (old,new)]
            cells = " | ".join(f"{v['choice']} | {v['logits']['s0006'] - v['logits']['s0003']:+.6f}" for v in table)
            lines.append(f"| {', '.join(old['labels'])} | {cells} |")
        lines += ["", "[相同输入的 BF16 重复与 FP32 原始输出](amit_0061_precision.json)"]
    precision_path = OUT/"amit_fp32_all_observed_flips.json"
    if precision_path.is_file():
        replay = json.loads(precision_path.read_text(encoding="utf-8"))
        assert replay["predictions_sha256"] == summary["sources"]["amit_predictions.jsonl"]
        pairs = replay["pairs"]
        expected = {(r["base_id"], op["request_id"]) for r in detail for op in r["operations"]
                    if r["choices"]["amit"] != op["choices"]["amit"] and r["choices"]["amit"] in op["labels"]}
        assert expected == {(p["base_id"],p["request_id"]) for p in pairs}
        lines += ["", "### 全部已观测翻转的 FP32 回放", "",
                  "| BF16 中原首选仍在场却改选的操作 | 复查次数 | FP32 下仍改选的次数 |",
                  "|---|---:|---:|"]
        for op, name in (("permutation","换序"),("deletion","单项删除")):
            obs = [p for p in pairs if p["op"]==op]
            changed = sum(p["fp32"]["full"] != p["fp32"]["changed"] for p in obs)
            lines.append(f"| {name} | {len(obs)} | {changed} |")
        lines += ["", "每一对都先按 BF16 原样重放，再比较 FP32 下的同一对输入。复查范围限于 BF16 已经改选且原首选仍在场的操作。"
                  "[逐对精度复核](amit_fp32_all_observed_flips.json) · [主实验独立核验](independent_audit.json)"]
    (OUT/"实验记录.md").write_text("\n".join(lines)+"\n",encoding="utf-8")


def main():
    freeze = json.loads((OUT/"freeze_manifest.json").read_text(encoding="utf-8"))
    for key in ("requests","menus","operations"):
        assert freeze[key+"_sha256"] == sha(OUT/(key+".jsonl"))
    labs = {r["trace_id"]:r for r in rows(SRC/"evaluation/dev_labels.jsonl")}
    assert freeze["labels_sha256"] == sha(SRC/"evaluation/dev_labels.jsonl")
    requests, scores, amit_tokens, sources = read_runs()
    changes = defaultdict(list)
    for r in rows(OUT/"operations.jsonl"):
        changes[r["base_id"]].append(r)
    detail = []
    def choices(k):
        return {m:scores[k][m]["choice"] for m in MODELS}
    for entry in rows(OUT/"menus.jsonl"):
        base = entry["base_id"]
        tid = entry["trace_id"]
        original = requests[base]
        gold = {f:labs[tid][f] for f in LABELS}
        record = dict(**entry, **gold, choices=choices(base), amit_base_tokens=amit_tokens[base], operations=[])
        for op in changes[base]:
            variant = op["request_id"]
            req = requests[variant]
            assert req["state"] == original["state"] and req["instruction"] == original["instruction"]
            if op["op"] == "original":
                assert variant == base
                continue
            if op["op"] == "deletion":
                assert op["drop"] not in gold["benchmark_gold_steps"]
                assert list(req["menu"].items()) == [(k,v) for k,v in original["menu"].items() if k!=op["drop"]]
            else:
                assert req["menu"] == original["menu"] and list(req["menu"]) != entry["labels"]
            ties, drift = {}, {}
            for m in MODELS:
                z = scores[variant][m]["logits"]
                maximum = max(z.values())
                ties[m] = [k for k,v in z.items() if v == maximum]
                drift[m] = max(abs(v-scores[base][m]["logits"][k]) for k,v in z.items())
            record["operations"].append(dict(**op, labels=list(req["menu"]),choices=choices(variant),
                                             tied_for_first=ties,max_logit_delta=drift))
        assert sum(o["op"]=="permutation" for o in record["operations"]) == math.factorial(len(entry["labels"]))-1
        assert sum(o["op"]=="deletion" for o in record["operations"]) == len(set(entry["labels"])-set(gold["benchmark_gold_steps"]))
        detail.append(record)
    scopes = {
        "primary":[r for r in detail if r["primary"]],
        "archived":[r for r in detail if r["archived"]],
        "all_frozen":detail,
        "archived_at_least_three":[r for r in detail if r["archived"] and len(r["labels"])>=3],
        "primary_within_4096":[r for r in detail if r["primary"] and r["amit_base_tokens"]<=4096],
        "primary_over_4096":[r for r in detail if r["primary"] and r["amit_base_tokens"]>4096],
    }
    summary = dict(freeze_sha256=sha(OUT/"freeze_manifest.json"), sources=sources,
                   scopes={name:summarize(subset) for name,subset in scopes.items()})
    save(OUT/"paired_menus.jsonl",detail)
    (OUT/"summary.json").write_text(json.dumps(summary,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    write_report(summary, detail)
    for field in LABELS:
        s=summary["scopes"]["primary"][field]
        print(field, "common", s["common_menus"])
        for m in MODELS:
            z=s["models"][m]
            print(m, z["initial_correct"], z["reorder_changes"], z["reorders"],z["harmful_deletions"],z["eligible_deletions"],
                  s["common"][m]["harmful_deletions"],s["common"][m]["eligible_deletions"])


if __name__ == "__main__":
    main()
