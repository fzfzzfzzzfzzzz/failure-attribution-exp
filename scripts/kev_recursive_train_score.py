"""Independently score completed recursive Kev predictions against frozen training labels."""

import argparse
from collections import Counter
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from fa_exp.io import read_json, read_jsonl, sha256_file


HISTORICAL = ROOT / "data/private_labels/p3_formal_v1/train1181.jsonl"
CANONICAL = ROOT / "data/private_labels/canonical-v1_labels.jsonl"
TRACES = ROOT / "data/processed/traces.jsonl"
METHODS = ("dependency", "temporal")
NAMES = {"dependency": "依赖邻居", "temporal": "时间邻居"}


def index_rows(path):
    rows = {}
    for line, row in enumerate(read_jsonl(path), 1):
        trace_id = row.get("trace_id", row.get("id"))
        if not isinstance(trace_id, str) or not trace_id or row.get("id", trace_id) != trace_id:
            raise ValueError(f"{path}, record {line}: missing or inconsistent trace ID")
        if trace_id in rows:
            raise ValueError(f"{path}: duplicate trace {trace_id}")
        rows[trace_id] = row
    return rows


def load_reference(gold_path):
    labels = index_rows(gold_path)
    if not labels:
        raise ValueError("Empty evaluation manifest")
    reference = {}
    for row in read_jsonl(HISTORICAL):
        meta = row["_meta"]
        trace_id = meta["id"]
        if trace_id not in labels:
            continue
        question = row["questions"]["decisive_step"]
        steps = {step for step, weight in question["target"].items() if weight > 0}
        candidates = set(question["criteria"])
        gold = labels[trace_id]
        if (trace_id in reference or meta["split"] != "train" or not steps
                or not steps <= candidates or set(gold["gold_steps"]) != steps
                or set(gold["eligible_steps"]) != candidates
                or gold["group_id"] != meta["group_id"]):
            raise ValueError(f"{trace_id}: gold, group, or eligible steps disagree with frozen training data")
        reference[trace_id] = {"gold": steps, "candidates": candidates}
    if reference.keys() != labels.keys():
        raise ValueError(f"Gold outside frozen training corpus: {sorted(labels.keys() - reference.keys())}")
    for label in read_jsonl(CANONICAL):
        trace_id = label["trace_id"]
        if trace_id not in reference:
            continue
        item = reference[trace_id]
        broad = set(label["gold_step_ids"])
        supplied = labels[trace_id]
        if ("benchmark_gold" in item or not broad or broad != set(supplied["benchmark_gold_steps"])
                or set(label["gold_agent_ids"]) != set(supplied["gold_agents"])):
            raise ValueError(f"{trace_id}: benchmark labels do not match canonical history")
        item["benchmark_gold"] = broad
    for trace in read_jsonl(TRACES):
        item = reference.get(trace["trace_id"])
        if item is None:
            continue
        if "benchmark" in item:
            raise ValueError(f"Duplicate public trace {trace['trace_id']}")
        meta = trace["metadata_public"]
        supplied = labels[trace["trace_id"]]
        if meta["source_benchmark"] != supplied["benchmark"] or meta["framework"] != supplied["framework"]:
            raise ValueError(f"{trace['trace_id']}: source benchmark or framework disagrees with public metadata")
        item.update(benchmark=meta["source_benchmark"], framework=meta["framework"])
    if any("benchmark" not in item or "benchmark_gold" not in item for item in reference.values()):
        raise ValueError("Missing benchmark labels or public metadata")
    return reference


def ids(value, name, allowed, unique=True, allow_empty=False):
    if (not isinstance(value, list) or (not value and not allow_empty) or any(not isinstance(s, str) for s in value)
            or not set(value) <= allowed or (unique and len(value) != len(set(value)))):
        raise ValueError(f"invalid {name}")
    return value


def score_method(result, method, top, ref):
    branches = result["branches"][method]
    if not isinstance(branches, list) or len(branches) != len(top):
        raise ValueError("missing or duplicate seed branch")
    visited, compared, endpoints, seeds = set(), set(), set(), set()
    for branch in branches:
        seed = branch["seed"]
        path = ids(branch["path"], "path", ref["candidates"], unique=False)
        evaluated = ids(branch["evaluated"], "evaluated", ref["candidates"], allow_empty=True)
        stop = branch["stop"]
        if (not isinstance(stop, str) or not stop.strip()
                or stop.lower() in {"error", "failed", "incomplete", "pending"}):
            raise ValueError("missing terminal search status")
        if seed not in top or seed in seeds or path[0] != seed:
            raise ValueError("seed/path mismatch")
        # An isolated or single-choice seed may stop without a comparison.
        if not set(path[1:]) <= set(evaluated):
            raise ValueError("accepted move absent from evaluated nodes")
        seeds.add(seed)
        endpoints.add(path[-1])
        visited.update(path)
        compared.update(evaluated)
    pred = result["predictions"][method]
    if pred not in endpoints:
        raise ValueError("prediction is not a branch endpoint")
    return {key: transitions(pred, top, ref[key], visited, compared) for key in ("gold", "benchmark_gold")}


def transitions(pred, top, gold, visited, compared):
    base_ok, final_ok, inside = top[0] in gold, pred in gold, bool(set(top) & gold)
    return dict(correct=final_ok, baseline=base_ok, outside=not inside,
                rescued=not inside and final_ok, reranked=inside and not base_ok and final_ok,
                hurt=base_ok and not final_ok, reached=not inside and bool(visited & gold),
                examined=not inside and bool(compared & gold),
                outside_visits=len(visited.difference(top)), prediction=pred)


def score_rows(results, reference):
    extra = results.keys() - reference.keys()
    if extra:
        raise ValueError(f"Unexpected prediction IDs outside gold manifest: {sorted(extra)}")
    rows = []
    for trace_id, ref in reference.items():
        row = {"id": trace_id, "benchmark": ref["benchmark"], "framework": ref["framework"],
               "same_gold": ref["gold"] == ref["benchmark_gold"], "arms": {}, "errors": {}}
        rows.append(row)
        result = results.get(trace_id)
        if result is None:
            row["errors"]["both"] = "缺少预测记录"
            continue
        try:
            if result.get("error") or result.get("status") in {"error", "failed", "pending", "incomplete"}:
                raise ValueError(str(result.get("error") or result["status"]))
            top = ids(result["top3"], "top3", ref["candidates"])
            if len(top) != min(3, len(ref["candidates"])) or top[0] != result["baseline"]:
                raise ValueError("baseline or top3 length mismatch")
        except (KeyError, ValueError, TypeError) as exc:
            row["errors"]["both"] = str(exc)
            continue
        row.update(top=top, gold=sorted(ref["gold"]))
        for method in METHODS:
            try:
                row["arms"][method] = score_method(result, method, top, ref)
            except (KeyError, ValueError, TypeError) as exc:
                row["errors"][method] = str(exc)
    return rows


def summarize(rows, method, target):
    valid = [r["arms"][method][target] for r in rows if method in r["arms"]]
    n = len(valid)
    fields = "baseline correct outside examined reached rescued reranked hurt outside_visits".split()
    sums = {k: sum(v[k] for v in valid) for k in fields}
    net = sums["rescued"] + sums["reranked"] - sums["hurt"]
    if net != sums["correct"] - sums["baseline"]:
        raise ValueError("transition counts do not reconcile")
    if n == 0:
        return [f"0/{len(rows)}"] + ["—"] * 10
    return [f"{n}/{len(rows)}", f"{sums['baseline']}/{n}", f"{sums['correct']}/{n}",
            sums["outside"], sums["examined"], sums["reached"], sums["rescued"],
            sums["reranked"], sums["hurt"], f"{net:+d}", sums["outside_visits"]]


def table(lines, title, groups, target="gold"):
    lines.extend(["", f"## {title}", "",
                  "| 分组 | 方法 | 有效/应有 | 原首选正确 | 最终正确 | 原前三未覆盖 | 比较到标注 | 移动到标注 | 池外追回 | 池内改对 | 原对改错 | 净变 | 池外到访步数 |",
                  "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"])
    for group, rows in groups:
        for method in METHODS:
            cells = [group, NAMES[method], *summarize(rows, method, target)]
            lines.append("| " + " | ".join(map(str, cells)) + " |")


def guard_comparison(results_path, results, reference, manifest, inputs):
    parent_dir = (results_path.parent / manifest["cache_source"]["path"].replace("\\", "/")).resolve().parent
    legacy_path = parent_dir / "results.jsonl"
    if sha256_file(parent_dir / "manifest.json") != manifest["cache_source"]["manifest_sha256"]:
        raise ValueError("Old-policy manifest differs from the guard's declared source")
    legacy = index_rows(legacy_path)
    inputs["旧规则预测"] = legacy_path
    analysis_path = results_path.parent.parent / "evaluation/error_diagnosis.json"
    diagnostic = read_json(analysis_path) if analysis_path.is_file() else None
    if diagnostic:
        if (diagnostic["source_hashes"]["predictions"] != sha256_file(legacy_path)
                or diagnostic["source_hashes"]["gold_manifest"] != sha256_file(inputs["评估清单"])):
            raise ValueError("Error diagnosis source differs from the old-policy predictions or gold")
        inputs["误改诊断"] = analysis_path
    counts = {(target, method):Counter() for target in ("gold", "benchmark_gold") for method in METHODS}
    for tid, row in results.items():
        old = legacy[tid]
        if any(row[k] != old[k] for k in ("baseline", "top3", "branches")):
            raise ValueError(f"Paired baseline or branch paths changed for {tid}")
        for method in METHODS:
            branches = row["branches"][method]
            moved = any(len(b["path"]) > 1 for b in branches)
            if row["predictions"][method] != (old["predictions"][method] if moved else row["baseline"]):
                raise ValueError(f"Guarded prediction differs from frozen rule for {tid}/{method}")
            endpoints = {b["path"][-1] for b in branches}
            for target in ("gold", "benchmark_gold"):
                c = counts[target,method]
                gold = reference[tid][target]
                base, prev, new = (x in gold for x in (row["baseline"], old["predictions"][method], row["predictions"][method]))
                c.update(n=1, baseline=base, old=prev, new=new, helped=new and not prev, harmed=prev and not new,
                         stationary=not moved, fixed_from_baseline=new and not base,
                         present=base and not new and bool(gold & endpoints), absent=base and not new and not (gold & endpoints))
    if diagnostic:
        for method in METHODS:
            count, d = counts["gold",method], diagnostic["arms"][method]
            if (count["new"],count["old"],count["present"],count["absent"]) != (
                    d["guarded_correct"],d["old_final_correct"],d["endpoint_present"]["n"],d["endpoint_absent"]["n"]):
                raise ValueError(f"Paired scores disagree with independently computed diagnosis for {method}")
    control = None
    control_path = results_path.parent.parent / "context_control/summary.json"
    if control_path.exists():
        control = read_json(control_path)
        full_path = control_path.parent / "full_context_predictions.jsonl"
        pairs_path = control_path.parent / "scored_pairs.jsonl"
        if (control["public_sha256"] != manifest["input_sha256"]
                or control["responses_sha256"] != sha256_file(full_path)):
            raise ValueError("Context control differs from frozen public inputs or responses")
        inputs.update({"上下文对照汇总":control_path, "上下文对照逐例":pairs_path, "全轨迹终裁回复":full_path})
        responses = {r["key"]:r for r in read_jsonl(full_path)}
        found = set()
        outcomes = {m:Counter() for m in METHODS}
        for r in read_jsonl(pairs_path):
            tid, arm = r["trace_id"], r["arm"]
            prediction, gold = results[tid], reference[tid]["gold"]
            full = responses[r["full_key"]]
            if ((tid,arm) in found or prediction["final_judgments"][arm] != r["local_key"]
                    or prediction["predictions"][arm] != r["local_choice"] or r["local_choice"] in gold
                    or prediction["baseline"] not in gold or list(full["probabilities"]) != r["endpoints"]
                    or not gold.intersection(r["endpoints"]) or r["full_choice"] != full["choice"]
                    or (full["choice"] in gold) != r["corrected"]):
                raise ValueError(f"Unmatched control record for {tid}/{arm}")
            found.add((tid,arm))
            outcomes[arm].update(cases=1, corrected=r["corrected"], still_wrong=not r["corrected"])
            if (tid,arm) == ("gaia_magentic-one_0075", "dependency"):
                control["example_probabilities"] = full["probabilities"]
        for m in METHODS:
            if (dict(outcomes[m]) != control["arm_counts"][m]
                    or outcomes[m]["cases"] != counts["gold",m]["present"]):
                raise ValueError(f"Context-control totals differ for {m}")
    return counts, diagnostic, control


def guard_table(lines, guard):
    counts, diagnostic, control = guard
    lines.extend(["", "## 无移动时保留首选的效果", "",
                  "| 标注口径 | 邻域 | 有效轨迹 | 初始 KEV 正确 | 旧规则正确 | 新规则正确 | 旧错新对 | 旧对新错 | 新规则改错时标注仍在终点 | 新规则改错时标注已离开终点 |",
                  "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|"])
    for target, label in (("gold","严格训练目标"),("benchmark_gold","原始基准步骤")):
        for m in METHODS:
            c = counts[target,m]
            keys = ("n","baseline","old","new","helped","harmed","present","absent")
            lines.append("| " + " | ".join([label, NAMES[m], *(str(c[k]) for k in keys)]) + " |")
    lines.extend(["", "旧规则在有多个终点时统一复评。新规则只在三条路径均未移动时保留初始首选。"
                  f"依赖邻域遇到这种情况 {counts['gold','dependency']['stationary']} 条，"
                  f"时间邻域 {counts['gold','temporal']['stationary']} 条。表中最后两列只统计初始首选正确、被新规则改错的轨迹。"])
    if diagnostic:
        case = next((r for r in diagnostic["errors"]["dependency"] if r["trace_id"] == "gaia_magentic-one_0075"), None)
        if case and case["gold"] == ["s0002"] and case["final_prediction"] == "s0003":
            lines.extend(["", "**一次发生了移动的误改。** 在 `gaia_magentic-one_0075` 中，任务要求找出违反交换律的输入元素。"
                          "表中只有 $b * e = c$ 与 $e * b = b$ 不相等，所以答案是 $b,e$。"
                          "第 1 步正确要求收集输入 $x,y$，第 2 步的代码却收集两个运算结果，并声称五个元素都符合。第 3 步重复了这个答案。"
                          f"初排给标注步骤 2 的分数是 {case['base_p']:.4f}。一条依赖分支从 1 移到 2，因而仍需裁决不同终点。"
                          f"终裁给步骤 2、3 的分数分别为 {case['endpoint_probs']['s0002']:.4f}、{case['endpoint_probs']['s0003']:.4f}，"
                          "将责任归给了复述错误的第 3 步。"
                          " [公开轨迹](../data/processed/traces.jsonl) · [逐例误改记录](../results/kev_recursive_train_guard_20261128/evaluation/error_diagnosis.json)"])
    if control:
        dep, time = (control["arm_counts"][m] for m in METHODS)
        lines.extend(["", "### 固定候选，只补回其余步骤原文", "",
                      f"在初排正确、搜索后改错且标注仍留在终点的 {control['paired_trajectories']} 条不同轨迹上，"
                      "保持 KEV 检查点、问题和终点选项顺序不变，按时间顺序补回其余公开步骤的完整原文。"
                      f"依赖组 {dep['corrected']}/{dep['cases']} 条改回正确，时间组 {time['corrected']}/{time['cases']} 条改回正确。"
                      f"分别仍有 {dep['still_wrong']} 条和 {time['still_wrong']} 条选错。两组可以包含同一条轨迹。"
                      "这个检验说明，终点仍有正确选项时，补回上下文常能纠正这批误改。"
                      "估计全量收益还需要在原先选对的样本上统计补回上下文后的误改。"])
        if "example_probabilities" in control:
            p = control["example_probabilities"]
            lines.append(f"在上述运算表例子中，补回第 1 步后，第 2 和第 3 步的分数为 {p['s0002']:.4f} 和 {p['s0003']:.4f}，"
                         "终裁选回第 2 步。")


def render(rows, inputs, audit=None, guard=None):
    paired = [r for r in rows if len(r["arms"]) == 2]
    incomplete = [r for r in rows if r["errors"]]
    lines = ["# Kev 训练轨迹递归搜索结果" + ("（无移动保留首选）" if guard else ""), "",
             f"评估清单共 {len(rows)} 条，两种方法均通过核验 {len(paired)} 条。"
             f"缺失、未完成或无效 {len(incomplete)} 条。每行统计的分母只含该方法的有效预测。", "",
             "## 实验方法与适用范围", "",
             "全程固定 P3 Kev 检查点 `lr2e-5_s42`。该模型已用这批训练轨迹微调，本实验衡量局部复查在已见轨迹上对首次归因的影响。"
             "每条轨迹复用存档的首轮全轨迹分数，从排名前三的步骤分别出发。", "",
             "依赖搜索检查当前步骤的直接信息来源和接收方，时间搜索检查执行记录中的前一步和后一步。"
             "每轮向 Kev 提供任务和当前邻域全部步骤的公开原文。只读节点也提供上下文，只有可归责步骤参与选择。"
             "若同轮得分最高的邻居严格胜过当前步骤，就移动到该邻居。只有当前步骤可选、当前步骤胜出、与当前同分，或下一步将重访本路径时均停止。"
             + ("若三条路径均未移动，直接保留首轮全轨迹 KEV 排名第一的步骤。只要有路径移动，"
                if guard else "") +
             "三条路径终点一致时直接返回，出现不同终点时由 Kev 再读各终点原文并裁决。", "",
             "依赖边由日志中的交接、引用和文本复用规则自动推断。全体输入的 11,208 条边中，7,462 条的唯一依据是短语复用。"
             "按固定分词器核验，完整邻域和终点裁决请求的最大长度为 19,084 tokens。", "",
             "## 指标口径", "",
             "评分采用历史训练目标中权重大于零的步骤，命中任一即可。前三未覆盖指所有标注步骤都不在初始 Top-3。"
             "“比较到标注”和“移动到标注”分别按这些轨迹的 evaluated 和实际 path 统计，每条轨迹最多计一次。"
             "“池外到访步数”把各轨迹 path 中初始 Top-3 之外的不同步骤去重后求和。", "",
             "池外追回和池内改对合计为全部原错改对；减去原对改错得到净变。"]
    table(lines, "全体训练样本", [("全部", rows)])
    if guard:
        guard_table(lines, guard)
    if audit is not None:
        lines.extend(["", "## 搜索深度、误改与计算量", "",
                      "第一圈包含三个初始步骤各自的直接邻居。移动至少两次按轨迹去重，要求同一条分支连续移动至少两次。"
                      "误改指首选原本正确、最终输出错误。", "",
                      "| 方法 | 池外追回中，最终命中步骤在第一圈 | 至少两次移动的轨迹 | 误改时标注步骤仍在终点候选中 | 误改时终点已丢失全部标注步骤 | 逻辑调用 | 逻辑输入 tokens |",
                      "|---|---:|---:|---:|---:|---:|---:|"])
        for method in METHODS:
            arm = audit["arms"][method]
            recoveries = audit["recovery_distance_by_arm"][method]["by_trace"]
            first_ring = sum(r["static_min_to_selected_gold"] == 1 for r in recoveries)
            if len(recoveries) != arm["outside_recovered"] or arm["baseline_correct_lost"] != (
                    arm["lost_with_gold_endpoint"] + arm["lost_without_gold_endpoint"]):
                raise ValueError(f"Inconsistent replay audit totals for {method}")
            lines.append(f"| {NAMES[method]} | {first_ring}/{len(recoveries)} | {arm['two_plus_move_traces']} | "
                         f"{arm['lost_with_gold_endpoint']} | {arm['lost_without_gold_endpoint']} | "
                         f"{arm['logical_calls']:,} | {arm['logical_tokens']:,} |")
        token_diff = audit["arms"]["dependency"]["logical_tokens"] - audit["arms"]["temporal"]["logical_tokens"]
        lines.extend(["", "第一圈中的步骤可以在后续轮次才胜出。计算量从三个起点开始搜索时算起，"
                      "各分支复查与终点裁决每次都计入，包括缓存命中。"
                      f"依赖搜索相对时间搜索的逻辑输入 token 差为 {token_diff:+,}。"])
    for field, title in (("benchmark", "按任务基准"), ("framework", "按智能体框架")):
        table(lines, title, [(key, [r for r in rows if r[field] == key]) for key in sorted({r[field] for r in rows})])
    table(lines, "原始基准步骤标注的敏感性核对", [("全部", rows)], target="benchmark_gold")
    lines.append("")
    lines.append(f"该表按原始基准接受的全部等价步骤核对，不区分同轮等价步骤的执行者。"
                 f"清单中 {sum(not r['same_gold'] for r in rows)}/{len(rows)} 条的两套有效步骤集合不同。两种口径都保留图中无边的轨迹。")
    lines.extend(["", "## 同轨迹配对比较（严格训练目标）", ""])
    if paired:
        pairs = Counter((r["arms"]["dependency"]["gold"]["correct"], r["arms"]["temporal"]["gold"]["correct"]) for r in paired)
        lines.append(f"共同有效 {len(paired)} 条。两种都对 {pairs[True, True]} 条，仅依赖邻居正确 {pairs[True, False]} 条，"
                     f"仅时间邻居正确 {pairs[False, True]} 条，两种都错 {pairs[False, False]} 条。")
    else:
        lines.append("没有共同完成的结果可供比较。")
    lines.extend(["", "## 池外追回明细", ""])
    rescued = [(r, m) for r in rows for m in METHODS if m in r["arms"] and r["arms"][m]["gold"]["rescued"]]
    if rescued:
        lines.extend(["| 轨迹 | 方法 | 初始 Top-3 | 最终命中 |", "|---|---|---|---|"])
        for r, m in rescued:
            lines.append(f"| {r['id']} | {NAMES[m]} | {', '.join(r['top'])} | {r['arms'][m]['gold']['prediction']} |")
    elif paired or any(r["arms"] for r in rows):
        lines.append("已完成预测中没有从初始 Top-3 之外追回标注步骤的轨迹。")
    else:
        lines.append("尚无有效预测。")
    if incomplete:
        lines.extend(["", "## 缺失或无效记录", ""])
        for r in incomplete:
            for arm, reason in r["errors"].items():
                lines.append(f"- `{r['id']}`（{NAMES.get(arm, '两种方法')}） {reason}")
    lines.extend(["", "## 输入核验", ""])
    for label, path in inputs.items():
        lines.append(f"- {label} `{path.name}` SHA-256 `{sha256_file(path)}`")
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("results", "gold", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--audit", type=Path, help="Optional completed replay_audit.json for these predictions.")
    args = parser.parse_args()
    reference = load_reference(args.gold)
    results = index_rows(args.results)
    rows = score_rows(results, reference)
    inputs = {"搜索预测": args.results, "评估清单": args.gold, "历史训练目标": HISTORICAL, "基准标注": CANONICAL}
    audit = None
    if args.audit is not None:
        audit = read_json(args.audit)
        if (audit["sha256"]["predictions"] != sha256_file(args.results)
                or audit["sha256"]["gold_manifest"] != sha256_file(args.gold)
                or audit["traces"] != len(rows)):
            raise ValueError("Replay audit does not match the supplied predictions, gold file or trace count")
        inputs["逐轮回放审计"] = args.audit
    manifest_path = args.results.parent / "manifest.json"
    manifest = read_json(manifest_path) if manifest_path.is_file() else {}
    policy = manifest.get("endpoint_policy", (audit or {}).get("endpoint_policy", "always_compare_endpoints"))
    if audit and audit.get("endpoint_policy", policy) != policy:
        raise ValueError("Run manifest and replay audit describe different endpoint policies")
    guard = None
    if policy == "keep_initial_if_no_move":
        inputs["新版运行清单"] = manifest_path
        guard = guard_comparison(args.results, results, reference, manifest, inputs)
    if args.output.resolve() in {p.resolve() for p in (*inputs.values(), TRACES)}:
        raise ValueError("Report output cannot overwrite an input file")
    report = render(rows, inputs, audit, guard)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(report, encoding="utf-8")
    return int(any(row["errors"] for row in rows))


if __name__ == "__main__":
    sys.exit(main())
