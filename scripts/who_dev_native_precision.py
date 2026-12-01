"""Freeze and score native Kev FP32 replays of observed BF16 menu flips."""
import argparse
from collections import Counter
import json
import math

from who_dev_menu_freeze import OUT as PRIOR, SRC, rows, save, sha

OUT = PRIOR.parent / "who_dev_native_precision"
FIELDS = ("gold_steps", "benchmark_gold_steps")
OPS = "operations.jsonl"
RAW = "kev_predictions.jsonl"


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")


def freeze():
    source = read_json(PRIOR/"freeze_manifest.json")
    assert sha(SRC/"evaluation/dev_labels.jsonl") == source["labels_sha256"]
    labels = {r["trace_id"]:r for r in rows(SRC/"evaluation/dev_labels.jsonl")}
    for name in ("requests", "menus", "operations"):
        assert sha(PRIOR/(name+".jsonl")) == source[name+"_sha256"]
    bf16 = {r["sample_id"]:r["native"] for r in rows(PRIOR/RAW)}
    assert sha(PRIOR/RAW) == read_json(PRIOR/"kev_manifest.json")["predictions_sha256"]
    menus = {r["base_id"]:r for r in rows(PRIOR/"menus.jsonl") if r["primary"]}
    assert len(menus) == len(labels) == len(set(m["trace_id"] for m in menus.values())) == 140
    pairs = []
    for op in rows(PRIOR/OPS):
        a,b = op["base_id"],op["request_id"]
        if a not in menus or op["op"] == "original":
            continue
        tid = menus[a]["trace_id"]
        first, after = bf16[a]["choice"], bf16[b]["choice"]
        if first == after:
            continue
        sources = []
        if op["op"] == "deletion":
            assert op["drop"] not in labels[tid]["benchmark_gold_steps"]
            sources = [f for f in FIELDS if first in labels[tid][f] and after not in labels[tid][f]]
            if not sources:
                continue
        pairs.append(dict(**op,trace_id=tid,original_bf16=first,variant_bf16=after,selection_labels=sources))
    perm = [r for r in pairs if r["op"] == "permutation"]
    dele = {f:[r for r in pairs if f in r["selection_labels"]] for f in FIELDS}
    assert len(perm)==330 and len({r["trace_id"] for r in perm})==84
    assert all(len(dele[f])==11 for f in FIELDS)
    needed = {p[k] for p in pairs for k in ("base_id","request_id")}
    original = rows(PRIOR/"requests.jsonl")
    selected = [r for r in original if r["sample_id"] in needed]
    assert len(selected) == len(needed)
    OUT.mkdir(parents=True, exist_ok=True)
    save(OUT/"requests.jsonl", selected)
    save(OUT/"pairs.jsonl", pairs)
    manifest = dict(protocol="Replay only original BF16 primary-menu flips, with both sides scored fresh in FP32.",
        input_bf16_sha256=sha(PRIOR/RAW), previous_requests_sha256=sha(PRIOR/"requests.jsonl"),
        previous_primary_menus_sha256=sha(PRIOR/"menus.jsonl"), previous_operations_sha256=sha(PRIOR/OPS),
        source_labels_sha256=source["labels_sha256"], labels_main=FIELDS[0], labels_secondary=FIELDS[1],
        selected_reorder_pairs=len(perm), selected_reorder_traces=len({r["trace_id"] for r in perm}),
        selected_deletions={f:len(dele[f]) for f in FIELDS}, distinct_deletion_pairs=sum(p["op"]=="deletion" for p in pairs),
        requests_sha256=sha(OUT/"requests.jsonl"), pairs_sha256=sha(OUT/"pairs.jsonl"),
        requests=len(needed), traces=len({p["trace_id"] for p in pairs}))
    write_json(OUT/"freeze_manifest.json",manifest)
    print(json.dumps(manifest))


def tally(pairs, rule):
    selected = [p for p in pairs if rule(p)]
    return dict(pairs=len(selected),traces=len({p["trace_id"] for p in selected}))


def report_deletions(pairs, field):
    cases = [p for p in pairs if field in p["selection_labels"]]
    counts = {}
    for before in (True,False):
        for after in (True,False):
            name = ("correct" if before else "wrong") + "_to_" + ("correct" if after else "wrong")
            counts[name] = tally(cases, lambda x:(x["original_fp32"] in x[field])==before and (x["variant_fp32"] in x[field])==after)
    initial_wrong = [p for p in cases if p["original_fp32"] not in p[field]]
    at_risk = [p for p in cases if p["original_fp32"] in p[field]]
    same_pair = tally(at_risk,lambda x:x["original_fp32"] == x["original_bf16"] and x["variant_fp32"] == x["variant_bf16"])
    return dict(bf16_harmful=len(cases), fp32_initially_correct=len(at_risk),
                fp32_initially_wrong=len(initial_wrong), same_steps=same_pair, transitions=counts,
                fp32_initial_wrong_cases=[(p["trace_id"],p["drop"]) for p in initial_wrong])


def write_report(result, pairs):
    perm = result["permutation"]
    lines = ["# 原版 Kev 的 Who&When 换序与删项事件 FP32 复测", "",
             "范围为上一轮 140 条开发轨迹、每条一个“初始 Top3＋依赖终点”候选集合中，BF16 下已出现的事件。"
             "换序复测 330 对，来自 84 条轨迹。主分析复测严格归因口径下的 11 次有害删除，来自 10 条轨迹。"
             "另核对只按 Who&When 数据集标注步骤计分的 11 次删除，两份名单有 10 次重合。"
             "每对都重算原始菜单和扰动菜单，轨迹正文、指令、步骤编号和各候选文字固定。", "",
             "## 换序", "", "| FP32 结果 | 操作数 | 涉及轨迹数 |", "|---|---:|---:|"]
    for label,k in (("仍改选","still_changes"),("其中换序前后均选出与 BF16 相同的步骤","same_transition"),
                    ("其中仍改选，但至少一端不同","different_transition"),("换序前后选择相同","now_stable")):
        e = perm[k]
        lines.append(f"| {label} | {e['pairs']} | {e['traces']} |")
    lines += ["", "相同轨迹的不同排列可能得到不同结论，各行轨迹数有重叠。", "",
              "## 删除未标注候选", "", "| 计分口径 | BF16 已改错 | FP32 对→错 | FP32 对→对 | FP32 初答即错、删后仍错 | FP32 初答即错、删后改对 |",
              "|---|---:|---:|---:|---:|---:|"]
    for field,name in (("gold_steps","严格归因"),("benchmark_gold_steps","原始步骤标注")):
        z = result["deletion"][field]
        c = z["transitions"]
        vals = " | ".join(str(c[k]["pairs"]) for k in ("correct_to_wrong","correct_to_correct","wrong_to_wrong","wrong_to_correct"))
        lines.append(f"| {name} | {z['bf16_harmful']} | {vals} |")
    lines += ["", "主口径同时要求步骤和执行者匹配。两个口径都只删除原始责任步骤列表没有标注的步骤。", "",
              "### 主口径 11 次删除的逐案预测", "",
              "| 轨迹 | 严格认可的步骤 | 删去步骤 | BF16 原始→删后 | FP32 原始→删后 | FP32 是否再次由对改错 |",
              "|---|---|---|---|---|---|"]
    for p in pairs:
        if "gold_steps" not in p["selection_labels"]:
            continue
        before, after = p["original_fp32"],p["variant_fp32"]
        gold = p["gold_steps"]
        label = ("再次改错" if after not in gold else "删后仍对") if before in gold else ("原本就错，删后仍错" if after not in gold else "原本就错，删后改对")
        lines.append(f"| {p['trace_id']} | {', '.join(gold)} | {p['drop']} | {p['original_bf16']} → {p['variant_bf16']} | "
                     f"{before} → {after} | {label} |")
    runtime = read_json(OUT/"inference_manifest.json")
    checks = list(runtime["checks"].values())
    lines += ["", "## 精度与完整输入核验", "",
              "使用同一原版 Kev 检查点，以 FP32 加载骨干、适配器和选择头，关闭 TF32。"
              "超过显存预算的长序列在同一因果注意力内逐头计算，每个头均读取全部可见 token。"
              f"抽取 {len(checks)} 个不同长度的请求复核原 BF16 分数、原始 FP32 服务调用及另一种分块方式。"
              f"抽查中两种分块的最大原始分数差为 {max(c['alternate_block_max_logit_delta'] for c in checks):.3g}。"
              "[推理清单和逐项对照](inference_manifest.json)"]
    near_path = OUT / "near_ties_validation.json"
    if near_path.exists():
        near = read_json(near_path)
        assert near['predictions_sha256'] == result['raw_fp32_sha256']
        lines += ["", f"另对 {near['original_menus']} 个输入中首位分差小于 {near['threshold_logit_margin']} 的 "
                  f"{near['near_ties']} 个输入单独复核。[接近并列的候选分数与三种计算方式对照](near_ties_validation.json)"]
    lines += ["", "本复测只纳入 BF16 中已观察到的改选或有害删除。FP32 全部排列和全部删项的总体发生率需要覆盖原先未触发事件的输入。", "",
              "[逐对选择与原始分差](paired_results.jsonl) · [FP32 原始输出](predictions.jsonl) · [统计汇总](summary.json) · [冻结清单](freeze_manifest.json)"]
    (OUT/"实验记录.md").write_text("\n".join(lines)+"\n",encoding="utf-8")


def score():
    manifest = read_json(OUT/"freeze_manifest.json")
    for name in ("pairs","requests"):
        assert manifest[name+"_sha256"] == sha(OUT/(name+".jsonl"))
    assert manifest["source_labels_sha256"] == sha(SRC/"evaluation/dev_labels.jsonl")
    assert manifest["input_bf16_sha256"] == sha(PRIOR/RAW)
    runtime = read_json(OUT/"inference_manifest.json")
    assert runtime["predictions_sha256"] == sha(OUT/"predictions.jsonl") and runtime["requests_sha256"] == manifest["requests_sha256"]
    assert runtime["previous_sha256"] == manifest["input_bf16_sha256"] and runtime["rows"] == manifest["requests"]
    assert all(s["dtype"] == "float32" and not s["tf32_cudnn"] and not s["tf32_matmul"] and not s["truncated"] for s in runtime["shards"])
    bf16 = {r["sample_id"]:r for r in rows(PRIOR/RAW)}
    src = {r["sample_id"]:r for r in rows(OUT/"requests.jsonl")}
    fp = rows(OUT/"predictions.jsonl")
    data = {r["sample_id"]:r for r in fp}
    assert data.keys() == src.keys() and len(fp) == len(data) == manifest["requests"]
    labels = {r["trace_id"]:r for r in rows(SRC/"evaluation/dev_labels.jsonl")}
    for k,r in data.items():
        assert r["labels"] == list(src[k]["menu"]) == bf16[k]["labels"] == list(r["logits"])
        assert (r["tokens"],r["state_tokens"]) == (bf16[k]["tokens"],bf16[k]["state_tokens"])
        assert all(map(math.isfinite,r["logits"].values())) and max(r["logits"].values()) == r["logits"][r["choice"]]
    details = []
    for p in rows(OUT/"pairs.jsonl"):
        a,b = p["base_id"],p["request_id"]
        original,variant = src[a],src[b]
        assert original["state"] == variant["state"] and original["instruction"] == variant["instruction"]
        x,y = p["original_bf16"],p["variant_bf16"]
        assert x == bf16[a]["native"]["choice"] and y == bf16[b]["native"]["choice"] and x != y
        if p["op"] == "permutation":
            assert original["menu"] == variant["menu"] and list(original["menu"]) != list(variant["menu"])
        else:
            assert list(variant["menu"].items()) == [(k,v) for k,v in original["menu"].items() if k!=p["drop"]]
        result = dict(**p, labels_before=data[a]["labels"],labels_after=data[b]["labels"], original_fp32=data[a]["choice"],
                      variant_fp32=data[b]["choice"], **{f:labels[p["trace_id"]][f] for f in FIELDS})
        for dtype, sides in (("bf16",(bf16[a]["native"],bf16[b]["native"])),("fp32",(data[a],data[b]))):
            # Compare the same two step IDs before and after the perturbation in both precisions.
            result[dtype+"_margin_for_bf16_first_vs_second"] = [r["logits"][x]-r["logits"][y] for r in sides]
        details.append(result)
    per = [p for p in details if p["op"] == "permutation"]
    changed = [p for p in per if p["original_fp32"] != p["variant_fp32"]]
    unchanged = [p for p in per if p["original_fp32"] == p["variant_fp32"]]
    same = lambda p:p["original_bf16"]==p["original_fp32"] and p["variant_bf16"]==p["variant_fp32"]
    summary = dict(raw_fp32_sha256=sha(OUT/"predictions.jsonl"),input_bf16_sha256=manifest["input_bf16_sha256"],
        cases_sha256=manifest["pairs_sha256"],requests=len(fp),
        fp32_inputs_tied_for_first=sum(sum(v==max(r["logits"].values()) for v in r["logits"].values())>1 for r in fp),
        permutation=dict(bf16_changes=len(per),still_changes=tally(per,lambda p:p["original_fp32"]!=p["variant_fp32"]),
                         now_stable=tally(per,lambda p:p["original_fp32"] == p["variant_fp32"]),
                         same_transition=tally(changed,same),different_transition=tally(changed,lambda p:not same(p)),
                         original_choice_changed=tally(per,lambda p:p["original_fp32"]!=p["original_bf16"]),
                         now_stable_choice=dict(Counter("original_bf16" if p["original_fp32"]==p["original_bf16"] else
                           "variant_bf16" if p["original_fp32"]==p["variant_bf16"] else "other" for p in unchanged))),
        deletion={f:report_deletions(details,f) for f in FIELDS})
    save(OUT/"paired_results.jsonl",details)
    write_json(OUT/"summary.json",summary)
    write_report(summary,details)
    print(json.dumps(summary,ensure_ascii=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("freeze","score"))
    args = parser.parse_args()
    if args.stage == "freeze":
        freeze()
    else:
        score()
