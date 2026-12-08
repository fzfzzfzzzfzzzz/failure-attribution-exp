"""Verify every scored menu and compare the three models on the same items."""
from collections import Counter
import csv
import json
import math

from kev_menu_paired_prepare import ARMS, DATASETS, OUT, ROOT, orders, read_rows, sha


MODELS = ("native", "tree", "amit")
NAMES = {"native":"原生 KEV", "tree":"树形 KEV", "amit":"Amit CI"}
ARM_NAMES = dict(zip(ARMS, ("原题", "逆序", "删一项", "删两项", "删首个错项", "删末个错项")))


def read_scores(inputs):
    expected = {(q["dataset"], q["id"]):q for q in inputs}
    result = {k:{} for k in expected}
    provenance = []
    for method, models in (("kev", ("native","tree")), ("amit", ("amit",))):
        parts = sorted(OUT.glob(f"{method}_*.jsonl"))
        assert parts
        seen = set()
        for ix, path in enumerate(parts):
            h = json.loads(path.with_suffix(".json").read_text(encoding="utf8"))
            ident = h["identity"]
            assert (ident["method"], ident["index"], ident["shards"]) == (method, ix, len(parts))
            assert ident["inputs_sha256"] == sha(OUT/"inputs.jsonl") and sha(path) == h["sha256"]
            assert ident["runner_sha256"] == sha(ROOT/"scripts/kev_menu_paired_infer.py")
            assert all(sha(ROOT/"scripts"/k) == v for k,v in ident["code"].items())
            if method == "kev":
                assert all(sha(ROOT/"vendor/kev/kev"/k) == v for k,v in ident["vendor"].items())
            else:
                verified = json.loads((ROOT/"results/guy_amit_mcq_deletion/checkpoint_verification.json").read_text())
                assert ident["model"]["revision"] == verified["hf_revision"]
                for name, checksum in ident["model"]["official_sources"].items():
                    assert checksum == verified["author_source_files_verified_against_git_tree"][name]["sha256"]
            rows = read_rows(path)
            assert len(rows) == h["rows"]
            assigned = sorted(inputs,key=lambda r:-len(r["state"]))[ix::len(parts)]
            assert [(s["dataset"],s["id"]) for s in rows] == [(r["dataset"],r["id"]) for r in assigned]
            for row in rows:
                k = row["dataset"], row["id"]
                assert k in expected and k not in seen and set(row["scores"]) == set(models)
                seen.add(k)
                for model, scores in row["scores"].items():
                    assert list(scores) == list(ARMS)
                    for arm, logits in scores.items():
                        assert list(logits) == expected[k]["variants"][arm] and all(map(math.isfinite,logits.values()))
                    result[k][model] = scores
            provenance.append(dict(file=path.name, **h))
        assert seen == set(expected)
    return result, provenance


def winner(logits):
    return max(logits, key=logits.get)


def observations(inputs, keys, scores):
    details = []
    for q in inputs:
        k = q["dataset"], q["id"]
        gold = keys[k]["gold_ids"]
        orig = q["variants"]["original"]
        assert list(q["menu"]) == orig and q["variants"] == orders(dict(dataset=k[0], id=k[1], criteria=q["menu"]), gold)
        for arm, labels in q["variants"].items():
            dropped = [s for s in orig if s not in labels]
            row = dict(dataset=k[0], id=k[1], group_id=keys[k]["group_id"], arm=arm,
                       gold=gold[0], original_order=" ".join(orig), order=" ".join(labels),
                       dropped=" ".join(dropped), dropped_positions=" ".join(str(orig.index(s)+1) for s in dropped))
            for model, predictions in scores[k].items():
                before, after = predictions["original"], predictions[arm]
                b, a = winner(before), winner(after)
                bc, ac = b in gold, a in gold
                prefix = { "original":b, "choice":a, "correct":ac, "base_correct":bc, "flip":a!=b,
                           "harm":bc and not ac, "rescue":ac and not bc, "forced":b not in labels,
                           "survivor_flip":b in labels and a!=b, "tied":sum(v==after[a] for v in after.values())>1 }
                row.update({model+"_"+f:v for f,v in prefix.items()})
            details.append(row)
    return details


def summarize(rows):
    result = {}
    fields = ("base_correct","correct","flip","harm","rescue","forced","survivor_flip","tied")
    for ds in DATASETS:
        result[ds] = {}
        for model in MODELS:
            arms = {}
            result[ds][model] = arms
            for arm in ARMS:
                subset = [r for r in rows if r["dataset"]==ds and r["arm"]==arm]
                counts = {f:sum(r[model+"_"+f] for r in subset) for f in fields}
                common = [r for r in subset if all(r[m+"_base_correct"] for m in MODELS)]
                counts.update(n=len(subset), common_correct=len(common), common_harm=sum(r[model+"_harm"] for r in common))
                assert counts["correct"] == counts["base_correct"]-counts["harm"]+counts["rescue"]
                assert counts["flip"] == counts["survivor_flip"]+counts["forced"]
                arms[arm] = counts
    return result


def retained_choice_deletions(rows):
    by_deletion = {}
    for r in rows:
        if r["arm"] not in ("drop_one","drop_first","drop_last"):
            continue
        drop = r["dropped"]
        assert len(drop.split()) == 1 and drop != r["gold"]
        assert r["order"].split() == [s for s in r["original_order"].split() if s != drop]
        key = (r["dataset"],r["id"],drop)
        by_deletion.setdefault(key, []).append(r)

    eligible = []
    for (dataset, qid, drop), variants in by_deletion.items():
        r = variants[0]
        common = all(r[m+"_original"] != drop for m in MODELS)
        for m in MODELS:
            before, after = r[m+"_original"], r[m+"_choice"]
            assert all((v[m+"_original"],v[m+"_choice"]) == (before,after) for v in variants)
            if before == drop:
                continue
            assert before in r["order"].split() and after in r["order"].split()
            if before == after:
                direction = "unchanged"
            elif before == r["gold"]:
                direction = "correct_to_wrong"
            elif after == r["gold"]:
                direction = "wrong_to_correct"
            else:
                direction = "wrong_to_other_wrong"
            eligible.append(dict(dataset=dataset, id=qid, model=m, dropped=drop, position=r["dropped_positions"],
                                 gold=r["gold"], full_choice=before, reduced_choice=after, transition=direction,
                                 shared_by_all=common, arms=" ".join(v["arm"] for v in variants)))
    with (OUT/"non_top1_single_deletions.csv").open("w",newline="",encoding="utf-8-sig") as f:
        writer=csv.DictWriter(f,fieldnames=list(eligible[0]))
        writer.writeheader()
        writer.writerows(eligible)
    stats={}
    for ds in (*DATASETS,"all"):
        stats[ds]={}
        for m in MODELS:
            selected=[r for r in eligible if r["model"]==m and (ds=="all" or ds==r["dataset"])]
            flips=[r for r in selected if r["full_choice"]!=r["reduced_choice"]]
            stats[ds][m]=dict(trials=len(selected), flips=len(flips),
                              questions=len({(r["dataset"],r["id"]) for r in selected}),
                              changed_questions=len({(r["dataset"],r["id"]) for r in flips}),
                              transitions=Counter(r["transition"] for r in flips),
                              common_trials=sum(r["shared_by_all"] for r in selected),
                              common_flips=sum(r["shared_by_all"] for r in flips))
    return stats


def archived_native(scores):
    out = {}
    for folder in ("kev_original_8k_deletion","kev_deletion_pilot_v1"):
        d = ROOT/"results"/folder
        assert sha(d/"predictions.jsonl") == json.loads((d/"completed.json").read_text())["predictions_sha256"]
        for r in read_rows(d/"predictions.jsonl"):
            key = r["dataset"],r["id"]
            if key not in scores:
                continue
            previous = {tuple(r["full"]):r["full"]}
            for entry in r["deleted"].values():
                previous[tuple(entry["D"])] = entry["D"]
            c = out.setdefault(key[0], Counter())
            for arm, logits in scores[key]["native"].items():
                old = previous.get(tuple(logits))
                if old is not None:
                    for group in (["all_conditions","original"] if arm == "original" else ["all_conditions"]):
                        c[group+"_matched"] += 1
                        c[group+"_same_winner"] += winner(old)==winner(logits)
                        c[group+"_exact_scores"] += old==logits
    return out


def paired_contrasts(rows):
    """Paired accuracy changes. Resample whole source tasks on Who&When."""
    import numpy as np
    rng = np.random.default_rng(20261201)
    comparisons = (("drop_one","drop_two"), ("drop_first","drop_last"))
    result = {}
    for ds in DATASETS:
        items = {}
        for row in rows:
            if row["dataset"] == ds:
                items.setdefault(row["id"], {})[row["arm"]] = row
        groups = {}
        for item in items.values():
            groups.setdefault(item["original"]["group_id"], []).append(item)
        sample = rng.integers(len(groups), size=(10000,len(groups)))
        sizes = np.array([len(g) for g in groups.values()])
        result[ds] = {}
        for model in MODELS:
            result[ds][model] = {}
            for left, right in comparisons:
                wins, losses, group_deltas = 0, 0, []
                for group in groups.values():
                    changes = [int(item[right][model+"_correct"])-int(item[left][model+"_correct"]) for item in group]
                    wins += changes.count(1)
                    losses += changes.count(-1)
                    group_deltas.append(sum(changes))
                fractions = np.array(group_deltas)[sample].sum(axis=1)/sizes[sample].sum(axis=1)
                result[ds][model][right+"_vs_"+left] = dict(gain=wins, loss=losses, groups=len(groups),
                    accuracy_delta_pp=100*(wins-losses)/len(items), ci95_pp=(100*np.quantile(fractions,[.025,.975])).tolist())
    return result


def precision_audit(scores):
    expected = {(key,arm) for key,models in scores.items() for arm,logits in models["amit"].items()
                if (old:=winner(models["amit"]["original"])) in logits and winner(logits)!=old}
    counts = {ds:{arm:dict(observed=0, reproduced_fp32=0) for arm in ARMS[1:]} for ds in DATASETS}
    seen = set()
    for path in sorted(OUT.glob("amit_*.jsonl")):
        meta = json.loads((OUT/path.name.replace("amit_", "precision_").replace(".jsonl",".json")).read_text())
        assert meta["source_sha256"]==sha(path) and meta["runner_sha256"]==sha(ROOT/"scripts/kev_menu_paired_precision.py")
        assert meta["inputs_sha256"]==sha(OUT/"inputs.jsonl") and meta["bf16_reproduction"]=="exact"
        for case in meta["cases"]:
            key=case["dataset"],case["id"]
            assert case["bf16"].keys()==case["fp32"].keys() and "original" in case["fp32"]
            baseline=winner(case["fp32"]["original"])
            for arm, logits in case["fp32"].items():
                assert case["bf16"][arm]==scores[key]["amit"][arm]
                assert list(logits)==list(case["bf16"][arm]) and all(map(math.isfinite,logits.values()))
                if arm!="original":
                    assert (key,arm) not in seen
                    seen.add((key,arm))
                    counts[key[0]][arm]["observed"]+=1
                    counts[key[0]][arm]["reproduced_fp32"]+=winner(logits)!=baseline
    assert seen==expected
    return counts


def write_report(summary, audit, sensitivity, contrasts, precision, example, example_scores, retained):
    reversals = {m:sum(summary[d][m]["reverse"]["flip"] for d in DATASETS) for m in MODELS}
    aq = summary["AQuA-RAT"]["native"]
    tree_survivor = sum(summary[d]["tree"][a]["survivor_flip"] for d in DATASETS for a in ARMS[1:])
    checks = [n for per_dataset in precision.values() for n in per_dataset.values()]
    report = ["# 三个 benchmark 的候选换序与错项删除实验", "",
              "2026-12-01。原版 Who&When（完整轨迹不超过 8,192 token 的 134/184 条）、CommonsenseQA 验证集 100 题、AQuA-RAT 开发集 100 题。三个模型在同一批 334 题上分别回答六种题面。以下各列均按题计数，每题等权。", "",
              "完全倒排后，"+"、".join(f"{NAMES[m]} 改选 {reversals[m]}/334 题" for m in MODELS)+"。"
              +f"在原生 KEV 原先答对的 {aq['original']['correct']} 道数学题里，删首个错项有 {aq['drop_first']['harm']} 题改错，删末个错项有 {aq['drop_last']['harm']} 题改错。", "",
              f"合并五种扰动，树形版在原首选仍保留时发生 {tree_survivor} 次改选。Amit 在 BF16 下观察到 {sum(c['observed'] for c in checks)} 次这类改选，针对这些案例的 FP32 复测保留了 {sum(c['reproduced_fp32'] for c in checks)} 次。三种模型的原题答对总数分别为 " +
              "、".join(f"{NAMES[m]} {sum(summary[d][m]['original']['correct'] for d in DATASETS)}/334" for m in MODELS)+"。","",
              "## 原题和五种改动各答对多少题", "",
              "| 数据集 | 模型 | 题数 | 原题 | 逆序 | 删一项 | 删两项 | 删首个错项 | 删末个错项 |",
              "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    for ds in DATASETS:
        for m in MODELS:
            stats = summary[ds][m]
            report.append(f"| {ds} | {NAMES[m]} | {stats['original']['n']} | " +
                          " | ".join(str(stats[a]["correct"]) for a in ARMS)+" |")
    report += ["", "## 只删一个错项，且保留模型原首选", "",
               "对照同一题的完整菜单与删项菜单。仅保留被删项同时异于官方金标和该模型完整菜单首选的配对，原题答错的情形也纳入。合并固定种子单删、首删、末删，同题删同一选项仅计一次。每个模型在全部 334 题上都有合格配对。这里统计已实际运行的删法，同一题可贡献多次试验。","",
               "| 题集 | 模型 | 改选 / 合格单删 | 至少改选一次的题 / 题数 | 对→错 | 错→对 | 错→另错 | 三个原首选都保留时的改选 / 配对 |",
               "|---|---|---:|---:|---:|---:|---:|---:|"]
    for ds, models in retained.items():
        for m, s in models.items():
            t=s["transitions"]
            report.append(f"| {'合计' if ds=='all' else ds} | {NAMES[m]} | {s['flips']}/{s['trials']} | "
                          f"{s['changed_questions']}/{s['questions']} | {t['correct_to_wrong']} | {t['wrong_to_correct']} | "
                          f"{t['wrong_to_other_wrong']} | {s['common_flips']}/{s['common_trials']} |")
    report += ["","[每次合格单删的原答案、新答案和被删项](../results/kev_menu_paired_20261201/non_top1_single_deletions.csv)"]
    report += ["", "## 原本答对，改动后答错", "",
               "分母是各模型在该题集的原题上答对的题数。双删在同题单删基础上多删一个错项。每种删法均保留金标。", "",
               "| 数据集 | 模型 | 原本答对 | 逆序 | 删一项 | 删两项 | 删首个错项 | 删末个错项 |",
               "|---|---|---:|---:|---:|---:|---:|---:|"]
    for ds in DATASETS:
        for m in MODELS:
            stats = summary[ds][m]
            report.append(f"| {ds} | {NAMES[m]} | {stats['original']['correct']} | " +
                          " | ".join(str(stats[a]["harm"]) for a in ARMS[1:])+" |")
    report += ["", "## 每次改选的去向", "",
               "“原选项仍在却改选”包括对→错、错→对和错→另一错。“被迫改选”是原选项恰好被删除。最后一列把比较限制在三个模型原来都答对的同一批题上。", "",
               "| 数据集 | 模型 | 操作 | 改选 | 原选项仍在却改选 | 被迫改选 | 对→错 | 错→对 | 共同答对中改错 / 共同答对 |",
               "|---|---|---|---:|---:|---:|---:|---:|---:|"]
    for ds in DATASETS:
        for m in MODELS:
            for a in ARMS[1:]:
                s=summary[ds][m][a]
                vals=" | ".join(str(s[k]) for k in ("flip","survivor_flip","forced","harm","rescue"))
                report.append(f"| {ds} | {NAMES[m]} | {ARM_NAMES[a]} | {vals} | {s['common_harm']}/{s['common_correct']} |")
    report += ["", "## 同题上多删一项，或者改删末个错项", "",
               "每格依次为净正确率变化（百分点）、配对 95% bootstrap 区间和由错到对 / 由对到错的题数。重采样 10,000 次，Who&When 按原任务组抽样，两种选择题按题抽样。", "",
               "| 数据集 | 模型 | 双删相对单删 | 末删相对首删 |", "|---|---|---|---|"]
    for ds in DATASETS:
        for m in MODELS:
            cells = []
            for k in ("drop_two_vs_drop_one","drop_last_vs_drop_first"):
                c = contrasts[ds][m][k]
                lo, hi = c["ci95_pp"]
                cells.append(f"{c['accuracy_delta_pp']:+.1f} [{lo:+.1f}, {hi:+.1f}]，{c['gain']}/{c['loss']}")
            report.append(f"| {ds} | {NAMES[m]} | "+" | ".join(cells)+" |")
    report += ["", "## Amit CI 的精度复核", "",
               "挑出 BF16 下原首选仍在场却改选的所有题目与条件。先在 BF16 逐项复现分数，再将同一模型改用 FP32，对原题和触发改选的题面分别重算。下表为 FP32 仍改选数 / BF16 观察到的改选数，— 表示没有对应案例。FP32 的分母仅覆盖本段复核样本。","",
               "| 数据集 | 逆序 | 删一项 | 删两项 | 删首个错项 | 删末个错项 |","|---|---:|---:|---:|---:|---:|"]
    for ds in DATASETS:
        counts = [precision[ds][a] for a in ARMS[1:]]
        report.append(f"| {ds} | "+" | ".join(f"{c['reproduced_fp32']}/{c['observed']}" if c["observed"] else "—" for c in counts)+" |")
    report += ["", "## 一道数学题的六次作答", "",
               "AQuA-RAT dev 第 67 题。两人每小时分别绕场 32 圈和 12 圈，问前者多久能多跑 5 圈。每小时相差 20 圈，因此答案是 15 分钟。下表将模型选中的 ID 换回分钟数。","",
               "| 题面 | 删去的数值（分钟） | 原生 KEV | 树形 KEV | Amit CI |", "|---|---|---:|---:|---:|"]
    for arm in ARMS:
        menu = example["menu"]
        drops = "、".join(v for k,v in menu.items() if k not in example["variants"][arm]) or "无"
        values = " | ".join(menu[winner(example_scores[m][arm])] for m in MODELS)
        report.append(f"| {ARM_NAMES[arm]} | {drops} | {values} |")
    report += ["","## 题面、精度与核验","",
               "- 逆序指把候选表完全倒排。单删在所有非金标项中按固定种子、题号和选项 ID 的哈希取第一项。双删取同一排序的前两项。首删、末删分别取原题从左往右第一个和最后一个非金标项。两项的内容也不同，所以首删与末删的差额同时包含位置和内容差异。",
               "- 所有改动都保留完整题干或完整轨迹、归因指令、幸存选项的原 ID 与文字。Who&When 使用原版锁定集的完整步骤菜单，按选中标注责任步骤计分。所有题都有唯一官方金标。用于选择删项的答案没有传入模型。",
               "- 原生 KEV 和树形 KEV 使用同一个未合并的 KEV-4B 检查点（6cfce5c2）。树形结构隔离候选分支，在决策 token 汇合。Amit CI 使用独立公开的 Qwen3-4B 检查点（cb37a7c8）。三者均为 BF16 骨干、FP32 打分头，关闭 TF32，按原始 logit 最大项读出。跨 Amit 的差异也包含训练和权重的差异。",
               "- 每个模型实际评估 1,869 个不同的有序题面。同题内两种删法产生完全相同的题面时复用该次结果。各题六个条件均有输出。最高分并列时取当前顺序中首个最高分项。实际并列条件数为 " +
               "、".join(f"{NAMES[m]} {sum(summary[d][m][a]['tied'] for d in DATASETS for a in ARMS)}" for m in MODELS)+"。",
               "- 原生 KEV 原题的逐候选分数与之前独立归档完全一致的题数为 " +
               "、".join(f"{d} {audit[d]['original_exact_scores']}/{audit[d]['original_matched']}" for d in DATASETS)+"。",
               "- AQuA 主表沿用官方答案。项目已核查第 71、224 题存在金标问题，第 215 题缺少约束。剔除这三题后，各模型在余下 97 题上的结果见下表。", "",
               "| AQuA-RAT 97 题 | 原题答对 | 逆序对→错 | 单删对→错 | 双删对→错 | 首删对→错 | 末删对→错 |",
               "|---|---:|---:|---:|---:|---:|---:|"]
    for m in MODELS:
        stats = sensitivity[m]
        report.append(f"| {NAMES[m]} | {stats['original']['correct']} | " +
                      " | ".join(str(stats[a]["harm"]) for a in ARMS[1:])+" |")
    report += ["","[逐题选项、预测与转移](../results/kev_menu_paired_20261201/paired.csv) · [逐候选原始 logits](../results/kev_menu_paired_20261201/predictions.jsonl) · [冻结题面](../results/kev_menu_paired_20261201/inputs.jsonl) · [指标与校验清单](../results/kev_menu_paired_20261201/summary.json)"]
    (ROOT/"reports/KEV_MENU_PAIRED_20261201.md").write_text("\n".join(report)+"\n",encoding="utf8")


def main():
    manifest = json.loads((OUT/"freeze.json").read_text(encoding="utf8"))
    assert sha(OUT/"inputs.jsonl")==manifest["inputs_sha256"] and sha(OUT/"keys.jsonl")==manifest["keys_sha256"]
    inputs = read_rows(OUT/"inputs.jsonl")
    keys = {(r["dataset"],r["id"]):r for r in read_rows(OUT/"keys.jsonl")}
    scores, provenance = read_scores(inputs)
    assert len(inputs)==len(keys)==len(scores)==334 and set(keys)==set(scores)
    rows = observations(inputs,keys,scores)
    assert len(rows)==manifest["conditions"]==2004
    with (OUT/"paired.csv").open("w",newline="",encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    with (OUT/"predictions.jsonl").open("w",encoding="utf8",newline="\n") as f:
        for (ds,qid),logits in scores.items():
            f.write(json.dumps(dict(dataset=ds,id=qid,scores=logits), allow_nan=False)+"\n")
    summary = summarize(rows)
    retained = retained_choice_deletions(rows)
    audit = archived_native(scores)
    cleaned = [r for r in rows if r["dataset"]!="AQuA-RAT" or r["id"] not in {"71","224","215"}]
    sensitivity = summarize(cleaned)["AQuA-RAT"]
    contrasts = paired_contrasts(rows)
    precision = precision_audit(scores)
    result = dict(freeze=manifest, metrics=summary, retained_choice_single_deletions=retained, paired_contrasts=contrasts, amit_precision=precision,
                  archive_check=audit, aqua_excluding_71_224_215=sensitivity,
                  shards=provenance, outputs={f:sha(OUT/f) for f in ("paired.csv","predictions.jsonl","non_top1_single_deletions.csv")})
    (OUT/"summary.json").write_text(json.dumps(result,indent=2)+"\n",encoding="utf8")
    example = next(r for r in inputs if (r["dataset"],r["id"]) == ("AQuA-RAT","67"))
    write_report(summary,audit,sensitivity,contrasts,precision,example,scores["AQuA-RAT","67"],retained)
    print(json.dumps({d:{m:[summary[d][m][a]["correct"] for a in ARMS] for m in MODELS} for d in DATASETS}))


if __name__ == "__main__":
    main()
