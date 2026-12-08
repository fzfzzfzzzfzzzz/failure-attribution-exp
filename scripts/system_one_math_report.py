"""Summarize per-question math predictions. Run with --help for CLI usage."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from collections import Counter, defaultdict
from itertools import combinations
from functools import lru_cache
from pathlib import Path
from statistics import fmean

import numpy as np


SEED = 20261203
BOOTSTRAPS = 10000
ORACLE = {"oracle", "wrong", "irrelevant"}
ARM = ("model", "mode", "loop")
PANEL = ("group", "benchmark")
AUDITED_LABELS = {
    "AQuA-RAT/65/original": "Four letters give 4 + C(4,2) = 10 codes. Source selects ten letters.",
    "TAL-SCQ5K-EN/f70d4790f3924952a1f720e5b08d8a2a/original": "Ryan needs thirteen monthly trips, ending next June. Menu omits June.",
}
ROUNDING_ITEM = "MathQA/57/original"


def records(path):
    with Path(path).open(encoding="utf-8-sig") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def check(row):
    k = len(row["choices"])
    if k < 2 or not isinstance(row["gold"], int) or not 0 <= row["gold"] < k:
        raise ValueError("Invalid choices/gold")
    p = row["pred"]
    if p is not None and (not isinstance(p, int) or not 0 <= p < k):
        raise ValueError("Invalid predicted index")
    row.setdefault("option_ids", row["choices"])
    if len(row["option_ids"]) != k or len(set(row["option_ids"])) != k:
        raise ValueError("Option identities must be unique and aligned with choices")
    prob = row.get("probs")
    if prob is not None:
        if p is None or len(prob) != k or any(not math.isfinite(x) or x < 0 for x in prob):
            raise ValueError("Invalid probabilities")
        total = sum(prob)
        if abs(total - 1) > 0.002:
            raise ValueError(f"Probabilities sum to {total}")
        row["probs"] = [x / total for x in prob]
    for key in ("latency_ms", "peak_memory_mib", "flops"):
        v = row.get(key)
        if v is not None and (not math.isfinite(v) or v < 0):
            raise ValueError(f"Invalid {key}")
    for key, val in [("base_id", row["item_id"]), ("variant", "original"), ("loop", None)]:
        row.setdefault(key, val)
    for key in PANEL + ("model", "mode", "item_id", "base_id"):
        if not row[key]:
            raise ValueError(f"Missing {key}")
    row["ok"] = p == row["gold"]
    row["pred_id"] = None if p is None else row["option_ids"][p]
    row["gold_id"] = row["option_ids"][row["gold"]]
    return row


def grouped(rows, fields):
    groups = defaultdict(list)
    for row in rows:
        groups[tuple(row.get(f) for f in fields)].append(row)
    return groups


def index_base(rows):
    out = {r["base_id"]: r for r in rows}
    if len(out) != len(rows):
        raise ValueError("Repeated base ID inside one analysis cell")
    return out


def mean(values):
    values = list(values)
    return fmean(values) if values else None


def metrics(rows):
    n = len(rows)
    correct = sum(r["ok"] for r in rows)
    acc = correct / n
    z = 1.95996398454
    scale = 1 + z*z/n
    center = (acc + z*z/(2*n)) / scale
    half = z * math.sqrt(acc*(1-acc)/n + z*z/(4*n*n)) / scale
    chance = mean(1 / len(r["choices"]) for r in rows)
    pr = [r for r in rows if r.get("probs") is not None]
    confidence = [r["probs"][r["pred"]] for r in pr]
    p_gold = [r["probs"][r["gold"]] for r in pr]
    bins = defaultdict(list)
    for r, conf in zip(pr, confidence):
        bins[min(9, int(conf*10))].append(r["ok"]-conf)
    times = [r["latency_ms"] for r in rows if r.get("latency_ms") is not None]
    peaks = [r["peak_memory_mib"] for r in rows if r.get("peak_memory_mib") is not None]
    timed_protocols = {r.get("protocol") for r in rows if r.get("latency_ms") is not None}
    serial_rate = 1000*len(times)/sum(times) if times and sum(times)>0 and len(timed_protocols)==1 and None not in timed_protocols else None
    return dict(n=n, correct=correct, invalid=sum(r["pred"] is None for r in rows), accuracy=acc,
                ci_low=max(0, center-half), ci_high=min(1, center+half), chance=chance,
                chance_adjusted=(acc-chance)/(1-chance), prob_n=len(pr), confidence=mean(confidence),
                gold_probability=mean(p_gold), nll=mean(-math.log(max(x, 1e-15)) for x in p_gold),
                brier=mean(sum((v-(i == r["gold"]))**2 for i,v in enumerate(r["probs"])) for r in pr),
                ece=sum(abs(sum(v)) for v in bins.values()) / len(pr) if pr else None,
                latency_n=len(times), mean_ms=mean(times), p50_ms=float(np.median(times)) if times else None,
                p95_ms=float(np.quantile(times,.95)) if times else None,
                serial_service_qps=serial_rate, peak_mib=max(peaks, default=None),
                output_tokens=mean(r["output_tokens"] for r in rows if r.get("output_tokens") is not None),
                mean_flops=mean(r["flops"] for r in rows if r.get("flops") is not None))


def paired(left, right, *, same_menu):
    """Return right-minus-left effects. Each base question occurs once per arm."""
    both = sorted(left.keys() & right.keys())
    if not both:
        return None
    gains = losses = correct_before = same = valid = 0
    strata = defaultdict(Counter)
    for q in both:
        a, b = left[q], right[q]
        if a["gold_id"] != b["gold_id"]:
            raise ValueError(f"Gold identity changed on paired item {q}")
        if same_menu and (a["choices"] != b["choices"] or a["option_ids"] != b["option_ids"]):
            raise ValueError(f"Paired model menus differ for {q}")
        delta = int(b["ok"]) - int(a["ok"])
        strata[(a.get("shape"), a.get("depth"), a.get("stratum"))][delta] += 1
        gains += delta == 1
        losses += delta == -1
        correct_before += a["ok"]
        if a["pred_id"] is not None and b["pred_id"] is not None:
            valid += 1
            same += a["pred_id"] == b["pred_id"]
    n = len(both)
    rng = np.random.default_rng(SEED)
    draws = np.zeros(BOOTSTRAPS)
    for key in sorted(strata, key=str):
        counts = np.array([strata[key][d] for d in (-1,0,1)])
        sample = rng.multinomial(counts.sum(), counts/counts.sum(), size=BOOTSTRAPS)
        draws += sample[:,2] - sample[:,0]
    low, high = np.quantile(draws/n, [.025,.975])
    return dict(n=n, left_available=len(left), right_available=len(right), left_correct=correct_before,
                right_correct=correct_before+gains-losses, gains=gains, losses=losses, delta=(gains-losses)/n,
                ci_low=low, ci_high=high, w2c=gains/(n-correct_before) if n>correct_before else None,
                c2w=losses/correct_before if correct_before else None, valid_pairs=valid,
                consistency=same/valid if valid else None)


def arm_name(key):
    model, mode, loop = key
    return f"{model} / {mode}" + ("" if loop is None else f" / L{loop}")


@lru_cache(maxsize=512)
def wrong_state_target(question, cut):
    from system_one_math_audit import ATTACHMENT, execute, program
    body, hint = question.split(ATTACHMENT)
    registers, levels, target = program(body)
    state = {}
    for line in hint.splitlines():
        name, value = line.removesuffix(".").split(" = ")
        state[name] = int(value)
    return str(execute(registers, levels, cut, state)[target])


def label_sensitivity(tables, original_rows):
    native = [r for r in original_rows if r["group"]=="native_math"]
    if not any(r["item_id"] in AUDITED_LABELS or r["item_id"]==ROUNDING_ITEM for r in native):
        return
    arms = grouped(native, ARM)
    # Build each condition on exactly the items shared by all native-math arms.
    common_ids = set.intersection(*({r["item_id"] for r in rs} for rs in arms.values()))
    filters = {"official":set(),"two_label_issues":set(AUDITED_LABELS),
               "plus_brick_rounding":set(AUDITED_LABELS)|{ROUNDING_ITEM}}
    for condition,excluded in filters.items():
        for arm,sub in arms.items():
            kept=[r for r in sub if r["item_id"] in common_ids-excluded]
            if kept:
                panels=grouped(kept,("benchmark",))
                tables["label_sensitivity"].append({**dict(zip(ARM,arm)), "condition":condition,
                    "excluded_common_items":len(common_ids & excluded), "benchmarks":len(panels),
                    "macro_accuracy":mean(mean(x["ok"] for x in rs) for rs in panels.values()),
                    "common_original_items":len(common_ids),**metrics(kept)})


def summarize(rows):
    tables = defaultdict(list)
    originals = [r for r in rows if r["variant"] == "original"]
    identities = set()
    for row in rows:
        key = tuple(row[k] for k in PANEL + ARM + ("item_id",))
        if key in identities:
            raise ValueError(f"Duplicate observation {key}")
        identities.add(key)
    for panel, sub in grouped(originals, PANEL).items():
        pk = dict(zip(PANEL, panel))
        arms = grouped(sub, ARM)
        indices = {a: index_base(rs) for a,rs in arms.items()}
        common = set.intersection(*(set(idx) for idx in indices.values()))
        for a, rs in arms.items():
            meta = {**pk, **dict(zip(ARM,a))}
            tables["benchmark"].append({**meta, **metrics(rs)})
            if common:
                tables["common"].append({**meta, "available":len(rs), **metrics([indices[a][q] for q in sorted(common)])})
            for fields in [("category",), ("difficulty",), ("shape","depth")]:
                for key, block in grouped(rs, fields).items():
                    if any(x is not None for x in key):
                        tables["strata"].append({**meta, **dict(zip(fields,key)), **metrics(block)})
            errors = [r for r in rs if not r["ok"]]
            ps = [r for r in errors if r.get("probs") is not None]
            intermediates = [r for r in errors if r.get("intermediate_values") is not None and r["pred"] is not None]
            for r in rs:
                origin = r.get("distractor_origin")
                if origin is not None and (len(origin)!=len(r["choices"]) or origin[r["gold"]]!="gold"):
                    raise ValueError(f"Invalid distractor-origin annotation on {r['item_id']}")
            annotated = [r for r in errors if r.get("distractor_origin") and r["pred"] is not None]
            origins = Counter(r["distractor_origin"][r["pred"]] for r in annotated)
            for name, count in sorted(origins.items()):
                tables["distractor_errors"].append({**meta, "option_origin":name, "count":count,
                                                    "eligible_parsed_errors":len(annotated), "errors":len(errors)})
            tables["errors"].append({**meta, "n":len(rs), "errors":len(errors), "invalid":sum(r["pred"] is None for r in errors),
                "scored_errors":len(ps), "high_confidence":sum(r["probs"][r["pred"]] >= .9 for r in ps),
                "traceable_errors":len(intermediates), "intermediate_match":sum(str(r["choices"][r["pred"]]).strip() in
                {str(x).strip() for x in r["intermediate_values"]} for r in intermediates)})
        for a,b in combinations(sorted(arms,key=lambda k:(k[0],k[1],k[2] or 0)),2):
            result = paired(indices[a],indices[b],same_menu=True)
            if result:
                tables["model_pairs"].append({**pk,"left":arm_name(a),"right":arm_name(b),**result})
        for (protocol,), timed in grouped(sub, ("protocol",)).items():
            if not protocol:
                continue
            timed = [r for r in timed if r.get("latency_ms") is not None]
            comparison = {a:index_base(rs) for a,rs in grouped(timed,ARM).items()}
            if len(comparison) < 2:
                continue
            same_items = set.intersection(*(set(idx) for idx in comparison.values()))
            if not same_items:
                continue
            points = []
            for a, idx in comparison.items():
                m = metrics([idx[q] for q in sorted(same_items)])
                points.append({**pk,"protocol":protocol,"arm":arm_name(a),"n":m["n"],
                               "accuracy":m["accuracy"],"mean_ms":m["mean_ms"]})
            for point in points:
                point["frontier"] = not any(o["mean_ms"]<=point["mean_ms"] and o["accuracy"]>=point["accuracy"]
                        and (o["mean_ms"]<point["mean_ms"] or o["accuracy"]>point["accuracy"]) for o in points)
            tables["pareto"].extend(points)

    # Compute the native mathematics macro only where every participating arm has
    # predictions on the same benchmarks and the same items within each benchmark.
    native = grouped([r for r in tables["common"] if r["group"]=="native_math"], ARM)
    native_arms = {tuple(r[f] for f in ARM) for r in originals if r["group"]=="native_math"}
    if native and set(native) == native_arms:
        joint = set.intersection(*({r["benchmark"] for r in group} for group in native.values()))
        for a, block in native.items():
            block = [r for r in block if r["benchmark"] in joint]
            if block:
                tables["native_macro"].append({**dict(zip(ARM,a)), "benchmarks":" | ".join(sorted(joint)),
                    "n_benchmarks":len(joint), "n_items":sum(r["n"] for r in block), "macro_accuracy":mean(r["accuracy"] for r in block)})
    label_sensitivity(tables,originals)
    for key, sub in grouped(rows, PANEL+ARM).items():
        meta = dict(zip(PANEL+ARM,key))
        ref = index_base([r for r in sub if r["variant"]=="original"])
        variants = [r for r in sub if r["variant"]!="original"]
        option_cells = grouped([r for r in variants if r["variant"] not in ORACLE], ("variant",))
        for (variant,), cell in option_cells.items():
            changed = index_base(cell)
            comp = paired(ref,changed,same_menu=False)
            if comp:
                tables["sensitivity"].append({**meta,"variant":variant,**comp})
        oracle_cells = grouped([r for r in variants if r["variant"] in ORACLE], ("shape","depth","remaining_steps"))
        for condition, cell in oracle_cells.items():
            stage = dict(zip(("shape","depth","remaining_steps"),condition))
            by_variant = {v[0]:index_base(g) for v,g in grouped(cell,("variant",)).items()}
            if set(by_variant)==ORACLE:
                triads=set.intersection(*(set(d) for d in by_variant.values()))
                checked=matched=0
                for q in sorted(triads):
                    counts=[d[q].get("input_tokens") for d in by_variant.values()]
                    if all(isinstance(t,int) and t>0 for t in counts):
                        checked+=1
                        matched+=len(set(counts))==1
                    wrong = by_variant["wrong"][q]
                    if q in ref and wrong.get("cut") is not None and wrong["benchmark"]=="RegisterMod10-D46":
                        implied = wrong_state_target(wrong["question"], wrong["cut"])
                        if implied == wrong["choices"][wrong["gold"]]:
                            raise ValueError(f"Incorrect intervention preserves the original answer on {q}")
                        offered = implied in wrong["choices"]
                        item = {**meta, **stage, "base_id":q, "cut":wrong["cut"],
                                "wrong_state_implies":implied, "offered":offered}
                        for name, index in {"original":ref, **by_variant}.items():
                            response = index[q]
                            if response["choices"] != wrong["choices"]:
                                raise ValueError(f"Oracle menus differ on {q}")
                            pred = response["pred"]
                            item[name+"_selected_implied"] = (pred is not None and response["choices"][pred]==implied) if offered else None
                            item[name+"_parsed"] = pred is not None
                        tables["oracle_counterfactual"].append(item)
                tables["oracle_lengths"].append({**meta,**stage,"triads":len(triads),
                    "observed_input_tokens":checked,"token_length_matched":matched})
            for v, idx in by_variant.items():
                tables["oracle"].append({**meta,**stage,"variant":v,**metrics(list(idx.values()))})
            for v,idx in {"original":ref, **by_variant}.items():
                if "oracle" not in by_variant or v=="oracle":
                    continue
                comp = paired(idx, by_variant["oracle"],same_menu=True)
                if comp:
                    tables["oracle_pairs"].append({**meta,**stage,"left":v,"right":"oracle",**comp})
    return tables


def save_csv(path, rows):
    fields = list(dict.fromkeys(f for r in rows for f in r))
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f,fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def figures(out, tables):
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    assets = []
    depth_rows = [r for r in tables["strata"] if r.get("depth") is not None]
    for (dataset, shape), rs in grouped(depth_rows, ("benchmark","shape")).items():
        valid = [k for k in ("accuracy","confidence","mean_ms") if any(r[k] is not None for r in rs)]
        fig,axes = plt.subplots(1,len(valid),figsize=(4*len(valid),4),squeeze=False,layout="constrained")
        for a, block in grouped(rs,ARM).items():
            for ax, val in zip(axes[0],valid):
                series = sorted((r["depth"],r[val]) for r in block if r[val] is not None)
                if series:
                    ax.plot(*zip(*series),marker="o",label=arm_name(a))
        for ax, val in zip(axes[0],valid):
            ax.set(xlabel="Dependency depth", ylabel={"accuracy":"Accuracy","confidence":"Mean choice confidence","mean_ms":"Mean latency (ms)"}[val])
            ax.set_xticks(sorted({r["depth"] for r in rs}))
            if val != "mean_ms":
                ax.set_ylim(0,1.04)
        fig.suptitle(f"{dataset} | {shape or 'all'}\nLatency trends are within each series; devices and deployment differ.",fontsize=11)
        handles, labels = axes[0,0].get_legend_handles_labels()
        fig.legend(handles,labels,loc="outside lower center",ncols=2,fontsize=7)
        name = f"depth_{len(assets)+1}.png"
        fig.savefig(out/name,dpi=160)
        plt.close(fig)
        assets.append((f"深度曲线 · {dataset} · {shape or '全部'}",name))
    for (dataset,protocol), rs in grouped(tables["pareto"], ("benchmark","protocol")).items():
        fig,ax = plt.subplots(figsize=(7,4.3),layout="constrained")
        frontier = sorted((r["mean_ms"],r["accuracy"]) for r in rs if r["frontier"])
        ax.plot(*zip(*frontier),color="0.6",lw=1)
        for r in rs:
            ax.scatter(r["mean_ms"],r["accuracy"],label=r["arm"],s=55,marker="o" if r["frontier"] else "x")
        ax.set(xlabel="Mean latency (ms)",ylabel="Accuracy",title=f"{dataset} (n={rs[0]['n']})")
        ax.legend(frameon=False,fontsize=7,bbox_to_anchor=(1.01,1),loc="upper left")
        name=f"pareto_{len(assets)+1}.png"
        fig.savefig(out/name,dpi=160)
        plt.close(fig)
        assets.append((f"Pareto · {dataset} · {protocol}",name))
    return assets


def write_report(rows, out, title):
    out.mkdir(parents=True, exist_ok=True)
    tables=summarize(rows)
    links = []
    descriptions = {"benchmark":"各面板全部原题", "common":"各面板同题交集", "native_macro":"原生数学共同面板宏平均",
        "strata":"类别、难度和结构深度", "model_pairs":"模型、推理模式与循环预算配对差",
        "oracle":"各切面正确率", "oracle_pairs":"正确状态相对三类对照", "sensitivity":"选项扰动前后配对差",
        "errors":"错误标签与可判定分母", "pareto":"同计时协议的准确率与延迟前沿",
        "label_sensitivity":"去除来源标注异常后的数学成绩", "oracle_lengths":"实测各模型输入的三类提示长度",
        "distractor_errors":"开放题转换中选中错误选项的构造来源",
        "oracle_counterfactual":"探索性复算：错误状态若被采用时的最终数字及四个条件的实际选择"}
    for name, data in tables.items():
        if data:
            save_csv(out/f"{name}.csv",data)
            links.append(f"[{descriptions[name]}]({name}.csv)")
    assets = figures(out,tables)
    blocks=[f"# {title}",f"纳入 {len(rows):,} 条逐题记录。表内模型在每个面板使用共同原题。"
            "可比较范围会随已提交的模型和题目而变。原生数学宏平均对共同 benchmark 等权。"]
    for (group,), rs in grouped(tables["common"],("group",)).items():
        label={"native_math":"原生数学选择题","converted_math":"开放题转固定候选","controlled":"可控程序","control":"非数学对照"}.get(group,group)
        blocks.append(f"## {label}")
        for (mode,), cells in grouped(rs,("mode",)).items():
            blocks.append(f"### {mode}")
            table=["| 任务 | 模型 | 循环 | 同题数 | 正确 | 准确率（Wilson 95%） | 无效 |",
                   "|---|---|---:|---:|---:|---|---:|"]
            for r in sorted(cells,key=lambda r:(r["benchmark"],-r["accuracy"],r["model"],r["loop"] or 0)):
                table.append(f"| {r['benchmark']} | {r['model']} | {r['loop'] or '—'} | {r['n']} | {r['correct']} | "
                        f"{r['accuracy']:.1%} [{r['ci_low']:.1%}, {r['ci_high']:.1%}] | {r['invalid']} |")
            blocks.append("\n".join(table))
    if tables["label_sensitivity"]:
        blocks.extend(["## 来源标注的敏感性",
            "主分数保留官方答案。补充复算排除 AQuA-RAT/65（四个字母可编码十类，官方选十个字母）和 "
            "TAL-SCQ5K-EN/f70d…（两人追平的月份为次年六月，候选无六月）。第三档再排除 MathQA/57，"
            "体积比约为 237.037，官方答 237，若要求整砖则至少 238 块。三档使用共同题池，按剩余样本重算各 benchmark "
            "后等权平均，CSV 同时给出剩余题的微平均。其余原始数据的标签仍可能含噪声。[分母、逐模型分数与完整指标](label_sensitivity.csv)"])
    if tables["oracle_counterfactual"]:
        blocks.extend(["## 错误状态隐含答案的探索性复算",
            "对每道 D46 题及每个干预切面，将错误提示中的寄存器值代入剩余程序并计算其最终数字。"
            "仅在该数字出现在原候选集时，比较原题、正确、错误和无关状态下模型选中它的频率。"
            "未解析的输出计为未选中，各条件均保留解析标记。相同基础题可能贡献多个切面。"
            "[逐题反事实数字、可选标记和四个条件](oracle_counterfactual.csv)"])
    blocks.extend(["## 统计口径",
        "准确率包含生成后无法解析的答案，计为错。随机基线按题取 1/K 后求平均。机会校正准确率为 (accuracy − chance)/(1 − chance)。"
        "候选概率可用时计算 NLL（自然对数，概率下限 10⁻¹⁵）、多类 Brier（各选项平方误差求和）和 10 个等宽箱的 ECE。"
        "confidence 取所选候选概率，gold_probability 取正确候选概率。异常高置信错误以所选项概率 ≥ 0.9 标记。",
        "差值均为右列减左列，按基础题配对，在题型、深度及已提供的面板分层中重采样 10,000 次（种子 20261203）。"
        "区间为单项 bootstrap 百分位区间。原本正确或错误的题数分别是对改错率、错改对率的分母。"
        "一致率比较稳定候选身份，分母为两端都解析成功的题数。中间值命中表示所选值出现在目标祖先状态中，可能有偶然匹配。",
        "Pareto 在同 benchmark、同计时协议且有耗时记录的共同原题上计算。serial_service_qps 为单请求串行工作量除以累计推理耗时，"
        "不含加载、预热、写盘或请求间停顿。峰值显存取实测最大值。"
        "表中的缺项表示该指标缺少对应观测。分布、显存和耗时样本数见明细。",
        "## 逐表明细", " · ".join(links)])
    if assets:
        blocks.extend(["## 图", "\n\n".join(f"[{desc}]({name})" for desc,name in assets)])
    (out/"report.md").write_text("\n\n".join(blocks)+"\n",encoding="utf-8")
    return tables


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--predictions",type=Path,nargs="+",required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--title",default="System One 数学评测逐题统计")
    args=p.parse_args()
    rows=[]
    manifest=[]
    for path in args.predictions:
        before=len(rows)
        for line_no,r in enumerate(records(path),1):
            try:
                rows.append(check(r))
            except (ValueError,KeyError,TypeError) as e:
                raise ValueError(f"{path}:{line_no}: {e}") from e
        manifest.append({"file":str(path),"rows":len(rows)-before,"sha256":hashlib.sha256(path.read_bytes()).hexdigest()})
    if not rows:
        p.error("No prediction records")
    write_report(rows,args.out,args.title)
    (args.out/"inputs.json").write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding="utf-8")


if __name__=="__main__":
    main()
