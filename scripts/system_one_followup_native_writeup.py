"""Render the four-model independent native-math confirmation report from completed scores."""
import csv
import json
from collections import Counter

from system_one_followup_common import DATA, RESULT, ROOT, sha


OUT = RESULT / "e3"
OLD = ROOT / "results/system_one_math_20261203/rankings"
MODELS = {"clef": ("Clef-27B", "clef27"), "clef-flash": ("Clef-Flash", "clef_flash"),
          "kev-27b": ("Kev-27B", "kev27"), "kev-9b": ("Kev-9B", "kev9")}
PANELS = {"all": "原始确认题", "exclude_known_author_overlap": "仅剔除作者套件重题",
          "exclude_project_history": "仅剔除旧项目实测题", "exclude_verified_key_issues": "仅剔除核实的评分问题",
          "strict": "联合严格口径", "strict_all_flags": "联合宽口径"}
MAIN_PANELS = ("all", "strict", "strict_all_flags")
DOMAINS = {"AQuA-RAT": "AQuA-RAT", "MathQA": "MathQA", "SAT-Math": "SAT 数学", "TAL-SCQ5K-EN": "TAL-SCQ5K 英文",
           "MMLU-elementary_mathematics": "MMLU 初等数学", "MMLU-high_school_mathematics": "MMLU 高中数学",
           "MMLU-high_school_statistics": "MMLU 高中统计", "MMLU-college_mathematics": "MMLU 大学数学",
           "MMLU-abstract_algebra": "MMLU 抽象代数", "MMLU-Pro-Math": "MMLU-Pro 数学"}


def csv_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def table(header, values):
    def row(fields):
        return "| " + " | ".join(map(str, fields)) + " |"
    return "\n".join([row(header), row(["---"] * len(header)), *[row(a) for a in values]])


def pct(x):
    return f"{100*float(x):.1f}%"


def pp(x):
    return f"{100*float(x):+.2f}"


def ci(lo, hi):
    return f"[{pp(lo)}, {pp(hi)}]"


def label(pair):
    return f"{MODELS[pair[0]][0]} − {MODELS[pair[1]][0]}"


def direction(lo, hi):
    if lo > 0:
        return "前者较高"
    if hi < 0:
        return "后者较高"
    return "方向未定"


def margin(lo, hi, limit):
    if -limit < lo and hi < limit:
        return "位于等效区间内"
    if lo > limit:
        return f"前者高出超过 {100*limit:g} pp"
    if hi < -limit:
        return f"后者高出超过 {100*limit:g} pp"
    return "未确认等效或超界"


def historical():
    def official(r):
        return r["panel"] == "core" and r["family"] == "decision" and r["condition"] == "official"
    ranks = {r["model"]:r for r in csv_rows(OLD/"rankings.csv") if official(r) and r["model"] in MODELS}
    pairs = {}
    for r in csv_rows(OLD/"paired_rankings.csv"):
        if not official(r):
            continue
        left, right = (r[k].split("/")[0] for k in ("left", "right"))
        if left not in MODELS or right not in MODELS:
            continue
        # Legacy table encodes right-minus-left.
        d,lo,hi = (float(r[k]) for k in ("macro_delta","ci_low","ci_high"))
        pairs[right,left] = d,lo,hi
        pairs[left,right] = -d,-hi,-lo
    if set(ranks) != set(MODELS) or {int(r["n"]) for r in ranks.values()} != {319}:
        raise ValueError("Historical four-model comparison no longer matches the 319-item decision panel")
    return ranks,pairs


def hardware(model, folder):
    config = json.loads((folder/"config.json").read_bytes())
    done = json.loads((folder/"complete.json").read_bytes())
    pred = folder/"predictions.jsonl"
    if done["sha256"] != sha(pred) or int(done["rows"]) != 1815 or config["model"] != model:
        raise ValueError(f"Invalid completed run {folder}")
    protocols = Counter()
    batches = Counter()
    with pred.open(encoding="utf8") as stream:
        for line in stream:
            r = json.loads(line)
            protocols[r["protocol"]] += 1
            size = r.get("batch_size", config.get("batch_size"))
            if size is not None:
                batches[int(size)] += 1
    readable = "；".join(p.replace("|", "\\|") + f"（{n} 题）" for p,n in sorted(protocols.items()))
    sizes = "、".join(map(str,sorted(batches))) if batches else "未记录"
    return MODELS[model][0], config["revision"][:12], sizes, readable


def main():
    manifest = json.loads((DATA/"native_manifest.json").read_bytes())
    filters = json.loads((OUT/"confirm_filters.json").read_bytes())
    supplement = json.loads((OUT/"audit_supplement.json").read_bytes())
    if filters["panel_sha256"] != sha(DATA/"native_holdout.jsonl") or filters["audit_sha256"] != sha(OUT/"audit_supplement.json"):
        raise ValueError("Audit or frozen panel differs from registered subset definitions")
    ranks = {(r["panel"],r["model"]):r for r in csv_rows(OUT/"rankings.csv")}
    pairs = {(r["panel"],r["first"],r["second"]):r for r in csv_rows(OUT/"paired.csv")}
    domains = {(r["panel"],r["benchmark"],r["model"]):r for r in csv_rows(OUT/"domains.csv")}
    primary = [tuple(p) for p in manifest["primary_contrasts"]]
    secondary = [(a,b) for t,a,b in pairs if t=="all" and (a,b) not in primary]
    limit = manifest["decision_margin_pp"]/100
    if len(primary)!=2 or len(secondary)!=2 or set(filters["retained"])!=set(PANELS):
        raise ValueError("Unexpected experiment design")
    for panel,n in filters["retained"].items():
        for model in MODELS:
            row = ranks[panel,model]
            counts = [domains[panel,d,model] for d in DOMAINS]
            if sum(int(d["n"]) for d in counts) != int(row["n"]) or int(row["n"]) != n or sum(int(d["correct"]) for d in counts) != int(row["correct"]):
                raise ValueError(f"Domain and panel denominators differ: {model} {panel}")
    blocks = ["# 第 3 项　四个决策模型的独立数学确认",
              "在与发现面板题号、规范化题干均不相交的 1,815 道原生选择题上复测两个预先指定的家族内规模对比。下列差值均为前者减后者，单位为百分点（pp）。"]
    for pair in primary:
        r = pairs["all",*pair]
        lo,hi = float(r["family97_5_low"]),float(r["family97_5_high"])
        if 0 < lo < limit < hi:
            judgement = f"区间排除零，但横跨 +{100*limit:g} pp，尚不能确定优势是否超过预定门槛。"
        else:
            judgement = f"方向判定为{direction(lo,hi)}；按预定 ±3 pp 界限，{margin(lo,hi,limit)}。"
        blocks.append(f"**{label(pair)}** 的十域宏平均差为 **{pp(r['macro_delta'])} pp**，调整后的 97.5% 区间为 {ci(lo,hi)} pp。{judgement}")
    for pair in primary:
        strict = pairs["strict",*pair]
        wide = pairs["strict_all_flags",*pair]
        lo,hi = float(strict["family97_5_low"]),float(strict["family97_5_high"])
        blocks.append(f"剔除已知暴露及核实的评分问题后，{label(pair)} 的差值为 {pp(strict['macro_delta'])} pp，调整区间 {ci(lo,hi)} pp，{direction(lo,hi)}。扩大到全部外部标记后为 {pp(wide['macro_delta'])} pp。")
    blocks.extend(["## 全样本与敏感性分析",
       "宏平均先计算每个基准的准确率，再对十个基准等权平均。微平均按实际题数加权。括号内为宏平均的逐项 95% 区间。严格口径统一剔除 34 道作者套件重题、185 道旧项目实测 AQuA 题和 6 道核实的错键或缺条件题；宽口径用全部 11 道外部标记替换这 6 道。原始计分沿用冻结题库金标。"])
    score_rows = []
    for panel in MAIN_PANELS:
        for model in sorted(MODELS,key=lambda m:-float(ranks[panel,m]["macro"])):
            r = ranks[panel,model]
            score_rows.append((PANELS[panel],MODELS[model][0],f"{r['correct']}/{r['n']}",pct(r["micro"]),
                               f"{pct(r['macro'])} [{pct(r['ci95_low'])}, {pct(r['ci95_high'])}]"))
    blocks.append(table(["面板","模型","答对／题数","微平均","宏平均及 95% 区间"],score_rows))
    blocks.extend(["## 家族内主要比较",
       "每个基准内以同一道题为单位对四模型一起重采样，保持配对和十域等权。冻结种子 20261204，共 10,000 次。每个面板对两个主要比较使用 Bonferroni 调整后的双侧 97.5% 百分位区间；主判定取全样本，其他面板衡量结论对剔除规则的敏感程度。差异方向由区间能否排除零判定。只有整个调整区间严格落入 (−3, +3) pp 才支持预定等效标准。"])
    primary_rows = []
    for panel,n in filters["retained"].items():
        for pair in primary:
            r = pairs[panel,*pair]
            lo,hi = float(r["family97_5_low"]),float(r["family97_5_high"])
            if (r["within_3pp"] == "True") != (-limit < lo and hi < limit):
                raise ValueError("Margin field differs from registered interval rule")
            primary_rows.append((PANELS[panel],n,label(pair),f"{r['gain']}/{r['loss']}",pp(r["macro_delta"]),ci(lo,hi),margin(lo,hi,limit)))
    blocks.append(table(["面板","题数","比较","仅前者对／仅后者对","宏差 pp","调整区间 pp","±3 pp 判定"],primary_rows))
    history_only = pairs["exclude_project_history","clef","clef-flash"]
    blocks.append(f"对 Clef 家族，仅排除 185 道旧项目实测 AQuA 题时，宏差为 {pp(history_only['macro_delta'])} pp。各口径使用同样的计分方法；差值变化体现所保留题目的构成，无法据此判定模型预训练是否见过这些题。")
    blocks.extend(["## 四模型分科表现",
       "表内为完整确认集上的答对数与分母。联合严格剔除后，四模型在 AQuA-RAT 上只剩 29 道共同题，该科在十域宏平均中仍占 10%。"])
    blocks.append(table(["基准",*[MODELS[m][0] for m in MODELS],"严格口径题数"],
        [(title,*[f"{domains['all',d,m]['correct']}/{domains['all',d,m]['n']}" for m in MODELS],domains["strict",d,"clef"]["n"]) for d,title in DOMAINS.items()]))
    blocks.extend(["## 与发现面板对照",
       "先前排行榜使用 319 道跨模型共同题，本次使用未进入发现面板的题。旧面板各基准约 32 题，本次各科分母不同，两者都按基准等权。旧结果的区间为逐项 95%；下表确认列保留预定的 97.5% 调整区间。"])
    old, old_pairs = historical()
    blocks.append(table(["模型","旧 319 题答对","旧宏平均","新 1,815 题答对","新宏平均"],
       [(MODELS[m][0],old[m]["correct"],pct(old[m]["macro_accuracy"]),ranks["all",m]["correct"],pct(ranks["all",m]["macro"])) for m in MODELS]))
    old_diff = []
    for pair in primary:
        d,lo,hi = old_pairs[pair]
        r = pairs["all",*pair]
        old_diff.append((label(pair),pp(d),ci(lo,hi),pp(r["macro_delta"]),ci(r["family97_5_low"],r["family97_5_high"])))
    blocks.append(table(["比较","发现宏差 pp","旧 95% 区间","确认宏差 pp","新调整区间"],old_diff))
    blocks.extend(["## 探索性跨家族比较","这两个差值用逐项 95% 区间，另列于家族内主要判定之后。"])
    blocks.append(table(["面板","比较","宏差 pp","逐项 95% 区间 pp"],
        [(PANELS[t],label((a,b)),pp(pairs[t,a,b]["macro_delta"]),ci(pairs[t,a,b]["ci95_low"],pairs[t,a,b]["ci95_high"]))
         for t in MAIN_PANELS for a,b in secondary]))
    blocks.extend(["## 暴露核对与运行条件",
       f"旧项目中的 {len(supplement['historical_overlap_ids'])} 道重复有完整五选推理记录。作者公开套件有 {len(supplement['author_suite_overlap_ids'])} 道开发、校准候选池或锁定测试重合，已核查的 Kev 训练来源精确命中 {len(supplement['exact_training_suite_overlap_ids'])} 道。两种暴露的用途不同，源模型预训练覆盖未知。外部 MMLU-Redux 对接的 353 题中有 11 题被标记，严格口径采纳独立复核确定的 4 道错键和 2 道缺条件题。完整确认与此前探索题不重叠；本次第 2 项的 600 道原生题均在本次第 3 项内。",
       "四个模型在相同菜单、选项顺序和原金标上使用官方决策概率的最大项。下表的批量是日志中实际出现的请求批大小，最后一批可以较小。硬件、模型骨干、训练和部署协议可能同时变化，准确率差描述所评权重和实测协议。跨部署延迟不作模型效率排序。"])
    blocks.append(table(["模型","发布提交","记录批大小","逐题运行协议"],[hardware(m,OUT/folder) for m,(_,folder) in MODELS.items()]))
    parity_rows = []
    for m in ("clef", "kev-27b"):
        parity = json.loads((OUT/"parity64"/MODELS[m][1]/"comparison.json").read_bytes())
        lo,hi = parity["disagreement_wilson95"]
        parity_rows.append((MODELS[m][0],f"{parity['changed']}/{parity['n']}",f"{pct(lo)}–{pct(hi)}",
                            f"{parity['batch8_correct']} → {parity['singleton_correct']}",f"{parity['maximum_absolute_difference']:.5f}"))
    blocks.extend(["两档 27B 各自在原有物理设备上，对同一批预先冻结的 64 道题重新执行单题推理。正式结果沿用批量 8。下表区间反映 64 题的首选分歧率，不能直接外推为全题库的精度差。",
        table(["模型","首选改变","分歧率 Wilson 95% 区间","批量 8 → 单题答对数","最大候选概率差"],parity_rows),
        "[同卡复测协议、逐题分歧与配置核验](parity64/report.md)"])
    blocks.append("[冻结确认集](../../../data/processed/system_one_followup_20261204/native_manifest.json) · [六套排除清单](confirm_filters.json) · [逐题出处与错键说明](audit_supplement.md) · [原始发现报告](../../../reports/SYSTEM_ONE_MATH_BENCHMARK_20261203.md) · [模型成绩](rankings.csv) · [配对差及区间](paired.csv) · [分科成绩](domains.csv) · [配对题目记录](paired_items.csv)")
    (OUT/"report.md").write_text("\n\n".join(blocks)+"\n",encoding="utf8")


if __name__ == "__main__":
    main()
