"""Rebuild the SanSi budget appendix from the completed native prediction files."""
import csv
import json
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
RESULT = ROOT / "results/system_one_math_20261203"
RUNS = RESULT / "new"
DIAG = RESULT / "diagnostics/sansi_hardware/sansi14_native320_probe"
DOC = ROOT / "reports/SYSTEM_ONE_MATH_SANSI_20261203.md"


def records(folder):
    return [json.loads(x) for x in (folder/"predictions.jsonl").read_bytes().splitlines()]


def table(path):
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def math(rows):
    return {r["item_id"]: r for r in rows if r["group"] == "native_math" and r["variant"] == "original"}


def choice(r, t):
    p = r["loop_probabilities"][t-1]
    return p.index(max(p))


def pair(a, t, b, u):
    """Paired bootstrap of question accuracy differences within each benchmark."""
    keys = sorted(a.keys() & b.keys())
    values = {}
    gains = losses = flips = 0
    max_delta = 0.
    for k in keys:
        l, r = a[k], b[k]
        if any(l[f] != r[f] for f in ("question","choices","option_ids","gold","benchmark")):
            raise ValueError("Question identity mismatch")
        x, y = choice(l,t), choice(r,u)
        d = int(y == r["gold"]) - int(x == l["gold"])
        values.setdefault(l["benchmark"], []).append(d)
        gains += d > 0
        losses += d < 0
        flips += x != y
        max_delta = max(max_delta, *(abs(p-q) for p,q in zip(
            l["loop_probabilities"][t-1], r["loop_probabilities"][u-1], strict=True)))
    rng = np.random.default_rng(20261203)
    draws = np.zeros(10000)
    for v in values.values():
        ds = np.array(v)
        draws += ds[rng.integers(len(v), size=(10000,len(v)))].sum(axis=1)
    ci = np.quantile(draws * (100/len(keys)), [.025,.975])
    return len(keys), gains, losses, flips, max_delta, "[{:+.1f}, {:+.1f}]".format(*ci)


def pct(x):
    return f"{100 * float(x):.1f}%"


def conditional(row, event, denominator):
    if not row[event]:
        return "—"
    n, den = int(row[event]), int(row[denominator])
    return f"{n}/{den} ({pct(n/den)})" if den else "0/0"


def main():
    names = ["14", "26"]
    labels = ["1.4B","2.6B"]
    cores = [records(RUNS/f"sansi{k}_core") for k in names]
    local = [records(RUNS/f"sansi{k}") for k in names]
    baseline = [records(RUNS/f"ouro{k}") for k in names]
    probe = records(DIAG)
    if [len(x) for x in cores+local+baseline+[probe]] != [800,800,139,139,139,139,320]:
        raise ValueError("The appendix needs both completed core/compact panels and the diagnostic rerun")
    visible = [math(c) for c in cores]
    shared_gpu = math(probe)
    groups = [table(RUNS/f"sansi{k}_core/loops.csv") for k in names]
    lat = [table(RUNS/f"sansi{k}_budget/budget_latency.csv") for k in names]
    lines = []
    add = lines.append
    add("# SanSi 的循环预算、原始 Ouro 对照与硬件复核\n")
    add("原生数学 320 题上，SanSi-1.4B 从第 1 轮的 91 题正确升至第 8 轮的 163 题，SanSi-2.6B 从 122 题升至 185 题。继续增加循环的收益依任务而变。2.6B 在数学题的第 6 轮答对 196 题，到第 8 轮降至 185 题；在 120 道程序可核验的寄存器算术原题上，第 6 至 8 轮从 49 题升至 52 题。\n")
    add("![各循环原生数学准确率、受控算术准确率及同机实测延迟](../results/system_one_math_20261203/sansi_loop_budgets.png)\n")
    add("## E4 每一轮改变了多少答案\n")
    add("核心面板每个原生数学基准各取 32 道原题，合计 320 道。表中采用发布数据的原标注。每个模型沿同一条八轮前向轨迹读出八个选项分布。错改对的分母是上一轮答错的题数，对改错的分母是上一轮答对的题数。两列均比较相邻两轮。[1.4B 分组结果](../results/system_one_math_20261203/new/sansi14_core/loops.csv) · [2.6B 分组结果](../results/system_one_math_20261203/new/sansi26_core/loops.csv)\n")
    for label, g in zip(labels, groups):
        add(f"### SanSi-{label}\n")
        add("| 循环 | 答对数 / 320 | 准确率 | 正确选项平均概率 | 错改对 | 对改错 |")
        add("|---:|---:|---:|---:|---:|---:|")
        for r in g:
            if (r["level"],r["stratum"],r["variant"]) != ("group","native_math","original"):
                continue
            add(f"| {r['loop']} | {r['correct']} | {pct(r['accuracy'])} | {float(r['mean_p_gold']):.3f} | "
                f"{conditional(r,'adjacent_w2c','previous_wrong')} | {conditional(r,'adjacent_c2w','previous_correct')} |")
        add("")
    add("以下区间在各基准内部按原题配对重采样 10,000 次，种子为 20261203。中间轮次的最高观察值来自本面板，属于事后观察。\n")
    add("| 模型与轮次 | 正确率差，百分点 | 配对 95% 区间 |")
    add("|---|---:|---:|")
    for i,t,u in [(0,1,8),(1,1,8),(0,5,8),(1,6,8)]:
        n,g,l,_,_,ci = pair(visible[i],t,visible[i],u)
        add(f"| {labels[i]} · 第 {t} → {u} 轮 | {(g-l)*100/n:+.1f} | {ci} |")
    add("")
    add("### 受控算术的任务形态\n")
    add("| 任务形态及深度 | 原题数 | 1.4B 第 1 / 4 / 8 轮答对 | 2.6B 第 1 / 4 / 8 轮答对 |")
    add("|---|---:|---:|---:|")
    for shape,depth in sorted({(r["shape"],r["depth"]) for r in cores[0] if r["group"]=="controlled"}):
        counts = []
        for source in cores:
            selected = [r for r in source if r["group"]=="controlled" and r["variant"]=="original"
                        and r["shape"]==shape and r["depth"]==depth]
            counts.append(" / ".join(str(sum(choice(r,t)==r["gold"] for r in selected)) for t in [1,4,8]))
        add(f"| {shape} · {depth} | {len(selected)} | {counts[0]} | {counts[1]} |")
    add("")
    add("### 循环的实际成本\n")
    add("两档模型均在同一台 RTX 3070 Laptop 8 GiB 上运行，BF16、batch 1。固定 16 道共同输入，每个基准一条，先按每个预算预热一次，再随机排列题目和预算。计时包括编码、前向和 CPU 取回，CUDA 在两端同步。每一档都真实执行了 1 至 8 轮；这 16 题在两档模型上的全部独立预算读出与对应八轮轨迹概率的最大绝对差均为 0。图表中的 P95 来自每个预算 16 次请求，精度受样本数限制。[1.4B 耗时原始记录](../results/system_one_math_20261203/new/sansi14_budget/budget_measurements.jsonl) · [2.6B 耗时原始记录](../results/system_one_math_20261203/new/sansi26_budget/budget_measurements.jsonl)\n")
    add("| 循环 | 1.4B P50 / P95，ms | 2.6B P50 / P95，ms | 1.4B / 2.6B 骨干层调用次数 |")
    add("|---:|---:|---:|---:|")
    for i,(a,b) in enumerate(zip(*lat,strict=True),1):
        add(f"| {i} | {float(a['p50_ms']):.0f} / {float(a['p95_ms']):.0f} | "
            f"{float(b['p50_ms']):.0f} / {float(b['p95_ms']):.0f} | {24*i} / {48*i} |")
    add("")
    add("层调用次数是共享骨干层数乘以循环数。编码、读出头和内存访问也占用时间。报告用实际层调用量描述计算预算，FLOPs 未实测。\n")
    peak = [max(json.loads(line)["peak_mib"] for line in
                (RUNS/f"sansi{k}_budget/budget_measurements.jsonl").read_bytes().splitlines()) for k in names]
    add(f"在这 128 次独立计时请求中，PyTorch 记录的显存分配峰值为 1.4B 的 {peak[0]:,.0f} MiB 和 2.6B 的 {peak[1]:,.0f} MiB，包含常驻模型权重。两档分别抽一题与官方决定接口逐轮逐选项对照，最大概率绝对差均为 0。"
        "[1.4B 原生接口核验](../results/system_one_math_20261203/new/sansi14/native_parity.json) · [2.6B 原生接口核验](../results/system_one_math_20261203/new/sansi26/native_parity.json)\n")
    add("## E5 相同 Ouro 骨干能做到什么\n")
    add("在同一台 RTX 3070 上，原始 Ouro 与 SanSi 各运行了完整 139 条紧凑面板。下表只取其中 40 道相同的原生数学题。Ouro 使用原始 LM head 的空格前缀字母 logits，逐轮在候选槽位上归一化。两者共用 SanSi 发布的提示格式。Ouro 发布配置默认 4 轮，5–8 轮属于扩展预算。SanSi 的 LoRA、读出校正与温度共同参与比较。[Ouro 1.4B 逐题预测](../results/system_one_math_20261203/new/ouro14/predictions.jsonl) · [Ouro 2.6B 逐题预测](../results/system_one_math_20261203/new/ouro26/predictions.jsonl)\n")
    add("| 循环 | Ouro-1.4B | SanSi-1.4B | Ouro-2.6B | SanSi-2.6B |")
    add("|---:|---:|---:|---:|---:|")
    for t in range(1,9):
        counts=[sum(choice(r,t)==r["gold"] for r in math(s).values()) for s in (baseline[0],local[0],baseline[1],local[1])]
        add("| "+str(t)+" | "+" | ".join(str(x)+"/40" for x in counts)+" |")
    add("")
    for i,label in enumerate(labels):
        n,g,l,_,_,ci=pair(math(baseline[i]),8,math(local[i]),8)
        add(f"- {label} 第 8 轮，在换用 SanSi 后 {g} 题从错变对、{l} 题从对变错，净差 {(g-l)*100/n:+.1f} 个百分点，配对 95% 区间 {ci}。")
    add("")
    add("## 同一权重在两种运行环境下的复核\n")
    add("核心运行采用 1.4B 在 RTX 3070 Laptop / PyTorch 2.5.1+cu121，2.6B 在 RTX 3090 / PyTorch 2.6.0+cu124。两边均使用 Transformers 4.57.1、PEFT 0.21.0。额外将 1.4B 的全部 320 道原生数学原题放到 2.6B 核心运行的同一张 RTX 3090 GPU2，保持同一套软件、模型修订、完全相同的题面及提示。2.6B 的硬件复核使用两侧已有的 139 条共有输入。两个环境同时改变了 GPU、驱动/软件路径；这些差异不能单独归因于某个组件。[1.4B 同卡复核配置](../results/system_one_math_20261203/diagnostics/sansi_hardware/sansi14_native320_probe/config.json) · [2.6B 共有输入逐轮差异](../results/system_one_math_20261203/new/sansi26_core/hardware_overlap.csv)\n")
    add("| 循环 | 1.4B 3070 → 3090，翻转 / 320 | 1.4B 两环境答对数 | 2.6B 3070 → 3090，翻转 / 40 原生数学 | 2.6B 两环境答对数 |")
    add("|---:|---:|---:|---:|---:|")
    small = math(local[1])
    for t in range(1,9):
        counts=[]
        for a,b in ((visible[0],shared_gpu),(small,visible[1])):
            ks=sorted(a.keys()&b.keys())
            counts.extend([str(sum(choice(a[k],t)!=choice(b[k],t) for k in ks)),
                           " / ".join(str(sum(choice(m[k],t)==m[k]["gold"] for k in ks)) for m in (a,b))])
        add("| "+str(t)+" | "+" | ".join(counts)+" |")
    add("")
    small_all = {r["item_id"]:r for r in local[1]}
    large_all = {r["item_id"]:r for r in cores[1]}
    for label, a, b, panel in ((labels[0],visible[0],shared_gpu,"原生数学原题"), (labels[1],small_all,large_all,"共有输入")):
        n,g,l,flips,delta,ci = pair(a,8,b,8)
        add(f"- {label} 的 {n} 条{panel}，换到 3090 后第 8 轮有 {flips} 条首选变化，{g} 条由错变对，{l} 条由对变错。单个选项概率的最大绝对变化为 {delta:.4f}。")
    add("")
    n,g,l,flips,_,ci = pair(shared_gpu,8,visible[1],8)
    add(f"在同一张 3090 上，第 8 轮从 1.4B 换为 2.6B，{n} 题中 {flips} 题首选变化，其中 {g} 题由错变对，{l} 题由对变错。准确率差 {(g-l)*100/n:+.1f} 个百分点，配对 95% 区间 {ci}。该结果仍同时包含骨干深度、参数规模及原生后训练的差别。[同卡逐轮配对结果](../results/system_one_math_20261203/diagnostics/sansi_hardware/size_same_gpu.csv)\n")
    add("## 复算与复跑\n")
    add("从项目根目录执行以下命令，可用现有输出重建图和本附录。程序需要 Python、NumPy 和 Matplotlib。\n")
    add('''```bash
R=results/system_one_math_20261203
for SIZE in 14 26; do
  python scripts/system_one_math_sansi.py summarize --input "$R/new/sansi${SIZE}_core/predictions.jsonl" --out "$R/new/sansi${SIZE}_core/loops.csv"
done
python scripts/system_one_math_sansi.py figure --core "$R/new/sansi14_core" "$R/new/sansi26_core" --timing "$R/new/sansi14_budget" "$R/new/sansi26_budget" --out "$R/sansi_loop_budgets.png"
python scripts/system_one_math_sansi_report.py
```''')
    add("\n以下示例重跑 1.4B 的核心推理、独立计时和原始 Ouro。先在独立环境安装 SanSi 运行依赖，将官方仓库固定至 `a8ad5e6f4059b21a9c23cb77b7ef428b679ad120` 并把仓库根目录加入 `PYTHONPATH`。示例使用两个不可变权重快照的本地路径；两档 SHA 均记录在模型登记中。[模型登记](SYSTEM_ONE_MATH_MODELS.md) · [官方加载和决策代码](https://github.com/minnesotanlp/Sansi/blob/a8ad5e6f4059b21a9c23cb77b7ef428b679ad120/sansi/hub.py)\n")
    add('''```bash
P=data/processed/system_one_math_20261203
A=/path/to/SanSi/snapshots/29132e39d9f4f8d07ec6dab399b0c13ef724e7a9
B=/path/to/Ouro-1.4B/snapshots/574fa66cb8bf5abdc979642d01cf2b79b16bfab1
RUN=results/sansi_replay
python scripts/system_one_math_run.py --input "$P/core.jsonl" --smoke "$P/smoke.jsonl" --model sansi-1.4b --loops 8 --model-dir "$A" --backbone-dir "$B" --protocol "local GPU BF16 batch=1 warm sync" --out "$RUN/core"
python scripts/system_one_math_sansi.py latency --input "$P/compact.jsonl" --model sansi-1.4b --model-dir "$A" --backbone-dir "$B" --out "$RUN/budgets"
python scripts/system_one_math_sansi.py parity --input "$RUN/core/predictions.jsonl" --model sansi-1.4b --model-dir "$A" --backbone-dir "$B" --out "$RUN/core/native_parity.json"
python scripts/system_one_math_run.py --input "$P/compact.jsonl" --smoke "$P/smoke.jsonl" --mode option_logits --model ouro-1.4b --loops 8 --model-dir "$B" --revision 574fa66cb8bf5abdc979642d01cf2b79b16bfab1 --protocol "local GPU BF16 batch=1 warm sync" --out "$RUN/ouro"
```''')
    add("\n2.6B 使用模型名 `sansi-2.6b` / `ouro-2.6b`，适配器版本 `ce08f611c01d8d7f25683071779dce04a6347f5e`，骨干版本 `1ed04250da1a9936042725d302e81c8fa2ab5abd`。硬件复核将 `--input` 指向已冻结的 320 道原生数学输入，指定复核卡后运行相同模型和原生设置。推理只接收题面、固定指令和候选答案。[复核输入](../results/system_one_math_20261203/diagnostics/sansi_hardware/native320.jsonl)\n")
    DOC.write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()
