# SanSi 的循环预算、原始 Ouro 对照与硬件复核

原生数学 320 题上，SanSi-1.4B 从第 1 轮的 91 题正确升至第 8 轮的 163 题，SanSi-2.6B 从 122 题升至 185 题。继续增加循环的收益依任务而变。2.6B 在数学题的第 6 轮答对 196 题，到第 8 轮降至 185 题；在 120 道程序可核验的寄存器算术原题上，第 6 至 8 轮从 49 题升至 52 题。

![各循环原生数学准确率、受控算术准确率及同机实测延迟](../results/system_one_math_20261203/sansi_loop_budgets.png)

## E4 每一轮改变了多少答案

核心面板每个原生数学基准各取 32 道原题，合计 320 道。表中采用发布数据的原标注。每个模型沿同一条八轮前向轨迹读出八个选项分布。错改对的分母是上一轮答错的题数，对改错的分母是上一轮答对的题数。两列均比较相邻两轮。[1.4B 分组结果](../results/system_one_math_20261203/new/sansi14_core/loops.csv) · [2.6B 分组结果](../results/system_one_math_20261203/new/sansi26_core/loops.csv)

### SanSi-1.4B

| 循环 | 答对数 / 320 | 准确率 | 正确选项平均概率 | 错改对 | 对改错 |
|---:|---:|---:|---:|---:|---:|
| 1 | 91 | 28.4% | 0.256 | — | — |
| 2 | 113 | 35.3% | 0.328 | 57/229 (24.9%) | 35/91 (38.5%) |
| 3 | 148 | 46.2% | 0.408 | 51/207 (24.6%) | 16/113 (14.2%) |
| 4 | 162 | 50.6% | 0.436 | 26/172 (15.1%) | 12/148 (8.1%) |
| 5 | 169 | 52.8% | 0.447 | 13/158 (8.2%) | 6/162 (3.7%) |
| 6 | 167 | 52.2% | 0.448 | 6/151 (4.0%) | 8/169 (4.7%) |
| 7 | 164 | 51.2% | 0.446 | 4/153 (2.6%) | 7/167 (4.2%) |
| 8 | 163 | 50.9% | 0.441 | 5/156 (3.2%) | 6/164 (3.7%) |

### SanSi-2.6B

| 循环 | 答对数 / 320 | 准确率 | 正确选项平均概率 | 错改对 | 对改错 |
|---:|---:|---:|---:|---:|---:|
| 1 | 122 | 38.1% | 0.341 | — | — |
| 2 | 167 | 52.2% | 0.459 | 68/198 (34.3%) | 23/122 (18.9%) |
| 3 | 185 | 57.8% | 0.505 | 31/153 (20.3%) | 13/167 (7.8%) |
| 4 | 192 | 60.0% | 0.519 | 13/135 (9.6%) | 6/185 (3.2%) |
| 5 | 194 | 60.6% | 0.524 | 9/128 (7.0%) | 7/192 (3.6%) |
| 6 | 196 | 61.3% | 0.521 | 7/126 (5.6%) | 5/194 (2.6%) |
| 7 | 188 | 58.8% | 0.513 | 3/124 (2.4%) | 11/196 (5.6%) |
| 8 | 185 | 57.8% | 0.507 | 5/132 (3.8%) | 8/188 (4.3%) |

以下区间在各基准内部按原题配对重采样 10,000 次，种子为 20261203。中间轮次的最高观察值来自本面板，属于事后观察。

| 模型与轮次 | 正确率差，百分点 | 配对 95% 区间 |
|---|---:|---:|
| 1.4B · 第 1 → 8 轮 | +22.5 | [+15.9, +29.1] |
| 2.6B · 第 1 → 8 轮 | +19.7 | [+13.8, +25.6] |
| 1.4B · 第 5 → 8 轮 | -1.9 | [-5.3, +1.6] |
| 2.6B · 第 6 → 8 轮 | -3.4 | [-6.2, -0.9] |

### 受控算术的任务形态

| 任务形态及深度 | 原题数 | 1.4B 第 1 / 4 / 8 轮答对 | 2.6B 第 1 / 4 / 8 轮答对 |
|---|---:|---:|---:|
| chain · 1 | 24 | 3 / 18 / 18 | 5 / 23 / 24 |
| chain · 2 | 24 | 4 / 6 / 6 | 2 / 5 / 13 |
| chain · 4 | 24 | 4 / 8 / 4 | 4 / 8 / 6 |
| chain · 8 | 24 | 5 / 2 / 4 | 5 / 3 / 6 |
| dag · 2 | 12 | 2 / 0 / 2 | 1 / 1 / 2 |
| dag · 4 | 12 | 2 / 2 / 3 | 0 / 2 / 1 |

### 循环的实际成本

两档模型均在同一台 RTX 3070 Laptop 8 GiB 上运行，BF16、batch 1。固定 16 道共同输入，每个基准一条，先按每个预算预热一次，再随机排列题目和预算。计时包括编码、前向和 CPU 取回，CUDA 在两端同步。每一档都真实执行了 1 至 8 轮；这 16 题在两档模型上的全部独立预算读出与对应八轮轨迹概率的最大绝对差均为 0。图表中的 P95 来自每个预算 16 次请求，精度受样本数限制。[1.4B 耗时原始记录](../results/system_one_math_20261203/new/sansi14_budget/budget_measurements.jsonl) · [2.6B 耗时原始记录](../results/system_one_math_20261203/new/sansi26_budget/budget_measurements.jsonl)

| 循环 | 1.4B P50 / P95，ms | 2.6B P50 / P95，ms | 1.4B / 2.6B 骨干层调用次数 |
|---:|---:|---:|---:|
| 1 | 190 / 235 | 371 / 462 | 24 / 48 |
| 2 | 378 / 477 | 734 / 910 | 48 / 96 |
| 3 | 562 / 655 | 1084 / 1356 | 72 / 144 |
| 4 | 735 / 901 | 1453 / 1956 | 96 / 192 |
| 5 | 950 / 1277 | 1831 / 2232 | 120 / 240 |
| 6 | 1127 / 1421 | 2179 / 2882 | 144 / 288 |
| 7 | 1302 / 1657 | 2558 / 3200 | 168 / 336 |
| 8 | 1485 / 1735 | 2880 / 3504 | 192 / 384 |

层调用次数是共享骨干层数乘以循环数。编码、读出头和内存访问也占用时间。报告用实际层调用量描述计算预算，FLOPs 未实测。

在这 128 次独立计时请求中，PyTorch 记录的显存分配峰值为 1.4B 的 3,117 MiB 和 2.6B 的 5,701 MiB，包含常驻模型权重。两档分别抽一题与官方决定接口逐轮逐选项对照，最大概率绝对差均为 0。[1.4B 原生接口核验](../results/system_one_math_20261203/new/sansi14/native_parity.json) · [2.6B 原生接口核验](../results/system_one_math_20261203/new/sansi26/native_parity.json)

## E5 相同 Ouro 骨干能做到什么

在同一台 RTX 3070 上，原始 Ouro 与 SanSi 各运行了完整 139 条紧凑面板。下表只取其中 40 道相同的原生数学题。Ouro 使用原始 LM head 的空格前缀字母 logits，逐轮在候选槽位上归一化。两者共用 SanSi 发布的提示格式。Ouro 发布配置默认 4 轮，5–8 轮属于扩展预算。SanSi 的 LoRA、读出校正与温度共同参与比较。[Ouro 1.4B 逐题预测](../results/system_one_math_20261203/new/ouro14/predictions.jsonl) · [Ouro 2.6B 逐题预测](../results/system_one_math_20261203/new/ouro26/predictions.jsonl)

| 循环 | Ouro-1.4B | SanSi-1.4B | Ouro-2.6B | SanSi-2.6B |
|---:|---:|---:|---:|---:|
| 1 | 6/40 | 15/40 | 10/40 | 15/40 |
| 2 | 9/40 | 15/40 | 12/40 | 21/40 |
| 3 | 10/40 | 22/40 | 16/40 | 24/40 |
| 4 | 14/40 | 22/40 | 18/40 | 22/40 |
| 5 | 11/40 | 21/40 | 18/40 | 22/40 |
| 6 | 12/40 | 19/40 | 17/40 | 22/40 |
| 7 | 12/40 | 19/40 | 16/40 | 22/40 |
| 8 | 12/40 | 19/40 | 15/40 | 21/40 |

- 1.4B 第 8 轮，在换用 SanSi 后 12 题从错变对、5 题从对变错，净差 +17.5 个百分点，配对 95% 区间 [+0.0, +35.0]。
- 2.6B 第 8 轮，在换用 SanSi 后 11 题从错变对、5 题从对变错，净差 +15.0 个百分点，配对 95% 区间 [-2.5, +30.0]。

## 同一权重在两种运行环境下的复核

核心运行采用 1.4B 在 RTX 3070 Laptop / PyTorch 2.5.1+cu121，2.6B 在 RTX 3090 / PyTorch 2.6.0+cu124。两边均使用 Transformers 4.57.1、PEFT 0.21.0。额外将 1.4B 的全部 320 道原生数学原题放到 2.6B 核心运行的同一张 RTX 3090 GPU2，保持同一套软件、模型修订、完全相同的题面及提示。2.6B 的硬件复核使用两侧已有的 139 条共有输入。两个环境同时改变了 GPU、驱动/软件路径；这些差异不能单独归因于某个组件。[1.4B 同卡复核配置](../results/system_one_math_20261203/diagnostics/sansi_hardware/sansi14_native320_probe/config.json) · [2.6B 共有输入逐轮差异](../results/system_one_math_20261203/new/sansi26_core/hardware_overlap.csv)

| 循环 | 1.4B 3070 → 3090，翻转 / 320 | 1.4B 两环境答对数 | 2.6B 3070 → 3090，翻转 / 40 原生数学 | 2.6B 两环境答对数 |
|---:|---:|---:|---:|---:|
| 1 | 6 | 91 / 91 | 0 | 15 / 15 |
| 2 | 8 | 113 / 114 | 0 | 21 / 21 |
| 3 | 12 | 148 / 148 | 0 | 24 / 24 |
| 4 | 6 | 162 / 165 | 1 | 22 / 21 |
| 5 | 6 | 169 / 167 | 1 | 22 / 22 |
| 6 | 7 | 167 / 165 | 1 | 22 / 23 |
| 7 | 6 | 164 / 165 | 2 | 22 / 22 |
| 8 | 11 | 163 / 165 | 1 | 21 / 22 |

- 1.4B 的 320 条原生数学原题，换到 3090 后第 8 轮有 11 条首选变化，4 条由错变对，2 条由对变错。单个选项概率的最大绝对变化为 0.0650。
- 2.6B 的 139 条共有输入，换到 3090 后第 8 轮有 8 条首选变化，2 条由错变对，0 条由对变错。单个选项概率的最大绝对变化为 0.1864。

在同一张 3090 上，第 8 轮从 1.4B 换为 2.6B，320 题中 134 题首选变化，其中 56 题由错变对，36 题由对变错。准确率差 +6.2 个百分点，配对 95% 区间 [+0.6, +12.2]。该结果仍同时包含骨干深度、参数规模及原生后训练的差别。[同卡逐轮配对结果](../results/system_one_math_20261203/diagnostics/sansi_hardware/size_same_gpu.csv)

## 复算与复跑

从项目根目录执行以下命令，可用现有输出重建图和本附录。程序需要 Python、NumPy 和 Matplotlib。

```bash
R=results/system_one_math_20261203
for SIZE in 14 26; do
  python scripts/system_one_math_sansi.py summarize --input "$R/new/sansi${SIZE}_core/predictions.jsonl" --out "$R/new/sansi${SIZE}_core/loops.csv"
done
python scripts/system_one_math_sansi.py figure --core "$R/new/sansi14_core" "$R/new/sansi26_core" --timing "$R/new/sansi14_budget" "$R/new/sansi26_budget" --out "$R/sansi_loop_budgets.png"
python scripts/system_one_math_sansi_report.py
```

以下示例重跑 1.4B 的核心推理、独立计时和原始 Ouro。先在独立环境安装 SanSi 运行依赖，将官方仓库固定至 `a8ad5e6f4059b21a9c23cb77b7ef428b679ad120` 并把仓库根目录加入 `PYTHONPATH`。示例使用两个不可变权重快照的本地路径；两档 SHA 均记录在模型登记中。[模型登记](SYSTEM_ONE_MATH_MODELS.md) · [官方加载和决策代码](https://github.com/minnesotanlp/Sansi/blob/a8ad5e6f4059b21a9c23cb77b7ef428b679ad120/sansi/hub.py)

```bash
P=data/processed/system_one_math_20261203
A=/path/to/SanSi/snapshots/29132e39d9f4f8d07ec6dab399b0c13ef724e7a9
B=/path/to/Ouro-1.4B/snapshots/574fa66cb8bf5abdc979642d01cf2b79b16bfab1
RUN=results/sansi_replay
python scripts/system_one_math_run.py --input "$P/core.jsonl" --smoke "$P/smoke.jsonl" --model sansi-1.4b --loops 8 --model-dir "$A" --backbone-dir "$B" --protocol "local GPU BF16 batch=1 warm sync" --out "$RUN/core"
python scripts/system_one_math_sansi.py latency --input "$P/compact.jsonl" --model sansi-1.4b --model-dir "$A" --backbone-dir "$B" --out "$RUN/budgets"
python scripts/system_one_math_sansi.py parity --input "$RUN/core/predictions.jsonl" --model sansi-1.4b --model-dir "$A" --backbone-dir "$B" --out "$RUN/core/native_parity.json"
python scripts/system_one_math_run.py --input "$P/compact.jsonl" --smoke "$P/smoke.jsonl" --mode option_logits --model ouro-1.4b --loops 8 --model-dir "$B" --revision 574fa66cb8bf5abdc979642d01cf2b79b16bfab1 --protocol "local GPU BF16 batch=1 warm sync" --out "$RUN/ouro"
```

2.6B 使用模型名 `sansi-2.6b` / `ouro-2.6b`，适配器版本 `ce08f611c01d8d7f25683071779dce04a6347f5e`，骨干版本 `1ed04250da1a9936042725d302e81c8fa2ab5abd`。硬件复核将 `--input` 指向已冻结的 320 道原生数学输入，指定复核卡后运行相同模型和原生设置。推理只接收题面、固定指令和候选答案。[复核输入](../results/system_one_math_20261203/diagnostics/sansi_hardware/native320.jsonl)
