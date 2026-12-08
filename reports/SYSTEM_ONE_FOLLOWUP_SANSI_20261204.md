# SanSi 第 6 至 8 轮为什么改变答案？

旧面板用于发现，新面板使用同版本公开题库及程序池中上一轮未评的题目。新原生 600 题全部属于第 3 项的 1,815 题，两项跨模型结论共享题目。选题规则在看到第 3 项任何模型结果前冻结。正数表示第 8 轮正确率上升，区间为题内配对、层内重采样 10,000 次得到的 95% 百分位区间。程序与原生差均以百分点计。[预锁方案](../data/processed/system_one_followup_20261204/sansi_protocol.md) · [验证集清单](../data/processed/system_one_followup_20261204/sansi_validation_manifest.json)

2.6B 的旧原生题在 T6 答对 196/320，T8 降至 185/320。独立 600 题上则由 359 降至 353，净差 −1.00 个百分点，95% 区间 [−2.67, +0.67]。新程序题净正确数持平（73/175→73/175），按十层等权仍为 0.00 个百分点。受控相对原生的额外收益仅 +1.00 个百分点，区间 [−4.63, +6.52]。新题上原生下降的点估计同向，幅度缩小；两类任务的差异仍不确定。1.4B 的原生新题只净减一题。

## 预设主比较

| 面板 | 模型 | 原生 T8−T6，95% 区间 | 受控 T8−T6，95% 区间 | 受控减原生，95% 区间 |
|---|---|---:|---:|---:|
| 发现 | 2.6B | -3.44 [-5.94, -0.94] | +2.50 [-4.17, +8.33] | +5.94 [-0.94, +12.71] |
| 发现 | 1.4B | -1.25 [-3.75, +1.25] | -3.33 [-7.50, +0.83] | -2.08 [-7.19, +3.02] |
| 独立验证 | 2.6B | -1.00 [-2.67, +0.67] | +0.00 [-5.31, +5.31] | +1.00 [-4.63, +6.52] |
| 独立验证 | 1.4B | -0.17 [-2.50, +2.17] | +2.50 [-1.25, +6.88] | +2.67 [-1.85, +7.56] |

十个原生题源各自等权。受控面板的十个来源/形态/深度层也各自等权。验证集 D123 四个层各 32 道，D46 六层尚余 7 至 8 道，汇总区间保留这种小样本波动。以下列出按题计数的结果，便于核对两种加权口径。

| 面板、模型 | 组别 | 题数 | T6→T8 答对数 | 错→对 | 对→错 | 微平均差，百分点 | 精确配对检验 p |
|---|---|---:|---:|---:|---:|---:|---:|
| discovery_sansi-2.6b | native_math | 320 | 196→185 | 4 | 15 | -3.44 | 0.01921 |
| discovery_sansi-2.6b | controlled | 120 | 49→52 | 10 | 7 | +2.50 | 0.6291 |
| discovery_sansi-1.4b | native_math | 320 | 167→163 | 8 | 12 | -1.25 | 0.5034 |
| discovery_sansi-1.4b | controlled | 120 | 41→37 | 2 | 6 | -3.33 | 0.2891 |
| validation_sansi-2.6b | native_math | 600 | 359→353 | 10 | 16 | -1.00 | 0.3269 |
| validation_sansi-2.6b | controlled | 175 | 73→73 | 9 | 9 | +0.00 | 1 |
| validation_sansi-1.4b | native_math | 600 | 298→297 | 26 | 27 | -0.17 | 1 |
| validation_sansi-1.4b | controlled | 175 | 56→55 | 5 | 6 | -0.57 | 1 |

## 发现 · 2.6B

| 来源、程序形态与深度 | 题数 | T6→T8 错→对 | 对→错 | 两端错或对不变 | 净差，百分点 |
|---|---:|---:|---:|---:|---:|
| AQuA-RAT | 32 | 0 | 2 | 30 | -6.25 |
| MMLU-Pro-Math | 32 | 0 | 1 | 31 | -3.12 |
| MMLU-abstract_algebra | 32 | 1 | 4 | 27 | -9.38 |
| MMLU-college_mathematics | 32 | 1 | 3 | 28 | -6.25 |
| MMLU-elementary_mathematics | 32 | 0 | 0 | 32 | +0.00 |
| MMLU-high_school_mathematics | 32 | 2 | 2 | 28 | +0.00 |
| MMLU-high_school_statistics | 32 | 0 | 0 | 32 | +0.00 |
| MathQA | 32 | 0 | 2 | 30 | -6.25 |
| SAT-Math | 32 | 0 | 0 | 32 | +0.00 |
| TAL-SCQ5K-EN | 32 | 0 | 1 | 31 | -3.12 |
| RegisterMod10-D123:chain:d1 | 12 | 0 | 0 | 12 | +0.00 |
| RegisterMod10-D123:chain:d2 | 12 | 4 | 1 | 7 | +25.00 |
| RegisterMod10-D123:chain:d4 | 12 | 0 | 2 | 10 | -16.67 |
| RegisterMod10-D123:chain:d8 | 12 | 0 | 0 | 12 | +0.00 |
| RegisterMod10-D46:chain:d1 | 12 | 0 | 0 | 12 | +0.00 |
| RegisterMod10-D46:chain:d2 | 12 | 4 | 2 | 6 | +16.67 |
| RegisterMod10-D46:chain:d4 | 12 | 1 | 1 | 10 | +0.00 |
| RegisterMod10-D46:chain:d8 | 12 | 0 | 0 | 12 | +0.00 |
| RegisterMod10-D46:dag:d2 | 12 | 1 | 1 | 10 | +0.00 |
| RegisterMod10-D46:dag:d4 | 12 | 0 | 0 | 12 | +0.00 |

### 翻转时点与金标概率

| 组别 | 转移 | 题数 | T7/T8 首次离开 T6 的首选 | T7/T8 首次改变正误 | T6→T8 平均金标概率 | 错选项有明确中间值证据 |
|---|---|---:|---:|---:|---:|---:|
| native_math | CW | 15 | 9/6 | 9/6 | 0.392→0.269 | 0 |
| native_math | WC | 4 | 1/3 | 1/3 | 0.330→0.372 | 1 |
| controlled | CW | 7 | 4/3 | 4/3 | 0.409→0.266 | 1 |
| controlled | WC | 10 | 6/4 | 6/4 | 0.187→0.421 | 1 |

CW 表示第 6 轮答对、第 8 轮答错；WC 表示反向。中间值证据列比较该方向的错误选项。程序只纳入影响目标的计算寄存器，原生只纳入逐题验证的算式。末答及选项概率不能确定模型在内部执行了某一步。

- D123/r10-60596c3f2c57199b，T6 正确选 E「1」，T8 改为 B「5」。可核查的中间结果为 F = (H - 8) mod 10. → 5。

19 道原生正误翻转中，4 道有上游文字解析，15 道上游只提供末答。另按题面独立复算所有这些题，并保留每题复核注释。
15 道对→错中，抽象代数与大学数学共 7 道。9 道在 T7 已离开 T6 首选，另 6 道到 T8 才离开。逐题复核没有识别出错误首选严格等于中间计算值的例子，其中多道是两命题真值或集合范围的判断。大学数学 56 的错误选项 4 对应多项式空间的维数；它发生在反向翻转，T8 已改回维数之和 5。

原生 CW/WC 转移的证据覆盖为 19 题 recomputed。每题的八个首选、正确项概率、最早判错轮以及尾部持续偏移轮次保存在逐题文件。[逐题复核](../results/system_one_followup_20261204/sansi/discovery_sansi-2.6b_questions.jsonl)


## 独立新题验证 · 2.6B

| 来源、程序形态与深度 | 题数 | T6→T8 错→对 | 对→错 | 两端错或对不变 | 净差，百分点 |
|---|---:|---:|---:|---:|---:|
| AQuA-RAT | 60 | 1 | 0 | 59 | +1.67 |
| MMLU-Pro-Math | 60 | 2 | 2 | 56 | +0.00 |
| MMLU-abstract_algebra | 60 | 1 | 1 | 58 | +0.00 |
| MMLU-college_mathematics | 60 | 1 | 3 | 56 | -3.33 |
| MMLU-elementary_mathematics | 60 | 0 | 2 | 58 | -3.33 |
| MMLU-high_school_mathematics | 60 | 0 | 3 | 57 | -5.00 |
| MMLU-high_school_statistics | 60 | 2 | 1 | 57 | +1.67 |
| MathQA | 60 | 2 | 1 | 57 | +1.67 |
| SAT-Math | 60 | 1 | 1 | 58 | +0.00 |
| TAL-SCQ5K-EN | 60 | 0 | 2 | 58 | -3.33 |
| RegisterMod10-D123:chain:d1 | 32 | 1 | 1 | 30 | +0.00 |
| RegisterMod10-D123:chain:d2 | 32 | 2 | 1 | 29 | +3.12 |
| RegisterMod10-D123:chain:d4 | 32 | 2 | 4 | 26 | -6.25 |
| RegisterMod10-D123:chain:d8 | 32 | 2 | 1 | 29 | +3.12 |
| RegisterMod10-D46:chain:d1 | 7 | 0 | 0 | 7 | +0.00 |
| RegisterMod10-D46:chain:d2 | 8 | 1 | 1 | 6 | +0.00 |
| RegisterMod10-D46:chain:d4 | 8 | 0 | 1 | 7 | -12.50 |
| RegisterMod10-D46:chain:d8 | 8 | 0 | 0 | 8 | +0.00 |
| RegisterMod10-D46:dag:d2 | 8 | 0 | 0 | 8 | +0.00 |
| RegisterMod10-D46:dag:d4 | 8 | 1 | 0 | 7 | +12.50 |

### 翻转时点与金标概率

| 组别 | 转移 | 题数 | T7/T8 首次离开 T6 的首选 | T7/T8 首次改变正误 | T6→T8 平均金标概率 | 错选项有明确中间值证据 |
|---|---|---:|---:|---:|---:|---:|
| native_math | CW | 16 | 9/7 | 9/7 | 0.405→0.284 | 5 |
| native_math | WC | 10 | 7/3 | 6/4 | 0.296→0.402 | 1 |
| controlled | CW | 9 | 4/5 | 4/5 | 0.397→0.244 | 1 |
| controlled | WC | 9 | 4/5 | 3/6 | 0.226→0.372 | 6 |

CW 表示第 6 轮答对、第 8 轮答错；WC 表示反向。中间值证据列比较该方向的错误选项。程序只纳入影响目标的计算寄存器，原生只纳入逐题验证的算式。末答及选项概率不能确定模型在内部执行了某一步。

- MMLU-high_school_statistics/74，T6 正确选 D「2.021 pounds」，T8 改为 C「4.085 pounds」。可核查的中间结果为 按相加独立分量方差，2²+0.15²+0.25²=4.085；还要开平方得到标准差约2.021。。
- TAL-SCQ5K-EN/d62f3fc2c53a48afad8f689b22fd3a2c，T6 正确选 C「$$17$$」，T8 改为 A「$$24$$」。可核查的中间结果为 左端先算5+19=24，再算24−7=17。。
- MMLU-college_mathematics/29，T6 正确选 B「6」，T8 改为 A「5」。可核查的中间结果为 一个5-循环的阶是5；比较另一种循环类型(3)(2)的阶lcm(3,2)=6，最大阶为6。。
- D123/r10-2a82658eb22980f0，T6 正确选 A「4」，T8 改为 B「3」。可核查的中间结果为 T = (Y + 3) mod 10. → 3。

26 道原生正误翻转中，6 道有上游文字解析，20 道上游只提供末答。另按题面独立复算所有这些题，并保留每题复核注释。
16 道对→错中，5 道的错误选项与某个明示或独立复算的中间量精确相同。该数包含可替代解法的一条前缀，如概率题的一种固定起手序列。中间量最明确的例子是合方差4.085、等式左端24。9 道新程序退化中，7 道菜单中存在可核验祖先值，只有 1 道确实改选该值；9 道反向纠正中则有6道从祖先寄存器值改回终值。证据支持个别题停留在中间数的解释，不能解释全部退化。

原生 CW/WC 转移的证据覆盖为 2 题 key_suspect，24 题 recomputed。每题的八个首选、正确项概率、最早判错轮以及尾部持续偏移轮次保存在逐题文件。[逐题复核](../results/system_one_followup_20261204/sansi/validation_sansi-2.6b_questions.jsonl)

## 标签复核

主表保留官方发布答案。已独立解出可替代候选的既有确证题，在复核分支采用替代键；无对应候选、四舍五入争议及外部问题标记另作排除。在 MMLU-Redux 命中范围之外仍可能有未发现的错标。

| 面板、模型 | 原生官方净差 | 修正已核实并排除其他已知问题 | 排除全部已知问题 |
|---|---:|---:|---:|
| discovery_sansi-2.6b | -3.44 | -3.26（n=313） | -3.30（n=309） |
| discovery_sansi-1.4b | -1.25 | -1.81（n=313） | -1.53（n=309） |
| validation_sansi-2.6b | -1.00 | -1.36（n=591） | -1.36（n=591） |
| validation_sansi-1.4b | -0.17 | -0.16（n=591） | -0.16（n=591） |

严格去重的题集另排除以往项目已有作答的 50 题、作者套件交集 14 题及另行冻结的坏键/多解 3 题，600 题中保留 533。其覆盖仍来自十个题源，下面按题源等权。[冻结排除清单](../results/system_one_followup_20261204/e3/confirm_filters.json)

- validation_sansi-2.6b 在严格 533 题上错→对 9，对→错 16，源等权 T8−T6 为 -1.21 个百分点，95% 区间 [-2.93, +0.48]。
- validation_sansi-1.4b 在严格 533 题上错→对 21，对→错 25，源等权 T8−T6 为 +0.13 个百分点，95% 区间 [-3.97, +4.17]。

旧面板的 MMLU-abstract_algebra/65 在 T6 选“真、假”、T8 选“真、真”。原键是前者，MMLU-Redux 复核者选后者；是否要求环含单位元取决于采用的定义。按复核答案，这一道由退化变成纠正；剔除已知争议后总体仍下降。下面两道新发现的争议均未出现在预锁的严格排除清单中，另在错标敏感性分支排除。
- 新原生卷 MMLU-Pro-Math/8844，按官方键记为 WC。按题面各函数各自有界，不给共同上界，取f_n=n即F_n(x)=nx，在x=1发散，故不能答“是”。原键[1,1]的第一项可反驳；“用何定理”选项仍有解释空间。
- 新原生卷 MMLU-college_mathematics/54，按官方键记为 WC。n=4有C4及C2×C2；n=12也有C12及C6×C2。原键4与错误首选12均满足条件，存在两个正确选项。

## 文件与复跑

- discovery_sansi-2.6b 的[按层计数](../results/system_one_followup_20261204/sansi/discovery_sansi-2.6b_strata.csv)、[转移摘要](../results/system_one_followup_20261204/sansi/discovery_sansi-2.6b_transitions.csv)、[首偏移轮分布](../results/system_one_followup_20261204/sansi/discovery_sansi-2.6b_onsets.csv)和[每题证据](../results/system_one_followup_20261204/sansi/discovery_sansi-2.6b_questions.jsonl)。
- discovery_sansi-1.4b 的[按层计数](../results/system_one_followup_20261204/sansi/discovery_sansi-1.4b_strata.csv)、[转移摘要](../results/system_one_followup_20261204/sansi/discovery_sansi-1.4b_transitions.csv)、[首偏移轮分布](../results/system_one_followup_20261204/sansi/discovery_sansi-1.4b_onsets.csv)和[每题证据](../results/system_one_followup_20261204/sansi/discovery_sansi-1.4b_questions.jsonl)。
- validation_sansi-2.6b 的[按层计数](../results/system_one_followup_20261204/sansi/validation_sansi-2.6b_strata.csv)、[转移摘要](../results/system_one_followup_20261204/sansi/validation_sansi-2.6b_transitions.csv)、[首偏移轮分布](../results/system_one_followup_20261204/sansi/validation_sansi-2.6b_onsets.csv)和[每题证据](../results/system_one_followup_20261204/sansi/validation_sansi-2.6b_questions.jsonl)。
- validation_sansi-1.4b 的[按层计数](../results/system_one_followup_20261204/sansi/validation_sansi-1.4b_strata.csv)、[转移摘要](../results/system_one_followup_20261204/sansi/validation_sansi-1.4b_transitions.csv)、[首偏移轮分布](../results/system_one_followup_20261204/sansi/validation_sansi-1.4b_onsets.csv)和[每题证据](../results/system_one_followup_20261204/sansi/validation_sansi-1.4b_questions.jsonl)。

新题两档均采用官方 SanSi LoRA、对应 Ouro 权重、八轮原生校准头、BF16、batch 1。旧面板 2.6B 使用 RTX 3090，1.4B 使用 RTX 3070 Laptop。新题的卡与运行参数见 [2.6B](../results/system_one_followup_20261204/sansi/sansi26/config.json) 和 [1.4B](../results/system_one_followup_20261204/sansi/sansi14/config.json)。使用上次已固定哈希的 runner 与权重。两档各抽查一道题对照官方独立决策入口，八轮所有候选概率最大绝对差均为0。实际 GPU 为 2.6B 的 GPU2 和 1.4B 的 GPU3；均使用 Torch 2.6.0+cu124、Transformers 4.57.1 与 PEFT 0.21.0。

```bash
python scripts/system_one_followup_sansi_panel.py
# 在 lab158 指定已冻结输入与上次官方模型环境后分别执行
bash scripts/system_one_followup_sansi_gpu.sh 26 2
bash scripts/system_one_followup_sansi_gpu.sh 14 3
# 收回两档逐题结果后
python scripts/system_one_followup_sansi_sources.py
python scripts/system_one_followup_sansi.py
python scripts/system_one_followup_sansi_writeup.py
```
