# KEV 的直接决策限制了哪些推理表现？

**阶段结论，2026-12-02。** 在独立确认的 48 道 AQuA 数学题上，原生 KEV 答对 23 道，精确裸底座在同一份生成提示下，第一步字母读出答对 12 道，最多生成 640 个 token 答对 19 道，最多生成 1,536 个 token 答对 40 道。另 48 道 CommonsenseQA 上，原生 KEV 答对 38 道，长生成答对 32 道。**观察到的是与任务、解码预算和最终答案能否输出有关的能力差距。** 数学结果支持继续研究如何用较少计算恢复多步生成所表现出的能力。当前低成本结构都未在独立确认中建立稳定的整体优势。

## 一、独立确认的 96 题

每列在完全相同的题目、候选项和官方键上评分。生成列沿同一条贪心轨迹读取第 640 个 token 以内的答案和完整答案。无有效答案按错计，生成没有读到金标。两列分别有 45 和 15 道无效输出。[逐题对照](../results/system_one_recovery_20261202/confirmation_budget_scores/scored.jsonl) · [原始生成及 logits](../results/system_one_recovery_20261202/confirmation_lm/predictions.jsonl)

| 任务 | 原生 KEV E0 | 原树形 KEV E6 | 裸底座单步 E1 | 自由生成 ≤640 | 自由生成 ≤1,536 |
|---|---:|---:|---:|---:|---:|
| AQuA 数学，48 题 | 23 | 26 | 12 | 19 | **40** |
| CommonsenseQA，48 题 | **38** | 37 | 32 | 28 | 32 |
| 合计，96 题 | 61 | 63 | 44 | 47 | **72** |

* **数学差距有逐题证据。** 长生成纠正原生 KEV 的 18 道错题，同时把 1 道原本正确的题改错，净增 35.4 个百分点，任务内配对 bootstrap 95% 区间为 +20.8 至 +50.0 个百分点，双侧精确 McNemar 检验 p=0.000076。常识上则纠正 4 道、改错 10 道。合并两个任务的长生成净增 11/96，分任务配对 bootstrap 区间为 +1.0 至 +21.9 个百分点，未分层的双侧精确 McNemar p=0.080。检验均为探索性逐项比较。
* **输出预算会改变比较方向。** 相对 KEV，640-token 生成纠正 8 道、改错 22 道。延长同一轨迹后又答对 25 道，原已答对的题没有丢失。AQuA 上，640 档的 29 道无效降到 8 道；两个预算下能解析出的数学答案在该批均与键一致。由此可见，单看最终正确率会把推理过程、预算耗尽和答案格式混在一起。
* **树形注意力追回了一些题，也损失了其他题。** E6 纠正 12/35 道原错题，改错 10/61 道原对题。在“原生错、裸底座 640-token 生成对”的固定集合中恢复 4/8；将参考换为长生成则恢复 10/22。净增 2/96，配对 95% 区间为 −7.3 至 +11.5 个百分点，精确 p=0.832。五选题上原生服务执行两次 backbone 前向；已有 E6 执行六次前向及一次逐层决策计算。两者实测中位延迟分别为 158 和 527 ms。首批留出题上的净增 5/28 没有在这批题上按同等幅度复现。[各任务指标与恢复分母](../results/system_one_recovery_20261202/confirmation_budget_scores/metrics.csv) · [原生及树形逐题调用](../results/system_one_recovery_20261202/confirmation_native/predictions.jsonl)

![独立确认的任务分层准确数，以及首批留出题上的准确率与单题成本](../results/system_one_recovery_20261202/figures/confirmation_and_cost.png)

## 二、能力差距的来源

首批 56 题含 16 道 AQuA、16 道 CommonsenseQA、16 道可控寄存器题和 8 条 Who&When-Pro 完整短轨迹。分层固定为 28 道开发题和 28 道留出题。寄存器题均含八条运算、五个选项，询问最后一个寄存器，真实依赖深度为 1、2、4 或 8。每个拆分每种深度仅两题。失败归因题来自工程已有的 P3 正式开发划分，按组保留短轨迹和全部原始候选步骤；本轮抽中的八条均为 SimpleQA Verified 的 Magentic-One 轨迹。[样本与哈希](../results/system_one_recovery_20261202/manifest.json) · [候选和完整输入](../results/system_one_recovery_20261202/panel.jsonl)

| 方法 | 开发正确 / 28 | 留出正确 / 28 | 留出无效 | 相对 E0 纠正 / 改错 | 恢复留出 E2 参考的 5 道题 |
|---|---:|---:|---:|---:|---:|
| E0 原生 KEV | 12 | 9 | 0 | 0 / 0 | 0 |
| E1 裸底座初始字母 | 11 | 7 | 0 | 2 / 4 | 1 |
| E2 裸底座自由生成，640 | 6 | 10 | 18 | 5 / 4 | 5 |
| E2-CoT 裸底座显式要求推理，640 | 10 | 10 | 14 | 4 / 3 | 3 |
| E3 加 KEV LoRA 的初始字母 | 9 | 7 | 0 | 2 / 4 | 0 |
| E4 加 KEV LoRA 的自由生成，640 | 12 | 18 | 3 | 10 / 1 | 4 |
| 裸底座自由生成，1,536 | 14 | 20 | 8 | 12 / 1 | 5 |
| E6 已有树形 KEV | 13 | 14 | 0 | 5 / 0 | 2 |

在短预算下，E2 与 KEV 在留出题上同对 5、仅裸底座对 5、仅 KEV 对 4、同错 14。E4 比 E2 纠正 9 道、改错 1 道；可解析输出从 10 增至 25。按任务看，E4 在寄存器上答对 8/8，在失败归因上为 0/4。此次 LoRA 没有表现出普遍的生成能力损失。E1/E2 和 E3/E4 各自共享完全相同的提示，保留原始文本、每个 token、前导空格字母的 raw logits、候选条件概率和全词表概率质量。E2-CoT 改了提示词；本实验使用裸底座原始续写，没有切换 chat thinking 模式。[全量逐题结果](../results/system_one_recovery_20261202/analysis/scored.jsonl) · [能力差距四格表](../results/system_one_recovery_20261202/analysis/behavior.jsonl) · [预算与抽取敏感性](../results/system_one_recovery_20261202/lm/sensitivity_audit.json)

**同一个决策隐藏状态的读出。** 在首批可做单 token 字母读出的 48 道题中，把 E0 的同一份已适配决策位置隐藏状态送入底座原始绑定词表头；Pointer Head 还使用各候选结束位置。24 道留出选择题上 Pointer 答对 9 道，带前导空格的字母读出答对 6 道，二者只在 8 道题上选择相同。该位置全词表首选在 48/48 道题上都是 `<think>`；留出题字母总概率质量中位数约 0.0091%。这说明在 KEV 的决策位置强制归一化字母概率，会舍弃绝大部分词表概率。这个对照仍保留了两个头所用输入位置的差别。[逐题读出与多 token 排除记录](../results/system_one_recovery_20261202/matched_head/metadata.json)

**E5 中间证据。** 在 16 道寄存器题上，独立程序由公开等式验证最终运算的输入寄存器，只把该寄存器的值作为提示；错误对照改变一位数字。16 对输入的实际编码长度全部相同。原生在开发、留出各为 3/8；正确中间提示分别得到 7/8、8/8；等长错误提示分别得到 2/8、3/8。在计划给出的 1056 除以 27 的例子上，原生仍选 C，概率 48.93%，裸底座首步选 A，继续生成 430 个 token 选 D；供给正确余数 3 后 Pointer 给 D 99.90%，供给错误余数 5 后给 B 99.55%。读出能利用中间结论，也会被错误证据带偏。这些程序提示是 oracle 诊断。[提示与程序复算](../results/system_one_recovery_20261202/e5_program_audit.jsonl) · [逐题 E5](../results/system_one_recovery_20261202/native_e5/predictions.jsonl) · [示例复现](../results/system_one_recovery_20261202/native/known.jsonl)

历史 64 道 AQuA 单列复核。原生 29/64，加不看选项的裸底座生成解答后 43/64，纠正 19、改错 5；仅给生成解答中提取的结果为 39/64。完整解答可能含最终数值，且需要外部生成。该结果支持进一步区分中间计算、直接答案复制和格式提示的贡献。原始结果与模型哈希已核对，未并入本次新采集的 152 题。[历史复核结果](../results/system_one_recovery_20261202/historical_64.jsonl)

## 三、A、B、C 的恢复效果和代价

**A 并行判断与分支隔离。** 共享上下文的候选独立 Yes/No 和分别调用在留出题均为 10/28；固定加入支持、冲突判断并融合后为 7/28。改变一个候选分支时，共享接口其余四个候选的 log-odds 在检查样例中完全相同。A3 前 16 层隔离、后 16 层融合得到开发 11/28、留出 12/28；保持物理位置的全层隔离得到 12/28、14/28。四个任务各做了一次等长单 token 替换，FP32 下，另一分支在隔离边界的最大隐藏状态变化为 0，开放融合后为 1.60–3.62。实现同时处理 8 层全注意力与 24 层 Gated DeltaNet。原 E6 使用分支对齐的位置和前缀缓存，单列报告。[分支检验与结构对照](SYSTEM_ONE_RECOVERY_STRUCTURE_20261202.md)

**B 额外位置、循环和训练。** B1 的单次整序列零占位对照在留出题为 10/28；实际服务版 E0 为 9/28。两条路径在 BF16 的 56 题中有两题首选不同。对同路径零占位，增加 1 或 4 个句点或换行均未改变全体 56 题的首选，增加 16 个后的留出得分为 9/28。B2 的 1/2 轮隐状态回灌、固定 filler、等调用次数贪心 token 对照均为留出 10/28，分别需 3/4 次串行 backbone 调用。缓存与不缓存的 FP32 两轮回灌最大 logit 差为 3.82×10⁻⁶。

训练仅使用另外 96 题。在相同数据和更新预算下训练 2,560 参数的单个 scratchpad embedding，并以训练原生决策 embedding 为对照；另在原生及 B2 上各训练 256 参数的 query 缩放。训练后的 scratchpad 和两个 query 读出在开发及留出题上都没有改变各自训练前的任何首选。此轮训练预算小。结果支持降低这几种具体实现的优先级。[训练配置、参数和逐题结果](SYSTEM_ONE_RECOVERY_STRUCTURE_20261202.md)

![寄存器的依赖深度、占位数、回灌轮数和原生与裸底座的逐题转移](../results/system_one_recovery_20261202/figures/mechanism_ablations.png)

**C 自适应计算。** 原生最高与次高候选概率差小于等于本任务开发集中位数时调用裸底座，640-token 内无有效答案就保留原生预测。下表来自 lab158 上同一张 RTX 3090、两个模型同时常驻、batch=1、预热并同步 GPU 后的 28 道留出题。未触发的题在路由完成后另行生成，补齐直接生成和随机路由对照。延迟包含编码、模型及答案提取，排除冷启动和网络。每题每方法主时钟一次；在另取的四道开发题上做了两轮单题解码复测。

| 策略 | 答对 | 触发生成 | 总生成 token | 平均秒/题 | 中位秒/题 |
|---|---:|---:|---:|---:|---:|
| 只用原生 KEV | 9/28 | 0 | 0 | 0.28 | 0.18 |
| **在线路由** | **12/28** | **11** | **6,516** | **9.85** | **0.23** |
| 每题直接使用裸底座 | 11/28 | 28 | 15,472 | 22.55 | 25.80 |
| 每题生成，无效时取 KEV | 15/28 | 28 | 15,472 | 22.83 | 25.96 |

在线路由较每题直接生成节省约 56% 平均时间，两模型常驻最高约 16.4 GiB。最后一行延迟由同题实测两段求和。线上这 11 次调用得到 12 道正确，同任务、同调用数的固定随机选择回放为 10 道正确，均匀随机选择的期望为 11 道。小样本尚不足以确认分差能可靠选出值得额外计算的题。另用批推理输出回放 25%、50%、75% 开发分位策略，实际触发 9、11、13 题，均答对 11/28。batch=1 与主批生成的 50% 路由有一题最终预测不同；这里只把真实在线时钟用于线上权衡。[在线逐题决策与原始生成](../results/system_one_recovery_20261202/live_route/online.jsonl) · [策略成本](../results/system_one_recovery_20261202/live_route/policy_metrics.csv) · [随机对照](../results/system_one_recovery_20261202/live_route/matched_random.csv)

## 四、候选扰动、样例与下一步

原题、逆序、固定随机序及穷举单删都保留完整题干和轨迹。候选始终以稳定 ID 关联，删项先盲跑，再按金标区分是否删去错项。28 道留出题中，逆序只保留 13 道原首选，准确数从 9 变为 13；随机换序保留 16 道原首选，答对 8 道。在 106 次仅删错项的留出菜单上，79 次保持原首选，41 次答对。106 次菜单共享 28 道原题。[扰动与稳定性审计](../results/system_one_recovery_20261202/native/audit.json)

同题行为能解释汇总数。在工资题 `train:12107` 中，办公室和工厂的平均月薪分别为 2,200 和 1,800 美元。E0 选 600，E6 选 450，裸底座和带 LoRA 的生成均答出 400。在确认集的常识题 `21c3e273a6f1c499e7b574f1af4d0abf` 中，原生和树形都选中官方键“friendships”，裸底座长生成选择“compassion”。常识题单一官方键和措辞歧义都会影响逐题解释，所有计分均使用原键。[首批逐题记录](../results/system_one_recovery_20261202/analysis/scored.jsonl) · [确认集逐题记录](../results/system_one_recovery_20261202/confirmation_budget_scores/scored.jsonl)

下一阶段优先检验**模型能否低成本产生一个可验证的中间量，再交给 Pointer 决策**。开发集正确与错误中间量相差 5/8，历史选项盲生成证据也有正向信号。可以用开发题比较同预算的短中间计算、等长无关信息和仅最终数值，完整计入证据生成成本。对树形与短循环暂缓扩大训练；对于失败归因，现有 8 条轨迹的范围太窄，下一轮应按任务、框架和轨迹长度分层。Jev、Laya 以及 A3+B1 的组合仍待独立验证。

## 数据隔离与复现

* 96 道训练题、28 道开发题、28 道首批留出题和 96 道追加确认题相互隔离。追加确认在首轮之后冻结题单和五个已定方法，按公开内容、哈希和近重复规则抽样。AQuA 来自历史拟合池，CommonsenseQA 来自官方训练源，均用于项目内确认。上游预训练暴露未知。本轮没有在官方测试集或锁定归因集上选择方法、阈值、预算或训练超参数。[首轮协议](../configs/system_one_recovery_20261202.json) · [确认集协议及指纹](../results/system_one_recovery_20261202/confirmation_plan.json)
* 裸底座为 Qwen3.5-4B-Base 的 `1001bb4…`，KEV 为本地实际快照 `6cfce5c…`，未合并的 rank-16 LoRA、256 维 Pointer Head，backbone 使用 BF16，Pointer 使用 FP32。两台服务器使用 RTX 3090，主运行的 Torch、Transformers、PEFT 分别为 2.6.0、5.22.1、0.21.2。原生 16 道 AQuA 的整组 logits 与历史输出逐值相同。核对了 96 个确认集前缀和 192 个本地重新解码的补全。独立审计复算首批 744 行分层指标和全部路由选择。[模型环境](../results/system_one_recovery_20261202/native/start.json) · [确认解码核验](../results/system_one_recovery_20261202/confirmation_lm/verification.json) · [独立评分审计](../results/system_one_recovery_20261202/independent_audit_b5ef118a1458.json)
* 从工程根目录运行 `python scripts/system_one_panel.py` 和 `python scripts/system_one_confirmation.py` 可校验冻结题单。各 GPU 采集目录的配置记录了实际 argv、checkpoint 和输入哈希。首批汇总入口为 `scripts/system_one_recovery_score.py`，按 `analysis/score_inputs.json` 中列出的八份原始文件依次传给 `--raw`。预算和线上复算入口为 `scripts/system_one_followup_score.py` 的 `pilot`、`confirmation`、`singleton`；确认复算按文件名顺序传入 `confirmation_lm/part_*.jsonl` 的 12 份原始分片。最后运行 `python scripts/system_one_recovery_plot.py`。主材料均位于新实验目录，旧实验只读复用。[评分代码](../scripts/system_one_recovery_score.py) · [预算与线上复算代码](../scripts/system_one_followup_score.py) · [首批指标](../results/system_one_recovery_20261202/analysis/metrics.csv)
