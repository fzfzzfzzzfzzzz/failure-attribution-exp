# 原始 Qwen 与 KEV 在同一批中间值题上的比较

## 主要结果

同一批开发题上，**KEV 在直接给值时更准，原始 Qwen 在有足够生成预算时更擅长从条件算出所求量**。下表中，两个生成预算均按思考段外实际交出的答案计分。短预算由最终生成流的前 256 个 token 重放，文后另列最初预设的短预算结果。

| 作答方式 | 明示中间值 | 从条件推导 |
|---|---:|---:|
| 原生 KEV，一次前向 | 170/192（88.5%） | 85/192（44.3%） |
| 原始 Qwen，首步在六个字母中选 | 123/192（64.1%） | 37/192（19.3%） |
| 原始 Qwen，最多生成 256 token | 48/192（25.0%） | 87/192（45.3%） |
| 原始 Qwen，最多生成 1,536 token | 142/192（74.0%） | 160/192（83.3%） |

Qwen 长生成相对 KEV，在推导题上改对 86 道、改错 11 道，净增 **39.1 个百分点**，配对 95% 区间为［32.3，45.8］。在明示题上改对 10 道、改错 38 道，净减 **14.6 个百分点**，区间为［−19.8，−9.9］。同一实例的两种题面都答对，Qwen 有 126/192 对，KEV 有 80/192 对。用更严格的思考段外独立字母行规则，长生成的明示和推导正确数分别为 142 和 155，差异方向相同。[同口径逐题数据](../results/system_one_qwen_value_choice_20261203/analysis_visible_1536/per_question.csv) · [配对差异与置信区间](../results/system_one_qwen_value_choice_20261203/analysis_visible_1536/paired.csv)

## 同题对照

192 个开发实例各有两种题面。一种直接写出目标值，另一种给出计算条件。每对题的六个候选、顺序和正确字母相同。8 类中间量各有 24 对题，来自两个留出的表述模板。逐题核对数字后，明示题的正确数值在 192/192 条题干中都出现过，且是唯一与菜单重合的数字。推导题的正确数值在 0/192 条题干中以独立数字出现。这批题衡量模型能否在给定菜单时选中中间值。[原始题干与菜单](../results/system_one_native_value_choice_20261203/design/public.jsonl) · [题面和 token 核验](../results/system_one_qwen_value_choice_20261203/analysis/token_replay.json)

使用 KEV-4B 所依赖的 Qwen3.5-4B-Base 快照 `1001bb4d826a52d1f399e183466143f4da7b741b`。Qwen 的两个读法共用同一段题干和选项，均为零样本原始文本续写。首步读法在六个带前导空格的字母 token 中取最高分。生成读法要求模型写出简短计算，以单独一行 `Final answer: X` 作答。冻结的主解析取首个符合该格式的字母行。另用项目原有的可见答案解析器，排除未闭合思考段，并接受部分其他字母格式。两种规则都将无有效答案计错。原生 KEV 使用已有的逐题预测。[初始协议](../results/system_one_qwen_value_choice_20261203/design/protocol.json) · [Qwen 首步运行收据](../results/system_one_qwen_value_choice_20261203/online_first/complete.json) · [KEV 对照收据](../results/system_one_native_value_choice_20261203/online/complete.json)

## 单次前向和短预算生成

| 作答方式 | 题干明示数值 | 给条件自行推导 | 同一实例两种题面均正确 |
|---|---:|---:|---:|
| 原生 KEV | 170/192（88.5%） | 85/192（44.3%） | 80/192 |
| Qwen 首步在六个字母内选 | 123/192（64.1%） | 37/192（19.3%） | 37/192 |
| Qwen 生成，最多 256 token，约定答案行 | 50/192（26.0%） | 88/192（45.8%） | 22/192 |

首步读法在明示题上相对 KEV 改对 2 道、改错 49 道，在推导题上改对 16 道、改错 64 道。放开词表后，384/384 条输入的首选 token 都是双换行。六个字母合计占全词表概率的中位数为 15.2%，因此首步分数只反映在这六个字母之间的偏好。[首步盲核验](../results/system_one_qwen_value_choice_20261203/online_first/blind_verification.json)

Qwen 先写计算后，在推导题上相对自己的首步选择改对 77 道、改错 26 道，净增 26.6 个百分点，配对 95% 区间为［19.8，33.3］。相对 KEV 则改对 42 道、改错 39 道，净增 1.6 个百分点，区间为［−5.7，8.9］。例如，首期利息题给出本金 9,600、年利率 5%、期限 4 个月。KEV 选 100，Qwen 首步选 60，生成算出 9,600 × 5% × 4 ÷ 12 = 160，选对了 F。该例的逐题标识为 `v3bd0f488d24a829fa702`。[逐题结果和计算文本](../results/system_one_qwen_value_choice_20261203/analysis/per_question.csv) · [配对区间与改对改错](../results/system_one_qwen_value_choice_20261203/analysis/paired.csv)

短预算经常在模型交卷前耗尽。明示题有 142/192 条到顶，推导题有 95/192 条到顶。按约定格式交卷的分别为 51、92 条，其中 50、88 条正确。只算交卷的题会挑出更容易及时完成的一部分。换用旧的可见答案解析器，两组在全体 192 题上的正确数变为 47 和 80。为检验预算影响，在保留以上预设主结果后，沿用项目早先实验的 1,536 token 预算复跑。[终止、格式和正确率](../results/system_one_qwen_value_choice_20261203/analysis/generation_status.csv) · [补充实验冻结记录](../results/system_one_qwen_value_choice_20261203/design/budget_audit.json)

区间按题型和模板分层，在同一原始实例上配对重抽 10,000 次。同模板内多个实例共享题面，区间描述这批模板内的差异。全程使用开发集，未训练模型或用确认集选预算。[评分脚本](../scripts/system_one_qwen_value_score.py) · [评分核验](../results/system_one_qwen_value_choice_20261203/analysis/verification.json)

## 长预算与答案停止位置

1,536 token 是项目早先生成基线用过的预算。此次在观察到短预算大量到顶后将它用于补充诊断。逐题核对全部 384 条旧输出作为长输出的 token 前缀，原先提前停止的 147 条输出及停止原因全部复现，52 个批次的题目成员和顺序一致。原先到顶的 237 条中，169 条在延长后交出约定答案行或遇到 EOS，其余 68 条仍到顶。[前缀与批次审计](../results/system_one_qwen_value_choice_20261203/online_generate_1536/prefix_audit.json)

沿用短预算的约定答案行，明示题由 50 升至 142/192，推导题由 88 升至 155/192，两种题面都答对的有 124 对。推导题相对 KEV 改对 83 道、改错 13 道，净增 36.5 个百分点［29.7，43.8］。这条规则在思考段里遇到格式正确的答案行也会停机。20 条明示输出和 38 条推导输出以这种方式停在思考段中。对同一批文本只解析思考结束后给出的答案，正确数降为 122 和 123。58 条中有 57 条在思考段里写了正确字母，原停机规则使这些题后续的最终作答无法从已生成的文本判断。[逐题长短对照](../results/system_one_qwen_value_choice_20261203/analysis_1536/per_question.csv) · [答案出现位置](../results/system_one_qwen_value_choice_20261203/analysis_1536/answer_location_1536.json)

原停止规则下，短、长预算实际平均生成 205 和 578 个 token，52 批累计用了 533 和 2,417 个 GPU 秒。长预算平均多生成 1.82 倍 token，批推理 GPU 总时间约为短预算的 4.53 倍。两次使用的并行 GPU 数量不同，单请求延迟需要另用相同并发配置测量。[逐批成本核对](../results/system_one_qwen_value_choice_20261203/online_generate_1536/budget_cost_audit.json)

## 以模型实际交出的答案比较

保持 1,536 个生成 token 的总上限，只允许思考段外的完整答案行触发停止。补全受原规则影响的 58 条输出，所有原 token 前缀逐条一致，另外 326 条完整复用。用项目既有的可见答案解析器计分。明示题的 20 条提前停止记录在补全后全部交出正确答案。推导题的 38 条中有 37 条最终交出正确答案，1 条仍未交出可解析的答案。[可见答案协议](../results/system_one_qwen_value_choice_20261203/design/visible_stop_audit.json) · [合并核验](../results/system_one_qwen_value_choice_20261203/online_visible_1536/merge_audit.json)

| 中间量（每行每种题面 24 题） | 明示 · KEV | 明示 · Qwen 长生成 | 推导 · KEV | 推导 · Qwen 长生成 |
|---|---:|---:|---:|---:|
| 香蕉总数 | 24 | 22 | 16 | 22 |
| 糖果净增量 | 17 | 11 | 17 | 12 |
| 下坡速度 | 16 | 15 | 4 | 17 |
| 首期利息 | 24 | 23 | 13 | 23 |
| 有大学学历、无研究生学历的人数 | 24 | 11 | 6 | 17 |
| 机器净运行分钟数 | 24 | 24 | 12 | 24 |
| 折扣前原价 | 17 | 12 | 4 | 24 |
| 所需工日 | 24 | 24 | 13 | 21 |
| **总计** | **170** | **142** | **85** | **160** |

推导题上，Qwen 长生成在 7/8 类题里答对更多。以原价题 `ve12ab39667483b175e9c` 为例，两笔款项为 10 和 47.6 卢比，减价 40%。KEV 选 108，Qwen 首步选 90，Qwen 生成算出 (10 + 47.6) ÷ 0.6 = 96 并给出正确选项。糖果题 `vf0b8acb1e9cf804f359c` 是反例。三份糖果合计变化为 −11 + 10 + 5 = 4，KEV 答对，Qwen 用完长预算仍没有交出有效字母。[逐题对照与生成全文](../results/system_one_qwen_value_choice_20261203/analysis_visible_1536/per_question.csv) · [逐题型及模板统计](../results/system_one_qwen_value_choice_20261203/analysis_visible_1536/accuracy.csv)

推导题平均生成 474 个 token，中位数 291；明示题平均 697 个，中位数 388。修正停机后共有 69 条到顶，明示和推导分别是 47、22 条。Qwen 在推导题上表现出的优势带有逐步生成的计算成本。明示题全都可以直接匹配数值，KEV 在其中保持优势，故这批数据不支持“KEV 普遍读不到给定中间值”的解释。[全部生成耗费](../results/system_one_qwen_value_choice_20261203/online_visible_1536/budget_cost_audit.json) · [分组有效率和到顶数](../results/system_one_qwen_value_choice_20261203/analysis_visible_1536/generation_status.csv)

比较同时改变了输入格式、适配权重、输出头和可用的串行计算。要定位差距来源，下一步宜让加载 KEV LoRA 的同一底座接原词表头，沿用本次题面、可见答案规则与相同预算生成，再与裸 Qwen 比较。若适配后仍能解出这些题，就有依据优先研究如何让 KEV 的一次决策利用部分计算过程。
