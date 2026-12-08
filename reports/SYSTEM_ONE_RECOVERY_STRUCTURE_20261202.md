# KEV 分层隔离、隐状态回灌与轻量训练

本阶段在 lab158 的 RTX 3090 上对 56 道固定题分别执行了 15 个结构或对照设置，共保存 840 条逐题预测。下表只使用开发集 28 题。模型训练只读取独立的 96 道训练题和对应标签。训练程序在读出开发集及评估集预测前保存参数，两类标签均未用于更新权重。

## 操作是否生效

- **A3 分层隔离。** 32 层中有 8 个全注意力层、24 个 Gated DeltaNet 层。与已有树形实现共享逐层隔离和决策融合规则。本实验固定原生序列、选项端点及物理位置。全注意力层使用分支掩码，线性注意力层将共享前缀及独立选项组织成独立的根到叶批次，决策位置对各分支的 mixer 输出取均值。前 16 层隔离后恢复普通因果序列，另设 32 层全部隔离的同位置对照。后期融合只沿因果方向传播。已有 E6 的位置按分支对齐，需分别报告。
- **干预测试。** 四个任务各取一条无标签输入，仅替换第一分支中的一个内容 token，保持长度和索引不变。最后一支所有位置的 FP32 隐状态在第 16 层的最大绝对变化均为 0；第 32 层变化范围为 1.597–3.618。BF16 对应为 0 和 1.5–3.5。纯因果逐层实现与原生整序列前向在这四题上的 logits 完全相同。[FP32 审计](../results/system_one_recovery_20261202/structure_audit_fp32/parity.json) · [BF16 审计](../results/system_one_recovery_20261202/structure/parity.json)
- **B2 隐状态回灌。** 保留原生所有候选端点的 key，将最后一个端点的最终隐藏状态归一化至句点 embedding 的 RMS，插在原生决策 marker 前。两轮时第二轮回灌上一隐状态。相同位置和相同调用次数分别输入固定句点、和原始 tied LM head 的贪心 token。生成对照使用原始完整词表的 argmax，固定 1 或 2 个 token，保存 ID 和实际解码文本。不生成最终答案文本。FP32 两轮缓存与逐次整序列重算的最大绝对 logit 差为 0.00000382，BF16 为 0.01846，四题 argmax 一致。句点同一检验为 0.00000191 及 0.08326。[隐状态与句点结果](../results/system_one_recovery_20261202/structure/predictions.jsonl) · [短 token 对照](../results/system_one_recovery_20261202/short_tokens/predictions.jsonl)
- **数值执行路径。** 结构组的零改动整序列前向在 56/56 题上与独立实现的 B1_0 logits 逐项相同。原生服务 E0 先建前缀再续算，BF16 下与上述实现的预测有 2/56 题不同，均为 RegisterMod10，ID 为 mod10-8-008、mod10-4-009。两者逐题最大 logit 差的中位数为 0.07534，最大为 0.50370。解释结构收益时应同时参考 E0 与 B1_0。[E0 与 B1_0](../results/system_one_recovery_20261202/native/predictions.jsonl)

## 开发集配对结果

| 方法 | 正确 / 28 | E0 错→对 | E0 对→错 | 单题中位耗时 ms |
|---|---:|---:|---:|---:|
| 原生整序列前向 | 12 | 0 | 0 | 130 |
| A3 前 16 层隔离 | 11 | 3 | 4 | 169 |
| A3 全 32 层隔离 | 12 | 3 | 3 | 208 |
| B2 隐状态 1 / 2 轮 | 12 / 12 | 0 / 0 | 0 / 0 | 240 / 294 |
| B2 句点 1 / 2 轮 | 12 / 12 | 0 / 0 | 0 / 0 | 241 / 300 |
| B2 贪心 token 1 / 2 轮 | 12 / 12 | 0 / 0 | 0 / 0 | 272 / 318 |
| 训练 query 缩放，原生 / B2 一轮 | 12 / 12 | 0 / 0 | 0 / 0 | 离线读出 |
| 训练原生决策 embedding，初始 / 训练后 | 12 / 11 | 0 / 0 | 0 / 1 | 131 / 130 |
| 训练额外 embedding，初始 / 训练后 | 12 / 12 | 0 / 0 | 0 / 0 | 130 / 130 |

分母为 E0 错 16 题、对 12 题。A3 会改变若干题目的正确性，两个结构均未取得净增益。B2 的输入位置和缓存确实参与计算，但本开发集的正确题集合在两种轮数和两种对照中均保持相同。此处测量同步后从编码输入至读出，batch=1。A3 是一次显式遍历层栈，逐层重复处理各候选的共享前缀；B2 依次执行前缀、各次单 token 计算和原生决策，1/2 轮对应 3/4 次 backbone 调用。每题每设置只计一次，跨设置的小延时差应结合噪声解释。[逐题计时和核对结果](../results/system_one_recovery_20261202/structure_dev_summary.json)

## 实际训练

- **q 向量缩放。** 对原生和 B2 一轮分别训练 256 个缩放残差，以全零残差初始化。固定 40 次全批 Adam 更新，学习率 0.01、平均平方 L2 系数 0.1。两者都使用同一 96 题和相同 listwise 损失。离线缓存精确分解的逐维 pointer 点积，训练前核验 256 维求和可恢复冻结 logits。已保存完整参数、训练曲线和逐题输出，未测单独部署训练后 head 的完整延时。[训练配置与参数](../results/system_one_recovery_20261202/trained_query/fit.json) · [逐题输出](../results/system_one_recovery_20261202/trained_query/predictions.jsonl)
- **B1 可学习 scratchpad。** 一组更新插入句点的 2,560 维 embedding 偏移，另一组在原生决策 marker 上训练相同维度偏移。两组的 backbone、LoRA 及 head 全部冻结，同数据同顺序各过一轮，梯度累积 8 题，12 次 Adam 更新，学习率 0.001。12 次更新均有非零梯度，最终偏移的 L2 范数分别为 0.244 和 0.253，训练用时 31.8 和 32.5 秒，峰值分别为 10,295 和 10,298 MiB。额外位置组取得与自身零偏移相同的开发集准确率。单轮小样本不足以评判更大规模训练。[训练配置](../results/system_one_recovery_20261202/trained_embedding/config.json) · [逐题输出](../results/system_one_recovery_20261202/trained_embedding/predictions.jsonl)

开发集没有支持扩大冻结 B2 轮数、或仅凭这次头部与 embedding 训练加大训练预算。A3 的纠错和破坏可以按题型和分支顺序进一步诊断。独立评估子集的整体和相对 E2 恢复率由主报告统一计算。

## 复现入口

各实验目录中的 manifest、config 或 fit 文件记录命令行、模型与数据哈希及设备信息。先运行分层与回灌脚本一次 FP32 审计和一次 BF16 采集，分别从训练清单与评测清单提取冻结 head 特征，再运行查询缩放拟合。额外 embedding 与短 token 对照可独立执行，指定新的输出目录避免覆盖。[结构与回灌](../scripts/system_one_structure.py) · [查询缩放](../scripts/system_one_train_query.py) · [额外 embedding 训练](../scripts/system_one_train_embedding.py) · [短 token 对照](../scripts/system_one_short_token.py) · [输出核对](../scripts/system_one_structure_review.py)
