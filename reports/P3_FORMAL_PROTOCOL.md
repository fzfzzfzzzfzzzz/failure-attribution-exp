# 正式 P3 预注册协议

本轮按用户授权开展正式多种子微调及独立测试。实验状态以 `results/p3_formal_v1/status.json` 为准；
本文是训练前协议，不能据此认定任何正式训练或测试已经完成。

## 数据和输入

原 Pro 分组划分和原版184条保持冻结，沿用试训复审额外隔离的4条训练记录。
训练集1181条、dev140条、Pro-test132条、MacNet整框架留出279条、原版Who&When184条。
正式训练使用全部1181条，而非试训的128个任务组子样本。
重做公开文本相似度/UUID复核并要求隔离名单完全一致，原始数据与历史预测哈希不变。

严格复用 P1 v3 Prompt、完整候选及原序、8192 tokens预算、head/tail/error-line压缩规则。
原版184条逐条与P2保存的实际请求及序列化SHA256相等。
保留多解轮次标注，以同时满足Agent/Step的候选交集均匀soft target；scalar label仅作原生schema字段。
训练标签只用于loss，不进入神经网络token；训练进程只读批准的训练文件，推理进程禁止读取私有标签。
数据准备只解码train/dev标签；所有独立测试标签在选参锁定且全部模型退出后才解码评分。

## 预先固定的训练与选择

- 6次独立训练：学习率1e-5/2e-5 × seed42/43/44，各1 epoch。
- 每次从同一个固定原始Kev checkpoint初始化；不从pilot或其他seed继续训练。
- 原生kev.train；冻结BF16底座，rank16/all LoRA(alpha32/dropout0.05)与head256。
- batch1、accum8、checkpointing；原生AdamW(weight_decay0.01)、OneCycleLR(pct_start0.1)、全局clip1。
- 仅原生候选排列增强；none/distractor/replay/KL/anchor关闭。
- 每次仅保存并使用最终epoch checkpoint，预期148次优化更新；不选择测试表现最好的seed。
- 仅按dev四框架macro Joint的三seed均值选择学习率；同分依次看micro Joint均值、较低学习率。
- 选中档的全部3个seed进入独立测试；selection及其SHA256 gate在首次独立测试前锁定。
- T=1，不拟合温度；不根据测试结果继续调参。P4/P5禁用。

## 独立测试与报告

匹配的原始Kev BF16 unmerged基线及所选档3个FT checkpoint，各评测132/279/184条。
三者数据划分均不因输出难度而变化，非法输出/超时留在分母，固定零重试。
保留每条原生响应、概率、公开请求SHA256、选步/Agent、tokens、压缩记录、端到端及CUDA同步延迟、显存。
报告每个seed和三seed均值±样本标准差、Agent/Step/Joint、各框架macro、Who两子集与长度桶。
配对bootstrap 2000次、seed42，同时按trace和任务组重采样；均值差CI条件于观察到的3个训练seed。
Pro用原冻结任务组，Who补充按规范化公开query分组；与种子方差分开解释。
不将3个seed当作3倍独立测试样本，不把选择最优seed或投票集成混入主表。
只在Pro-test提高而框架留出/Who无提高时，应如实报告数据口径差异或过拟合。
原始成功轨迹ID不全造成的残余语义重叠风险继续保留。

## 资源、恢复与状态

仅使用lab158当前空闲的GPU0；GPU1–7有他人作业，完全不干预。
每阶段连续两次确认GPU0无外部CUDA进程、≥21GiB空闲且利用率≤5%；允许有界等待利用率采样恢复。
运行中若外部作业进入GPU0，停止本实验并清理本实验进程组，绝不终止外部PID。
监督器脱离SSH会话运行；模型子进程有父进程死亡信号，异常/信号/超时均清理自身进程组。
单次训练上限8小时、等待空闲上限24小时、流程上限72小时；只用一张卡，六次训练按试训速度估计约一天以上。
checkpoint及预测不可覆盖；仅允许跳过已经完整验证的完成阶段。部分训练/部分预测需检查并显式恢复，不能静默重跑。
状态每15秒更新。完整流程自动执行dev选参、独立推理、模型退出后的评分和报告；失败则保留日志、释放资源并停止。

```bash
.venv-p2/bin/python scripts/p3f_contract.py
.venv-p2/bin/python scripts/p3f_run.py --launch
.venv-p2/bin/python scripts/p3f_run.py
```

最后一条只查看状态，不加载模型；正式结果仅在全部实际运行及验收后写为完成。
