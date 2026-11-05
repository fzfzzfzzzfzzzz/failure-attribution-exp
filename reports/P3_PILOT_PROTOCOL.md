# P3 小规模试训协议（训练前冻结）

本轮仅审查数据、验证原生训练合同，并做 8 条烟测和 128 条单次试训。
这不是完整 P3：不跑全训练集、超参搜索、三随机种子、Pro-test、框架留出、原版 Who&When，也不启动 P4/P5。

## 数据与监督

原始划分与 P1/P2 输入规则保持冻结。对公开任务文本作 5-word shingle Jaccard≥0.80、
规范化精确文本及共享 UUID 复审；额外隔离 4 条训练记录所属组，保留 1181 条可用训练记录。
用 seed=42 按框架轮转选 128 个不同任务组，不依据标签难度选样。
分布为 debate 36、DyLAN 35、Magentic 35、MetaGPT 22；45 条需原有压缩规则，最大输入 8189 tokens。
开发集固定 140 条；烟测取每框架最长、最短各一条，共 8 条。

输入仅含 P1 v3 的公开 state、问题和完整候选集合，不加参考答案、解释或标签。
Pro 轮次标签有多解时，取同时符合标注 Agent 与 Step 的候选交集，均匀 soft target。
128 条中 114 条单正例、14 条双正例。原生 schema 的 scalar label 仅作必需字段，
原生 soft-target CE 使用完整分布。CPU 合同检查训练/服务输入 token 一致、label 不进入 token、
原生 loss 覆盖所有正例、8K context 不丢样本。仅启用原生候选排列增强，所有其他增强关闭。
训练进程只准读取本次所需的脱敏训练文件；推理进程不准读取标签；评分在模型退出后独立运行。

## 训练与比较

lab158 单张空闲 RTX 3090，原 Kev revision 与底座 revision 不变。
原生 kev.train warm-start；冻结 BF16 backbone，训练 rank16/all LoRA 与 256 维 pointer head。
seed42，1 epoch，lr2e-5，batch1，gradient checkpointing；烟测 accum1、试训 accum8。
试训从原始 Kev 初始化，绝不从烟测继续。完整配置见 configs/p3_pilot.yaml。

原生 BF16 训练 checkpoint 以 unmerged LoRA 服务，故固定三组 dev-only 推理：

1. zs_merged_reference：原 P1/P2 部署路径参考。
2. zs_unmerged_matched：相同 BF16 unmerged 路径的零样本基线（主对照）。
3. pilot_ft_unmerged：128 条试训 checkpoint。

三组均使用同一 140 个公开请求、候选顺序和压缩规则，T=1，不拟合温度。
报告 Agent/Step/Joint、框架分层、训练损失/梯度、延迟、实际 CUDA 峰值与错误案例。
主差值为 FT 减 matched ZS；配对 bootstrap 固定 seed42，2000 次，另按任务组重采样检查相关性。
开发结果用于可行性判断，不作为独立测试或泛化证据；不依据本轮开发分数追加搜索。

## 资源与记录

每阶段前检查 GPU 空闲，运行中若发现其他作业则退出本实验，绝不终止他人进程。
进程组退出清理、父进程死亡信号、单阶段/全流程超时；保存 GPU 前后状态与异常日志。
训练 run 名不可覆盖；数据、配置、源码哈希及全部模型输出留档。

复跑（需新建不可覆盖的实验版本；命令默认拒绝覆盖 checkpoint 和预测）：

```bash
.venv-p2/bin/python scripts/validate_p3_contract.py
.venv-p2/bin/python scripts/run_p3_pilot.py
```

实际执行补记：初版监督器在第一组 dev 推理正常结束后，立即检查利用率，
遇到显存已完全释放而 GPU 利用率仍短暂为 100% 的采样滞后，自动停止并清理。
原协议、原训练/推理源码与已有输出保持冻结。使用单独的 `resume_p3_pilot.py`
仅续跑尚未开始的阶段，增加最长 45 秒、连续两次空闲采样的等待；仍遇到其他进程立即退出。
续跑控制器 SHA256 和原异常记录单独留档，不重新训练烟测或重跑已完成预测。
