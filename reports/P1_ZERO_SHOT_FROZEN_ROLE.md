# P1 Kev-4B Zero-shot — 实际结果

**状态：实际执行完成，未进行微调。**

原版测试 184 条 / 已尝试 184 条 / 排除 0 条。无效输出和超时仍计入分母。20 条 Pro-dev smoke 与三个 Prompt 各 100 条 Pro-dev 比较在锁定测试之前完成，随后冻结配置和源码哈希。

主 Prompt：v3；随机种子 42；原顺序为主结果，另外两种候选排列仅作稳健性补充。

## 主结果

|子集|N|有效输出|Agent Accuracy|Step Accuracy|Joint Accuracy|
|---|---:|---:|---:|---:|---:|
|Micro overall|184|184|35.33%|14.67%|14.13%|
|algorithm_generated|126|126|38.89%|15.08%|15.08%|
|handcrafted|58|58|27.59%|13.79%|12.07%|

两子集 macro：{'agent_accuracy': 0.3323754789272031, 'step_accuracy': 0.1443623426382047, 'joint_accuracy': 0.13574165298303228}。按轨迹 bootstrap（2,000 次，seed 42）的 95% CI：{'agent': {'low': 0.28804347826086957, 'high': 0.41847826086956524, 'samples': 2000, 'seed': 42}, 'step': {'low': 0.10326086956521739, 'high': 0.20108695652173914, 'samples': 2000, 'seed': 42}, 'joint': {'low': 0.09239130434782608, 'high': 0.1956521739130435, 'samples': 2000, 'seed': 42}}。

Agent 由同一预测 step 的实际执行者派生；未独立选择 Agent 后拼接结果。原版 24 条 Agent/Step 标注冲突保留原样，未修复或剔除。其诊断分桶仅作解释，不替代 184 条主结果。

## 实际成本与环境

机器：lab151，单张 GPU 0 / NVIDIA GeForce RTX 3090，单并发；dtype=bfloat16；attention=sdpa。

主评测模型计算总时长 191.708 GPU-seconds；端到端逐轨迹总计 228.027 秒。端到端包含编码、请求落盘、HTTP、模型与解析。warmup 单独保存在 warmup.json，不计入逐轨迹分位数。

端到端延迟：{'p50': 837.0526926591992, 'p95': 2798.294357024133, 'sum_all_attempts': 228027.38514635712}；CUDA 峰值已分配显存：10268.22998046875 MiB。legacy 字段名 peak_vram_mb 的单位是 MiB（2^20 bytes）；这是 PyTorch allocation，非整卡 nvidia-smi 总占用。

代码 revision：821ad0765b3efefe2c292e0b36a0c8906070db24；源码哈希：77cb308474627785a795802995fa434def367db2de2b4ddd4c3872be56a9333a；配置哈希：040998556a48a0e5bcb80798c1c13debcf570bc69eb85c2cfe8011045f0489eb。

Kev revision：6cfce5c2fa4b4bd64026336ab649c5ca78857d52；base revision：1001bb4d826a52d1f399e183466143f4da7b741b；Kev 源码：2074cc44256200bb37540103fa4572901faa10f3。完整依赖和绑定到的 DeltaNet/卷积 kernel 见 results/environment。

文件访问隔离：python_audit_only。该服务器旧内核不支持 Landlock；私有标签由独立离线评分进程读取，推理 Python 文件 API 拒绝读取 private_labels/raw/reports，输入另经字段白名单重建。未将其表述成内核沙箱。

## 长轨迹

|桶|N|Agent|Step|Joint|
|---|---:|---:|---:|---:|
|full_within_8k|134|38.06%|18.66%|17.91%|
|long_over_8k|50|28.00%|4.00%|4.00%|

所有轨迹保留步骤 ID / Agent / 时间顺序；统一 head/tail/error-line 压缩，与标签无关。完整/使用 token 数和每个被裁切字段保存在预测 request_records 中。候选数均未超 255；分层策略没有在该原版测试集触发。

## 候选排列稳健性（不选择最佳一次替换主结果）

|排列|N|Agent|Step|Joint|
|---|---:|---:|---:|---:|
|原序（主）|184|35.33%|14.67%|14.13%|
|shuffle seed 42|184|31.52%|15.22%|13.59%|
|shuffle seed 43|184|29.89%|15.76%|14.67%|

## Dev Prompt 比较

|Prompt|Dev N|Joint|预测首/末步次数|
|---|---:|---:|---|
|v1|100|31.00%|{'last': 20, 'first': 13}|
|v2|100|25.00%|{'last': 18, 'first': 13}|
|v3|100|34.00%|{'last': 27, 'first': 12}|

## 文献参照，非本机复现

[EMFA 论文 Table 1 / 实验设置](https://arxiv.org/html/2610.11600v1) 报告 GPT-4o、三次独立运行平均、默认不使用任务标准答案。这里只引用其数值；没有运行 EMFA，也不作跨硬件速度比较。

|文献方法|子集|Agent|Step|Joint|
|---|---|---:|---:|---|
|EMFA / GPT-4o（文献）|Hand-Crafted|74.14%|32.76%|未报告|
|EMFA / GPT-4o（文献）|Algorithm-Generated|66.67%|50.00%|未报告|

本次 Kev 和文献的模型、训练与输入处理不同，不能将差异解释为架构的因果优势。定位指标也不等于任务修复成功率。

## 案例与下一步

成功/失败各最多 5 例的实际步骤、上下文和离线标注见 FAILURE_CASES.md；所有误判见 cases_top_errors.csv。模型只给 choice 概率，不会生成错误原因，任何因果说明均为离线分析。

P2–P5 未执行。先据本轮真实误差、长轨迹和候选顺序敏感性决定是否推进 Qwen 对照或微调；训练配置仍禁用。
