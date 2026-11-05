# P3 小规模试训实际结果

本轮仅完成数据复审、8 条训练烟测、128 条单次试训，以及三组固定 Pro-dev 140 条评测。
**完整 P3 尚未完成；没有运行独立 Pro-test、整框架留出或原版 Who&When 测试，P4/P5 未启动。**

dev 含 66 个任务组；标签只作训练损失目标或退出模型后的离线评分，不进入模型 token。
试训前配置、数据与代码已冻结；没有按本轮分数追加调参、选择多个 checkpoint 或修改测试集。

## 开发集准确率与成本

|模型路径|Agent|Step|Joint|p50 / p95端到端|峰值 allocated / reserved GiB|
|---|---:|---:|---:|---:|---:|
|ZS merged 参考|60.00%|46.43%|37.14%|0.908s / 1.858s|10.054 / 13.406|
|ZS unmerged 主基线|60.00%|45.71%|37.14%|0.986s / 2.014s|10.107 / 14.551|
|FT unmerged 128条|75.00%|67.14%|62.86%|1.001s / 2.034s|10.107 / 14.551|

均为 lab158 单张 RTX3090，单并发、BF16、原生 System One choice，所有 140 条均计入分母。
每组各有一次独立人工合成 warmup，已排除在表外。延迟为请求端端到端时间；逐条 CUDA 同步模型时间另存原始响应。
三组逐条 state、候选集合及顺序、压缩后请求 SHA256 和 input token 数均一致，T=1，不拟合校准温度。
原生 BF16 微调 checkpoint 使用 unmerged LoRA；因此 **FT − ZS unmerged 是主比较**。
merged 组仅作部署路径参考，两种零样本路径有 3/140 次选步不同，不能把其差异归因于学习。

|FT − matched ZS|差值 pp|trace 配对95% CI pp|任务组配对95% CI pp|
|---|---:|---:|---:|
|agent|+15.00|[+5.71, +23.57]|[+5.52, +25.36]|
|step|+21.43|[+12.14, +30.71]|[+10.69, +32.26]|
|joint|+25.71|[+16.43, +35.71]|[+15.07, +36.42]|

bootstrap 固定 seed42、2000 次。任务组重采样保留组内相关性，样本加权计算差值。
这仍是开发集上的一个 seed、16 次优化更新的小试验，不提供独立测试泛化结论。
Joint 配对转移：{'improved': 45, 'both_wrong': 43, 'both_correct': 43, 'regressed': 9}。

## 框架与长度分层

|框架|N|ZS unmerged Agent / Step / Joint|FT Agent / Step / Joint|
|---|---:|---:|---:|
|debate|52|67.31% / 67.31% / 50.00%|88.46% / 75.00% / 67.31%|
|dylan|11|0.00% / 27.27% / 0.00%|36.36% / 54.55% / 36.36%|
|magentic-one|69|69.57% / 36.23% / 36.23%|72.46% / 63.77% / 63.77%|
|metagpt|8|12.50% / 12.50% / 12.50%|62.50% / 62.50% / 62.50%|

ZS unmerged 主基线 框架 macro Agent/Step/Joint：37.34% / 35.83% / 24.68%。
选首候选 19/140，末候选 42/140；这只是位置描述，不能单独证明或排除位置捷径。

- 完整8K内轨迹：N=118，Agent/Step/Joint=65.25% / 47.46% / 40.68%。
- 压缩长轨迹：N=22，Agent/Step/Joint=31.82% / 36.36% / 18.18%。

FT unmerged 128条 框架 macro Agent/Step/Joint：64.95% / 63.95% / 57.48%。
选首候选 24/140，末候选 39/140；这只是位置描述，不能单独证明或排除位置捷径。

- 完整8K内轨迹：N=118，Agent/Step/Joint=77.12% / 68.64% / 66.10%。
- 压缩长轨迹：N=22，Agent/Step/Joint=63.64% / 59.09% / 45.45%。

## 开发结论与失败模式

本轮开发集结果支持继续研究专用微调：主对照 Joint 从 52/140 提高至 88/140，四个已见框架的 Joint 均提高。
但 FT 仍有 52/140 个 Joint 错误；9 条原本正确的样本发生退化，不能将总体提高解释为所有错误类型都改善。
压缩长轨迹 FT Joint 为 10/22，DyLAN 为 4/11；这两部分仍是后续正式 P3 需要复核的薄弱点。

- 改善例 gaia_magentic-one_0030：ZS 选 coder/s0006，FT 选标注的 orchestrator/s0001；公开任务要求 April，委派却改为 beginning of 1977。
- 退化例 gaia_magentic-one_0048：coder/s0002 编造 left 的反义词是 east，ZS 选对该步，FT 却选 orchestrator/s0001。
- 共同错误 gaia_magentic-one_0004：coder/s0002 给出 right，orchestrator/s0003 最终改成 left；两模型都选 s0002，漏掉下游改坏答案的标注位置。

上述是公开摘录与 benchmark 标注的人工对照，不是模型生成解释，也不提供独立反事实修复证明。完整配对案例见 P3_FAILURE_CASES.md。
先不追加本轮超参搜索；正式 P3 应固定训练预算与 checkpoint 规则，再用独立测试和整框架留出验证该信号。

## 训练与数据审查

额外近重复复审隔离了 4 条训练记录所属任务组，原冻结划分未改；1181 条剩余训练记录中，
按公开任务组、框架轮转固定选择 128 条，36 debate / 35 DyLAN / 35 Magentic / 22 MetaGPT。
128 个不同任务组；45 条按 P1 v3 规则压缩。训练 114 条单正例、14 条双正例；候选全集保持不变。
多解以 Agent 与 Step 联合有效候选的均匀 soft target 监督，scalar label 仅满足原生 schema。
使用原生 kev.train：冻结 BF16 底座、rank16/all LoRA + head256；seed42、lr2e-5、1epoch、batch1、checkpointing。
烟测 accum1；试训 accum8，均从相同原始 Kev 初始化。候选仅作原生排列增强；none/distractor/replay 全关闭。

沿用原生 AdamW(weight_decay=0.01)、OneCycleLR(pct_start=0.1)、全局梯度裁剪1；LoRA alpha32、dropout0.05。

|训练|实际条数|优化步|总耗时秒|CUDA allocated / reserved GiB|梯度最大范数|
|---|---:|---:|---:|---:|---:|
|smoke|8|8|151.99|14.646 / 15.254|109.386|
|pilot|128|16|2079.08|14.762 / 15.906|26.506|

公开输入分布（与标签无关；用于解释开发集权重）：

|划分|N|需压缩|输入 tokens 中位数 / 最大值|候选数中位数 / 最大值|
|---|---:|---:|---:|---:|
|pilot_train|128|45|5300 / 8155|6 / 19|
|dev|140|22|3752 / 8189|6 / 21|

试训按框架平衡，而冻结 dev 包含 52 debate、11 DyLAN、69 Magentic、8 MetaGPT；
因此同时报告 micro 与框架 macro。DyLAN dev 的 11 条全部压缩，不能把该框架差异直接解释为单一模型能力差异。

训练梯度与权重变化已校验；逐 microbatch 损失完整保存。不同 microbatch 对应不同样本，不能把首末损失之差当作收敛证据。
本轮沿用正确但较慢的 PyTorch causal-conv / gated-delta 回退，没有为提速改模型实现。
CPU 原生训练合同与服务 token 一致性检查通过，52 项检查通过；实际训练和推理受 Landlock 文件读取隔离。
训练只可读本次脱敏训练文件，推理不可读私有标签。标签解释与任务参考答案均未输入模型。
所有本实验模型进程已退出，资源清理记录见 results/environment/p3_gpu_after.json；没有终止他人进程。

GPU0 始终未与他人 CUDA 作业共用；运行后段其他 GPU 出现他人作业，本实验没有干预。
同机顺序测量并非整机独占，主机负载变化可能影响小幅延迟差；释放后状态另存 p3_gpu_settled.log。

第一组评测结束时，初版监督器因 GPU 利用率采样滞后触发退出，显存已释放且 own_live_children 为空。
原异常与结果留档，独立续跑控制器增加有界空闲等待，只执行未启动阶段；未改原冻结训练/推理代码和协议。

## 可复现记录与限制

协议哈希 `ece73f94de2eec88e3efe3004c30cb41e9d8990862984f475c10869454d4f12f`；运行源码哈希 `98c65a7d7f4f46b8e8fcd05342890de6bf5d6bec1a464a07dcf9300a1dcad67f`。
实际训练 Git commit 见 results/p3_pilot/training_source_commit.txt；原生上游、底座和 Kev revision 保持 P1/P2 固定版本。
协议详见 P3_PILOT_PROTOCOL.md；结果、420 条原始响应、配对案例、全部错误 CSV、loss 与两个 checkpoint 均保留。
原始成功轨迹 ID 不全，文本相似度和公开 UUID 检测不能证明没有语义改写重叠；该限制仍保留。
本轮 Pro-dev 的 FT 分数与 P2 原版184条的 Qwen 分数属于不同数据，不能据此判断微调 Kev 已超过 Qwen。
历史 P1/P2 测试结果未覆盖。本轮没有新增独立测试结果，也不把 pilot 标记为完成正式 P3。

下一步应先据开发集失败与资源数据决定正式 P3 训练预算；正式训练需完整 train、多 seed，
在事先固定的 checkpoint 选择规则后，再统一评测 Pro-test、框架留出和原版184条。P4/P5 仍待另行决定。
