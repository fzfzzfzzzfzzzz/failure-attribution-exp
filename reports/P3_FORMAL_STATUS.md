# 正式 P3 状态（更新于2026-11-07）

2026-11-07 14:45（北京时间）已补完整断点恢复并重新启动正式P3，目前为train/lr1e-5_s43。
恢复验收：64项自动检查通过；17条训练样本、两次跨进程重启，每组2004个张量/101334020个元素逐位一致。
验证在单独的确定性诊断环境完成，正式CUDA设置保持原样；详见[P3_FORMAL_RECOVERY.md](P3_FORMAL_RECOVERY.md)。
seed42原checkpoint与140条dev复用；旧seed43失败记录已归档，新seed43从固定原始初始化重跑。
Prompt、候选、8192预算、原训练/选择/测试协议不变，P4/P5未启动。正式P3尚未完成。

## 恢复前状态（历史记录）

恢复前为stopped_with_error。
监督器于2026-11-06 14:34:52（北京时间）在train/lr1e-5_s43期间触发外部GPU占用保护并退出。
gpu_after.json记录own_live_children=[]；本次实时核查lab157八张GPU无计算进程，未重启作业。

已完成1/6组训练（lr1e-5/seed42）及该组140条dev，140合法、零重试。
seed43中断于996/1181次forward，最后日志耗时12687.51秒，约3小时31分钟；目录只有training_config.json，
没有可恢复的adapter、head或optimizer/scheduler/RNG状态。其余4组训练尚未开始。
Pro-test132、MacNet279、原版184的本轮正式FT/匹配ZS测试均未开始；学习率未选择，heldout gate未打开。
诊断归档已自动同步本地并验证1970个清单文件，验收状态为verified_diagnostics_not_completed。

## 单种子dev中期观察（不用于变更本轮协议）

|模型|N|Agent|Step|Joint|
|---|---:|---:|---:|---:|
|先前匹配ZS unmerged dev基线|140|60.00%|45.71%|37.14%|
|128条pilot、lr2e-5/seed42|140|75.00%|67.14%|62.86%|
|1181条正式训练、lr1e-5/seed42|140|82.86%|81.43%|77.14%|

上述准确率使用同一冻结dev标签离线计算，未读取独立测试标签；不同训练规模及学习率的行不是单因素消融。
当前全量单种子仍有32条Joint错误；框架macro Joint为69.38%。DyLAN为6/11，MetaGPT为5/8，样本数很小。
完整中期指标与32个错误定位对照保存在results/p3_formal_v1/interim_analysis/lr1e-5_s42_dev.json。
该记录不选择学习率、checkpoint或seed，也不标记正式实验完成。

当前失败案例gaia_magentic-one_0004：Coder/s0002正确回答right，Orchestrator/s0003最终改成left；
模型仍选Coder/s0002，标注为Orchestrator/s0003。模型仍会混淆正确中间步骤与后续改坏结果的步骤。

## 后续改进建议（尚未实施）

优先增加LoRA完整训练状态的周期快照，在optimizer step边界原子保存权重、优化器、调度器、RNG和数据位置，
并先验证中断恢复与连续运行一致。当前原生LoRA路径不支持直接沿用full_ft的resume参数。
本轮已冻结的模型源码、Prompt、候选和预算保持不变；恢复实施需单独记录版本，不能覆盖失败目录或混用协议。

后续可分别验证框架损失加权和经人工核验的难负例排序损失。训练分布为Magentic648、Debate349、DyLAN130、MetaGPT54；
在不改变候选和推理接口的前提下，研究减少框架偏重、提高关键步骤相对易混淆候选的分数。
排序训练的通用依据见[RankNet论文](https://www.microsoft.com/en-us/research/publication/learning-to-rank-using-gradient-descent/)，
但其在本任务的收益尚未验证，负例只来自允许的训练数据，不把所有未标注步骤直接视为已核验负例。

训练日志显示causal-conv和gated-delta均走慢速PyTorch回退。
[NVIDIA说明](https://docs.nvidia.com/nemo/rl/nightly/guides/models/qwen/qwen3-5.html#flash-linear-attention-performance)
说明Qwen3.5相关FLA/causal-conv优化路径；本机兼容性、梯度一致性和实际提速必须在独立环境验证，不替换当前冻结运行时。
[LoRA+论文](https://arxiv.org/abs/2402.12354)的A/B分组学习率可作为后续小型消融，不能假定必然优于当前LoRA。
以上建议未启动新训练，P4/P5未启动。

## lab157启动快照（2026-11-06，历史记录）

2026-11-06 11:00:04（北京时间）已在lab157 GPU0实际续跑，监督器PID3901811。
复用lab158已完整训练的lr1e-5/seed42最终checkpoint，未重训、未覆盖原权重。
11:04快照：该checkpoint的140条dev原生System One推理已实际完成，140条合法、零重试。
当前为lr1e-5/seed43真实训练，已观测forward/backward及有限loss；剩余训练和评测由原监督器自动执行。
原协议、冻结模型源码、Prompt、候选和8192预算不变；P4/P5未启动。
36459项文件/链接校验、58项测试、全部1181条原生合同通过，未读取独立测试标签。
具体恢复与检查记录见 [P3_FORMAL_MIGRATION.md](P3_FORMAL_MIGRATION.md)。

本地跟进器已改为 `scripts/p3f_watch.py --host lab157`；它只读状态、同步记录，不分配GPU或重启模型。
旧lab158跟进日志和中断日志均已留档。正式训练尚未完成，当前状态以lab157实际记录为准。

## 原 lab158 启动快照（历史记录）

2026-11-05 已在 lab158 GPU0 实际启动监督器，PID3173878。
启动时首轮为 lr1e-5、seed42；已确认进入原生forward/backward，载入全部1181条训练记录。
此启动快照不代表后续完成状态；截至快照，六轮训练和独立测试尚未完成，没有正式P3最终准确率。

已通过55项检查；全部1181条原生token/loss/上下文合同通过，没有样本丢失。
本地与服务器独立生成的协议哈希均为：
`7ad62ef39c47349ddb05ba188d7a11e0175d6b2366321ff13f87d2399f34015b`。
实际训练源码commit为 `8e2629a`，详见服务器 results/p3_formal_v1/training_source_commit.txt。

预注册方案见 P3_FORMAL_PROTOCOL.md。单卡串行六轮（2档学习率×3seed），各1epoch，
仅按dev框架macro Joint的三seed均值选择学习率，固定该档所有3个最终checkpoint。
之后自动评测Pro-test132、MacNet整组留出279、原版184及匹配的unmerged零样本基线。
测试标签仅在全部模型退出后离线评分，不参与学习率、checkpoint或seed选择。
Prompt、候选全集、候选顺序、8192预算及原压缩规则保持不变；原版184条请求已与P2逐条核对一致。

GPU1–7上有他人作业，不使用、不停止。异常、超时、信号均清理本实验进程组；模型子进程有父进程死亡信号。
监督器脱离SSH运行，阶段前检查空闲，检测GPU0出现他人作业即释放本实验。
原生回退实现较慢，按试训速度估计六轮单卡训练需要一天以上，整体有72小时上限。

远端状态查看：

```bash
cd /home/fangc/failure-attribution-p2-20261104
.venv-p2/bin/python scripts/p3f_run.py
```

状态每15秒更新，含当前阶段和前向microbatch数；日志与全部结果保存在 results/p3_formal_v1/。
本地跟进器只读取状态、在完成/错误后同步记录并验收，不分配GPU、不重启模型、不修改训练参数。
本地最新观测为 results/p3_formal_v1/remote_status.json；成功同步后生成 local_delivery_receipt.json。
完整模型权重保留在lab158的 runs/p3_formal_v1_lr*_s*/，回传清单包含各文件SHA256，不把未传输的权重标成已本地校验。
若跟进器因网络中断停止，服务器监督器继续按原协议运行；它自身仍有超时和清理保障。

P4/P5保持禁用。只有完整训练、独立评测和离线验收真实完成后，才会写 P3_FORMAL.md 及最终完成状态。
