# 正式 P3 完整断点恢复

2026-11-07 用户授权：补完整断点恢复，先验证连续训练和续训一致，再在lab157恢复正式P3。
本文件当前记录恢复方案与验证准备；通过结果和正式启动必须由真实运行记录确认，不能据本文认定完成。

## 原协议与代码边界

科学协议hash仍为`7ad62ef39c47349ddb05ba188d7a11e0175d6b2366321ff13f87d2399f34015b`。
原始冻结训练/推理/评分源码与vendor文件不改。固定native train.py SHA256为
`73b76371a002d04c98b3ff80f493615f9518990ba2d39cfdb55c3095d6a17731`。
新增p3r执行层单独注册在data/splits/p3_resume_v1_freeze.json，其源码hash为
`ad4425e73760653386c34960115fafdf65b104da633219b63a3228800b9507c7`（修订3）。

执行层仅给固定native parse_args/main增加恢复目录检查、状态恢复、epoch顺序核对和优化步边界快照。
实际生成的逐行差异保存为native_io_patch.diff；原forward、loss、backward、AdamW更新、梯度裁剪、
OneCycleLR、数据顺序、候选排列、精度、梯度累积和最终原生checkpoint保存逻辑保持不变。
新监督器只替换训练入口和允许校验后的完整快照续训；评测、dev-only选择及heldout gate仍走原冻结实现。
不引入新训练方法、额外epoch、LoRA+、新损失或新内核；Prompt、全部候选、8192预算与压缩不改。
P4/P5保持禁用。

## 完整状态与原子提交

保存LoRA/head全部可训练参数、模型buffer、AdamW参数组/动量/步数、OneCycleLR状态、
Python/NumPy/PyTorch CPU/CUDA随机状态、独立shuffle RNG、请求顺序、microbatch计划hash、
epoch/下一条数据位置、累计统计和已提交损失日志前缀。
同时绑定完整CLI参数、数据SHA256、初始checkpoint、科学协议和恢复实现hash、运行时版本。

只在optimizer.step、scheduler.step与zero_grad之后保存，不保存半个梯度累积组。
第一步、每10个优化步和最终步保存；每组保留最近两份完整状态。
先同步损失日志，再写临时state文件、fsync、原子重命名，最后按SHA256提交latest.json。
若状态重命名后、指针提交前发生中断，未发布状态会先归档再允许同一步重写；已发布快照禁止覆盖。
中断写入不会使旧快照失效；原子提交和两份已发布快照以外的未发布状态另外留档。
损坏、参数变化或数据变化均拒绝加载。恢复时核对数据重排与候选产生规则；
已执行但尚未提交的损失日志先留档，再回滚到对应完整快照位置。
不回滚、覆盖或重试任何已经实际产生的评测预测。

## 数值验证设计与验收

仅使用原1181条训练集中的17条，包含8192-token输入、多正例soft target和四个框架。
输入及候选均直接来自原训练文件；原有batch1/accum8使17条形成8+8+1三个优化步。
学习率1e-5、seed43、原始Kev初始化、BF16/LoRA16/all/head256及原生优化器保持一致。

比较三组：未加恢复层的原生连续训练；加入快照但不中断的连续训练；
第1、2个优化步后分别退出进程再恢复的训练，共两次跨进程重启。
验收要求参数、buffer、AdamW全部状态、scheduler和所有RNG状态逐元素/逐字段相等，
每条loss、样本顺序、候选顺序也必须完全相等；不是只检查最终accuracy相似。
验证记录位于results/p3_formal_v1/recovery_v1/validation；大体积数值状态保留服务器，回传SHA256和比较结果。
这是小样本恢复一致性验证，不能代替正式多种子训练及独立测试。

lab157已实际通过64项自动检查，包括状态写入中断、重命名后指针提交前中断、损坏拒绝、状态恢复、
未提交日志归档回滚、源补丁边界和仅限诊断的确定性上下文退出恢复。
本轮GPU数值验证的真实结果尚待写入validation/result.json，通过前禁止启动正式恢复。

初版验证在源码审查发现未发布同名文件的重写边界后，被主动停止，没有通过整体验收。
其源码注册、已运行的验证、数值状态和停止原因完整保存在recovery_v1/attempt00_before_orphan_fix，
对应run目录另存runs/p3_resume_validation_attempt00。修订2重新注册并重新执行三组数值验证，不复用旧结果假称通过。

修订2默认CUDA运行时的逐位验收实际失败，记录保存在recovery_v1/attempt01_native_nondeterminism。
另比较两次未修改的native连续训练：输入和候选顺序一致、前8个forward损失完全相同，第一次更新后才产生差异；
500个参数张量存在差异，最大绝对差约2.4843e-5。默认native执行自身不能保证跨进程逐位复现，不能将其直接归咎于保存/加载。
该失败没有被标记通过，也没有放宽误差阈值。

修订3只在数值验证进程中开启确定性算法、cuDNN确定性及CUBLAS_WORKSPACE_CONFIG=:4096:8。
PyTorch2.6未声明CUDA浮点cumsum有确定性实现，诊断上下文对它保留原始算子/精度/自动微分，单独记录豁免次数；
其他算子使用严格确定性控制，最终仍要求全部状态与每条loss逐位相同。
依据见[PyTorch2.6确定性说明](https://docs.pytorch.org/docs/2.6/generated/torch.use_deterministic_algorithms.html)
及[原生FlashAttention后向源码](https://raw.githubusercontent.com/pytorch/pytorch/v2.6.0/aten/src/ATen/native/transformers/cuda/attention_backward.cu)。
此上下文不用于正式训练或服务。正式P3保留原默认CUDA设置，因此不能承诺其浮点轨迹在非确定性内核下逐位复现；
验证目标是隔离恢复实现本身的数值影响，同时保持原科学协议和正式运行时不变。

## 正式恢复与资源

验证通过后，再将seed43原996条forward的失败日志和仅有training_config.json的目录整体归档并记录文件SHA256。
原失败目录不覆盖；新的seed43仍从固定原始Kev初始化重跑，不能假称旧seed43已有可续训状态。
seed42已完成的adapter/head及140条dev保留，按SHA256校验复用，不重训、不重评。
其余4组尚未开始的训练仍各自从原始Kev初始化，原共6组方案不变。

验证和正式流程都只用GPU0，连续两次检查无外部CUDA进程、空闲≥21GiB、利用率≤5%后才加载。
监测外部作业进入即释放本实验，不终止外部PID。子进程有父进程死亡信号，finally处理异常/信号/超时并清理自身进程组。
验证最多1小时、单验证进程最多15分钟；正式流程沿用原单训练8小时、单评测2小时、流程72小时上限。
监督器脱离SSH运行，后台跟进器只读状态并同步完成/错误记录，不分配GPU或重启模型。

```bash
cd /home/fangc/failure-attribution-p2-20261104
.venv-p2/bin/python scripts/p3r_validate.py
# 仅在数值验收通过、失败记录归档、GPU复查空闲后：
.venv-p2/bin/python scripts/p3r_run.py --launch --resume
```

正式P3是否完成仍以results/p3_formal_v1/status.json、完整训练与实际预测记录为准。
