# P0 / P1 / P2 / P3 实际进度

更新：2026-11-07，Asia/Shanghai。**P0、P1、P2 与 P3 小规模试训已实际完成；正式 P3 已补完整断点恢复并在lab157重新运行、尚未完成，P4/P5 未启动。**

14:45实际重启：64项检查通过；受控数值验证包含17条训练样本、两次进程重启，每组2004张量/101334020元素零差异。
seed42权重/dev复用；旧seed43的996条失败记录及配置已按SHA256归档，新seed43从原始Kev初始化重跑。
科学协议7ad62ef3…4015b不变，恢复实现另注册ad4425e7…507c7；诊断用确定性控制不进入正式运行。
只用GPU0，启动前八张卡空闲；异常/超时/结束清理自身进程，P4/P5未启动。详见P3_FORMAL_RECOVERY.md。

## 本次恢复前观察（历史）

11月7日实时核查：11月6日14:34占用保护触发后已释放本实验进程；当前八张卡空闲，未重启或更改冻结方案。
仅seed42完整训练及dev完成；seed43在996/1181次forward中断，没有中途训练状态；其余4组未开始。
seed42的单种子dev Agent/Step/Joint=82.86%/81.43%/77.14%，不是独立测试结果。
本轮Pro-test、框架留出、原版184正式评测均未开始。诊断1970项清单已回传核验，未标记完成。
详见P3_FORMAL_STATUS.md的中期指标、错误案例与尚未实施的训练改进建议。

## 11月6日正式 P3 启动记录（历史）

lr1e-5/seed42已实际训练1181条、148步。lab158在dev模型加载期间检测到外部GPU0进程后自动退出并释放自身进程。
2026-11-06 11:00（北京时间）在lab157 GPU0启动原监督器续跑，复用该checkpoint，其余5组独立训练仍从原始Kev初始化。
36459项迁移文件/链接核验通过；58项测试、1181条原生合同通过；协议hash保持7ad62ef3…4015b。
第一组dev已实际完成140/140合法输出、零重试，当前已进入lr1e-5/seed43真实训练。
dev-only选参、Pro-test132、MacNet279、原版184及匹配ZS评测尚待自动完成。
详见P3_FORMAL_MIGRATION.md；不将启动、dev收益或未运行阶段当作正式最终结果。

## 已完成

- 独立工程与隔离环境；父目录任务书、上游原始文件和标签保持原样。
- 原版 Who&When 184 条（58 Hand-Crafted / 126 Algorithm-Generated）全部保留。
- Pro text 6,257 条：多 Agent 1,748；辅助单 Agent/单执行者 4,509。
  按官方框架定义将 MathChat 的工具 user_proxy 归入单 Agent。
- 公开轨迹与稳定 step/source 坐标；私有标签分文件；递归字段白名单。
- Pro 任务组冻结：train 1,185 / dev 140 / test 132 / framework holdout 279 /
  原版近重复隔离 12；多 Agent 无标签映射排除。MacNet 整组留出。
- 原生 Kev-4B BF16 / System One choice，在 lab151 的单张 RTX 3090 GPU 0、单并发实际运行。
- 正确多 Agent 口径的 20-dev smoke：20/20 合法，无 OOM/超时；token 与原生编码一致。
- 三种预声明 Prompt 各 100-dev，Joint v1=31%、v2=25%、v3=34%；依 dev 冻结 v3。
- 原版 184 条原序主实验，以及 seed 42、43 两组候选排列：552/552 合法；零排除、零 OOM/超时。
- 保存完整原生响应、概率、请求、配置、源码/模型/数据哈希、实际 tokens、压缩记录、时间、显存。
- P1 结束时自动测试：40 passed，1 项可选 Landlock 测试因旧内核不支持跳过；必需防泄漏测试通过。
- 模型服务已停止；postrun_gpu.csv 验证 GPU 0 已释放至 10 MiB。
- P2 在 lab158 的独立目录、单张 RTX 3090 GPU 0 上完成两模型各 20-dev smoke，离线验证后各跑完整 184。
- P2 使用 Qwen3.5-4B 固定 revision，关闭 thinking，贪心有限 JSON 候选语法；Kev 使用原生 System One 同卡补测。
- 两模型 184 条公开请求、候选、原序和压缩完全一致；实际最多 Qwen 8,188 / Kev 8,189 tokens。
- P2 自动测试 49 项全部通过；408 条实际样本记录独立核验通过，原版 184 原文件与私有标签哈希不变。
- P2 smoke 与正式结束均自动关闭本实验进程组；p2_gpu_after*.json 记录 own_live_children=[]，显存恢复基线。

## P1 结果与必须披露的修正

原序冻结 raw-role 评分 Agent / Step / Joint = **35.33% / 14.67% / 14.13%**。
结束后离线发现 Orchestrator 的 thought/routing 日志装饰被当成不同 Agent。
明确发送者规则下为 **42.93% / 14.67% / 14.67%**。
这属于后验身份映射修正；原冻结评分和逐字节原始预测同时保留，不得隐去。
没有修改测试轨迹、标签、候选、选步、Prompt 或概率，没有为此新增模型请求。
24 条 raw-role 表面不一致中，18 条为此日志别名，剩余 6 条仍原样保留。

端到端 p50 0.837s / p95 2.798s；已分配峰值 10,268.23 MiB，reserved 峰值 13,000 MiB。
134 条完整输入的 Step 为 18.66%；50 条超长压缩输入的 Step 为 4.00%。
两次候选打乱使约三分之一选步改变。成功、失败各 5 例及传播链见 FAILURE_CASES.md。

## P2 实际对照结果

|方法（统一公开发送者身份）|Agent|Step|Joint|端到端 p50 / p95|
|---|---:|---:|---:|---:|
|Kev 同卡补测|42.93%|14.67%|14.67%|0.832s / 2.809s|
|Qwen 无 thinking|47.83%|27.17%|26.63%|1.164s / 2.946s|

Qwen − Kev 的 Step 差为 +12.50pp，配对 95% CI [+5.43,+19.57]；Joint 为 +11.96pp，
CI [+4.89,+19.02]；Agent CI 跨零。Qwen / Kev 峰值 allocated 为 10.079 / 10.029 GiB，
reserved 为 17.391 / 15.934 GiB。本次 Kev 的 184 个选步与历史 P1 完全一致，原记录未覆盖。
两者都对 15、仅 Qwen 对 34、仅 Kev 对 12、都错 123。完整结果与各 5 个命中/错误案例
见 P2_QWEN_COMPARE.md、P2_FAILURE_CASES.md。Qwen 长轨迹 Step 仍只有 12%，不能据此认定定位可靠。

## 已解决的环境问题与保留限制

- 本地 RTX 3070 Laptop 仅 8 GiB、初始约 5.5 GiB 可用；WSL2 后续持续报
  HCS/0x800705aa，关停再启动仍失败。未改系统驱动或全局 Python。
- 用户指定 lab151，在 home 新建 /home/fangc/failure-attribution-exp-20261104。
  单卡 24 GiB 使原生 BF16 成功；只使用 GPU 0，未占用其他卡。
- Git HTTPS 失败后使用固定 commit 官方 codeload；权重下载采用校验 SHA256 的续传。
- 一次远端安装脚本替换发生运行竞态，保留失败日志并原子部署恢复；当时尚无模型预测。
- 初次 dev 错误包含 MathChat，在原版测试开始前归档、修正 eligibility 并重跑全部开发选择；
  前后任务/步骤/私有标签哈希不变，保留任务组划分不变。旧记录不参与选择。
- P1 lab151 旧内核无 Landlock，使用 Python 文件 API 读取拒绝和公开字段白名单；不声称该机有内核隔离。
- P2 lab151 的卡被他人占用，未停止或修改这些作业；用户改为授权 lab158。新主机支持 Landlock，相关测试通过。
- P2 首次加载因临时目录读取权限退出，尚无样本预测；自动清理成功。改用项目缓存临时目录后在首次预测前重新冻结，旧日志和协议留档。
- P3 初版监督器在一组 dev 正常结束后因 GPU 利用率采样滞后停止，显存已释放；保留冻结代码与异常，独立续跑控制器只跑未启动阶段。
- P2 外网不稳，使用公共依赖/权重内网传输及 ModelScope 权重传输，完整匹配固定 HF revision 的文件 SHA256 后才加载。
- 历史 prompt_hash 排序字典键，不能区分候选顺序；补充实际 HTTP 序列化请求体 SHA256
  和 candidate_order，保留旧字段，验证三组 state 一致。
- Pro 缺部分原始成功轨迹 ID；文本分组与近重复筛查不能证明绝对无语义泄漏。

## 未完成 / 下一步

P3 数据复审、8 条训练烟测、128 条单次试训及三组140条 dev 已实际完成，共420条预测。
预审额外隔离 4 条训练记录，128 个不同任务组；CPU 训练/服务 token 与 soft-target 合同通过，52 项检查通过。
匹配 ZS Agent/Step/Joint=60.00%/45.71%/37.14%；FT=75.00%/67.14%/62.86%。
Joint +25.71pp，任务组配对95% CI [+15.07,+36.42]；45条改善、9条退化、43条共同错误。
试训34分39秒，实际 allocated峰值14.76GiB；推理p50 0.986s→1.001s，allocated均为10.107GiB。
原数据与历史预测哈希验收通过；所有本实验模型进程已退出、GPU0释放，他人GPU作业未动。
训练前协议见 P3_PILOT_PROTOCOL.md，结果见 P3_FINETUNE.md，案例见 P3_FAILURE_CASES.md。
正式 P3 已按1181条、2档学习率×3seed、各1epoch启动，首轮lr1e-5/seed42已进入真实forward/backward。
55项检查与1181条合同通过；协议与源码冻结，监督器PID3173878，仅使用GPU0，其他作业未动。
Pro-test、框架留出和原版184条FT评测尚未开始；不能把开发集收益当作独立泛化结论。
详见 P3_FORMAL_PROTOCOL.md 和 P3_FORMAL_STATUS.md；当前进度以 results/p3_formal_v1/status.json 为准。
P4 EMFA 同机复现和 P5 深化实验均未运行，配置仍禁用。
P2 允许 thinking、Qwen Base 评分和候选打乱补充也未运行；不把占位或引用当作结果。
先报告本次小规模试训的实际结果、资源需求及失败案例，再决定是否进入完整 P3。
不能在已分析过的原版标签上反复调 Prompt 后将结果称为新的锁定测试。

## 复核与复跑

复跑命令见 README.md；当前服务已关闭，运行真实推理前需显式启动原生服务。
无需 GPU 的验收核查：

```bash
cd /home/fangc/failure-attribution-exp-20261104
.venv-kev/bin/python scripts/verify_p1_delivery.py
```

正式导出 results/p1_kev_zeroshot_final/ 同时提供 metrics.json / metrics.csv、
原始与派生预测、所有请求、错误 CSV、runtime.csv、配置和实验清单。

P2 原始预测与逐条运行信息在 results/p2_qwen_ww_locked/、p2_kev_ww_locked/；
统一指标、配对检验、案例与验收在 results/p2_comparison/。复核：

```bash
cd /home/fangc/failure-attribution-p2-20261104
.venv-p2/bin/python scripts/verify_p2_results.py
```
