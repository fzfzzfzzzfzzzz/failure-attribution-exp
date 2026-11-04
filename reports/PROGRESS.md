# P0 / P1 实际进度

更新：2026-11-04，Asia/Shanghai。**P0 与 P1 的实际推理已完成；P2–P5 未运行，没有微调。**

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
- 最终自动测试：40 passed，1 项可选 Landlock 测试因旧内核不支持跳过；必需防泄漏测试通过。
- 模型服务已停止；postrun_gpu.csv 验证 GPU 0 已释放至 10 MiB。

## 结果与必须披露的修正

原序冻结 raw-role 评分 Agent / Step / Joint = **35.33% / 14.67% / 14.13%**。
结束后离线发现 Orchestrator 的 thought/routing 日志装饰被当成不同 Agent。
明确发送者规则下为 **42.93% / 14.67% / 14.67%**。
这属于后验身份映射修正；原冻结评分和逐字节原始预测同时保留，不得隐去。
没有修改测试轨迹、标签、候选、选步、Prompt 或概率，没有为此新增模型请求。
24 条 raw-role 表面不一致中，18 条为此日志别名，剩余 6 条仍原样保留。

端到端 p50 0.837s / p95 2.798s；已分配峰值 10,268.23 MiB，reserved 峰值 13,000 MiB。
134 条完整输入的 Step 为 18.66%；50 条超长压缩输入的 Step 为 4.00%。
两次候选打乱使约三分之一选步改变。成功、失败各 5 例及传播链见 FAILURE_CASES.md。

## 已解决的环境问题与保留限制

- 本地 RTX 3070 Laptop 仅 8 GiB、初始约 5.5 GiB 可用；WSL2 后续持续报
  HCS/0x800705aa，关停再启动仍失败。未改系统驱动或全局 Python。
- 用户指定 lab151，在 home 新建 /home/fangc/failure-attribution-exp-20261104。
  单卡 24 GiB 使原生 BF16 成功；只使用 GPU 0，未占用其他卡。
- Git HTTPS 失败后使用固定 commit 官方 codeload；权重下载采用校验 SHA256 的续传。
- 一次远端安装脚本替换发生运行竞态，保留失败日志并原子部署恢复；当时尚无模型预测。
- 初次 dev 错误包含 MathChat，在原版测试开始前归档、修正 eligibility 并重跑全部开发选择；
  前后任务/步骤/私有标签哈希不变，保留任务组划分不变。旧记录不参与选择。
- 旧内核无 Landlock，使用 Python 文件 API 读取拒绝和公开字段白名单；不声称内核隔离。
- 历史 prompt_hash 排序字典键，不能区分候选顺序；补充实际 HTTP 序列化请求体 SHA256
  和 candidate_order，保留旧字段，验证三组 state 一致。
- Pro 缺部分原始成功轨迹 ID；文本分组与近重复筛查不能证明绝对无语义泄漏。

## 未完成 / 下一步

P2 Qwen 对照、P3 微调、P4 EMFA 同机复现和 P5 深化实验均未运行。
已有禁用配置、接口和 TODO，不把占位作为实验结果。
建议先评审 P1，预注册公开身份规则及顺序/上下文诊断，再决定是否启动同输入 Qwen 对照。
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
