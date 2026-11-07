# Multi-Agent Failure Attribution：P0 / P1 / P2 / P3 pilot

**已实际完成 P0、Kev-4B Zero-shot P1、Qwen3.5-4B 对照 P2 与 P3 小规模试训；正式 P3 已补完整断点恢复并在lab157续跑，尚未完成，P4/P5 未启动。**
在用户指定的 lab151，独立目录 /home/fangc/failure-attribution-exp-20261104，
单张 RTX 3090 GPU 0 / BF16 / 单并发完成原版 Who&When 184 条及两组排列补充。
服务已停止，GPU 已释放。父目录任务书与上游原始数据保持原样。

冻结 raw-role 评分 Agent / Step / Joint：35.33% / 14.67% / 14.13%。
**后验公开发送者身份映射修正**后：42.93% / 14.67% / 14.67%。
两套结果必须同时披露；修正仅解码 Orchestrator 日志装饰，无新推理或测试数据修改。
完整说明见 [P1 报告](reports/P1_ZERO_SHOT.md)、[案例](reports/FAILURE_CASES.md)、
[进度](reports/PROGRESS.md)、[数据审计](reports/DATA_AUDIT.md)。

P2 在用户授权的 lab158 单张 RTX 3090 GPU 0 完成，同机补测的 Kev 与 P1 184 个选步完全相同。
Qwen Agent / Step / Joint 为 47.83% / 27.17% / 26.63%；Kev 为 42.93% / 14.67% / 14.67%。
P2 在推理前已固定统一公开发送者规则，不再作新的后验身份修正。
见 [P2 实际报告](reports/P2_QWEN_COMPARE.md) 与 [P2 对照案例](reports/P2_FAILURE_CASES.md)。

## 正式 P3（lab157，完整断点恢复后续跑）

2026-11-07 14:45（北京时间）已通过恢复验收并实际重启，监督器PID3301333，当前为lr1e-5/seed43训练。
64项检查、17条训练样本两次跨进程恢复的数值比较通过，每组2004个张量/101334020个元素零差异。
seed42原checkpoint与dev复用；旧seed43失败记录保留，新seed43从原始Kev初始化重跑。
新增第一步、每10优化步、最终步的完整状态快照，保留最近两份，支持校验后的安全续训。
诊断验证的确定性控制不用于正式训练；科学协议和原运行设置不改。详见[恢复报告](reports/P3_FORMAL_RECOVERY.md)。

恢复查看/启动入口为 `scripts/p3r_run.py`，显式续跑使用 `--launch --resume`。以下中断记录作为历史保留。

2026-11-07核查：监督器于11月6日14:34（北京时间）在seed43训练期间因外部GPU占用退出，自身GPU进程已释放。
seed43留下996/1181次forward记录，未保存中途权重/优化器状态，不能从该位置精确续训。
已完成的seed42及140条dev保留；dev单种子Agent/Step/Joint为82.86%/81.43%/77.14%，不是正式独立测试结果。
本次核查时lab157八张卡空闲；尚未重启作业或改动冻结方案。后文11月6日启动记录保留作历史。

复审后1181条 × 学习率1e-5/2e-5 × seed42/43/44，各1epoch，单独从原始Kev初始化。
仅用dev框架macro Joint的三seed均值选择学习率，再锁定该档全部3个最终checkpoint，
自动评测Pro-test132、MacNet框架留出279和原版184，并补齐匹配的unmerged零样本对照。
Prompt、候选与8192预算不变；测试标签不参与选择，P4/P5不启动。
首轮lr1e-5/seed42已在lab158实际完成1181条、148步；其后检测到他人GPU作业自动退出。
2026-11-06 11:00（北京时间）已迁到lab157复用原checkpoint续跑，58项检查及1181条原生合同通过。
36459项迁移哈希/链接校验通过；协议哈希不变。第一组dev已实际完成140/140合法输出、零重试，
已进入lr1e-5/seed43真实训练；正式最终准确率尚未产生。
只用GPU0，其他卡作业不动；监督器脱离SSH运行，异常/结束清理本实验进程。

[训练前协议](reports/P3_FORMAL_PROTOCOL.md) · [启动快照与查看方法](reports/P3_FORMAL_STATUS.md) · [迁移与恢复记录](reports/P3_FORMAL_MIGRATION.md)

```bash
cd /home/fangc/failure-attribution-p2-20261104
.venv-p2/bin/python scripts/p3f_run.py  # 只读当前状态
```

本地后台跟进器每5分钟读取状态，完成或出错后自动回传记录并进行只读验收，不占用GPU或重启模型。
最新观测在 results/p3_formal_v1/remote_status.json；正式结果完成后生成 reports/P3_FORMAL.md、P3_FORMAL_FAILURE_CASES.md。
本地跟进器使用 `scripts/p3f_watch.py --host lab157`。正式权重保存在lab157，原已完成checkpoint仍留在lab158；
传回文件清单与SHA256，不能把尚未完成的正式训练标记为结果。

## P3 小规模试训（lab158，已完成）

本轮授权范围：数据复审、8 条训练烟测、128 条单次试训与固定 Pro-dev 140 条对照。
实际 dev Agent/Step/Joint：匹配 ZS 为 60.00%/45.71%/37.14%，FT 为 75.00%/67.14%/62.86%。
Joint +25.71pp，任务组配对95% CI [+15.07,+36.42]；45 条改善、9 条退化、43 条共同错误。
训练 34分39秒，峰值 allocated 14.76 GiB；全部420条开发预测已同步本地，两个完整 checkpoint 保存在 lab158，模型进程已释放。
见 [P3 实际试训报告](reports/P3_FINETUNE.md) 与 [配对失败案例](reports/P3_FAILURE_CASES.md)。
不运行全量微调、超参搜索、Pro-test、框架留出或原版 Who&When 测试；P4/P5 保持禁用。
训练/推理使用原生 Kev，训练标签只作 loss target，推理进程与私有标签隔离。
配置见 configs/p3_pilot.yaml；训练前协议见 [P3 协议](reports/P3_PILOT_PROTOCOL.md)。

实际执行顺序（需要原数据、固定缓存及 `.venv-p2`；已有目录禁止覆盖训练与预测）：

```bash
.venv-p2/bin/python scripts/validate_p3_contract.py
.venv-p2/bin/python scripts/run_p3_pilot.py
```

初版监督器在第一组 dev 完成后的 GPU 利用率滞后检查处退出；已有结果与冻结源码保留，
使用独立续跑控制器只完成剩余阶段，原异常与控制器 SHA256 均留档：

```bash
.venv-p2/bin/python scripts/resume_p3_pilot.py
```

三组均为同一 dev 140 条：ZS merged 参考、ZS unmerged 主基线、FT unmerged。
完成后可无 GPU 复核（只读取本轮脱敏 dev 标签）：

```bash
.venv-p2/bin/python scripts/score_p3_pilot.py
.venv-p2/bin/python scripts/write_p3_report.py
```

本地只读验收：`python scripts/verify_p3_delivery.py --metadata-only`。
所有预测、公开请求、标签与配置按清单逐文件校验；权重保留在服务器，由实际远端验收及 SHA256 清单记录。
完整 checkpoint：`/home/fangc/failure-attribution-p2-20261104/runs/p3_pilot_v1_pilot`，
另有完整 `results/p3-delivery.tar.gz` 归档。跳板链路约50–60KiB/s，本地残片明确命名为 `.partial.tar.gz`，不作为成功交付文件。

## P2 运行与复核（lab158）

独立目录 /home/fangc/failure-attribution-p2-20261104，隔离 .venv-p2 采用 P1 实际依赖锁定版本，
不改系统环境。Qwen revision 851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a；无 thinking，
do_sample=False，有限 JSON 候选语法，max_new_tokens=32。184 条全部沿用 P1 v3 的 state、
指令、候选原序、描述和压缩，实际输入均 ≤ 8,192；无额外证据或参考答案。
源码放在 scripts/p2_* 等独立入口，保持 src/fa_exp 的 P1 冻结源码哈希不变。

以下是无 P2 预测记录的新实验目录的执行顺序，要求已保存模型和 P1 产物。已完成目录只需直接运行 verify_p2_results。
监督进程会检查空闲卡，只回收自身进程组，
异常/超时/信号/父进程退出均清理。已有预测以 resume 保留；新实验使用独立目录，不能覆盖原记录。

```bash
cd /home/fangc/failure-attribution-p2-20261104
.venv-p2/bin/python scripts/run_p2.py --gpu 0 --phase smoke
.venv-p2/bin/python scripts/validate_p2_smoke.py
.venv-p2/bin/python scripts/run_p2.py --gpu 0 --phase full
.venv-p2/bin/python scripts/score_p2.py
.venv-p2/bin/python scripts/verify_p2_results.py
.venv-p2/bin/python scripts/write_p2_report.py
```

validate_p2_smoke 是首次 20-dev 后、锁定测试前的检查；已有完整预测时不重复执行该前置阶段。
只复核交付数据时直接运行 verify_p2_results。原始主机的阶段先后时间另存 original_file_timeline.json，
文件搬运后的本地 mtime 不能当作原推理时间。
P2 已完成 49 项测试和 408 条实际样本记录核验；两轮结束均确认 GPU 释放。
结果为 results/p2_{qwen,kev}_ww_locked/，统一比较为 results/p2_comparison/，
包含原始预测、生成 token/约束 log-prob 或原生概率、完整请求/渲染 Prompt、指标 CSV/JSON、错误案例与 runtime.csv。

## 已保存的运行环境

上游 Kev commit 2074cc44256200bb37540103fa4572901faa10f3，
Kev-4B revision 6cfce5c2fa4b4bd64026336ab649c5ca78857d52，
Qwen3.5-4B-Base revision 1001bb4d826a52d1f399e183466143f4da7b741b。
远端隔离 .venv-kev：Python 3.13.18、Torch 2.6.0+cu124、transformers 5.22.1、
peft 0.21.2；完整依赖见 results/environment/requirements-kev-remote.lock.txt。
未安装无关的 PyPI kev；源码来自固定官方归档。

首次在新机器准备时，先安装本工程数据依赖和固定上游源码：

```bash
uv venv .venv-kev --python 3.13
uv pip install --python .venv-kev/bin/python -e '.[test]' huggingface-hub==0.36.0
.venv-kev/bin/python scripts/fetch_sources.py
.venv-kev/bin/python scripts/fetch_models.py
# CUDA wheel 和依赖须匹配机器；本次实测精确版本及下载日志保存在 results/environment。
uv pip install --python .venv-kev/bin/python 'torch==2.6.0' --index-url https://download.pytorch.org/whl/cu124
uv pip install --python .venv-kev/bin/python -e './vendor/kev[serve]' 'transformers==5.22.1' 'peft==0.21.2'
```

本次实际离线 wheel / uv 准备脚本为 scripts/setup_remote.sh 和 scripts/finish_remote.sh。
它们包含本次下载路径；移植环境应按依赖锁定文件校核，不能假设其他 CUDA/内核等价。
本地 Windows/WSL 的下载和 HCS/0x800705aa 失败日志保留在 results/environment/；
这些失败没有被计为实际模型实验。

## 数据准备与测试

```bash
.venv-kev/bin/python -m fa_exp.cli prepare-data --config configs/data.yaml
.venv-kev/bin/python -m fa_exp.cli validate-data --config configs/data.yaml
.venv-kev/bin/python -m pytest -q
```

Windows 数据环境可使用 .venv/Scripts/python.exe 执行相同命令。
Pro text 是模态，共 6,257 条，不是 train split；未下载图像/视频资产。
多 Agent 1,748 条按任务组冻结：train 1,185、dev 140、test 132、MacNet 框架整组留出 279、
原版任务近重复隔离 12；另有 4,509 条单 Agent/单执行者辅助数据。
MathChat 的 user_proxy 是工具角色，按官方框架定义归入辅助数据。
早期开发口径和记录留档，不用于最终 Prompt 选择。

prepare-data 拒绝改变已有 frozen manifest。公开 task/steps 递归字段白名单重建，
不含 task.answer/reference_answer、ground_truth、extras、注入信息或标注解释。
私有标签独立于推理进程；Python audit guard 拒绝读取 raw/private_labels/reports。
lab151 旧内核无 Landlock，不声称 Python guard 是内核沙箱。
最终测试实际为 **40 passed, 1 optional Landlock skipped**。

原版消息 index 为 0-based，canonical s0001 对应 history[0]。
Pro 严格适配各框架官方坐标；只有 round 标签时保留可接受的 step 集合，不伪造唯一 turn。
原版 184 条、标签、步骤均未增删或根据标签移位。

## 实际推理接口与复跑

在 lab151 的项目目录，第一个终端启动原生服务（会实际占用 GPU）：

```bash
CUDA_VISIBLE_DEVICES=0 .venv-kev/bin/python scripts/serve_kev.py --device cuda --port 8009
```

wrapper 复用固定上游 /v1/systemone 的 choice 指针决策与概率，未改成生成式聊天。
记录 CUDA 同步时间、allocated/reserved 峰值；关闭 CUDA graphs、可选 fused kernels、prefix cache。
每条选择一个 step，由该 step 的发送者派生 Agent。超长采用预先固定且与标签无关的
head/tail/error-line 压缩，保留全部 step ID / Agent / 顺序；无隐藏 gold 窗口。

第二个终端可用一条 CLI 对指定子集真实运行；已有记录用 --resume 校验并保留：

```bash
.venv-kev/bin/python -m fa_exp.cli run --config configs/p1_selected.yaml --split ww_locked --resume
.venv-kev/bin/python -m fa_exp.cli report --results results/p1_ww_locked_v3
```

上述 report 重现冻结 raw-role 口径。后验身份修正由独立离线脚本完成并明确标记：

```bash
.venv-kev/bin/python scripts/audit_request_provenance.py
.venv-kev/bin/python scripts/audit_agent_identity.py
.venv-kev/bin/python scripts/analyze_order_robustness.py
.venv-kev/bin/python scripts/export_p1_results.py
.venv-kev/bin/python scripts/verify_p1_delivery.py
```

完整预定流程为 scripts/run_p1.py：20-dev smoke、三个相同 100-dev、按 Joint 选择并冻结、
184 原序、固定 seed 42/43 排列，各轮独立进程离线评分。v3 实际胜出，配置保存为
configs/p1_selected.yaml。锁定测试 gate 要求 smoke、三组 dev、配置和源码哈希均匹配。
同数据重跑不得改冻结参数；更改源码需要新实验身份，不得覆盖现有预测。
推理失败不自动重试，缺失/非法输出均计入分母。
--dry-run 只写 input_audit，不能当作真实准确率或推理耗时。

## 产物说明

最终导出在 results/p1_kev_zeroshot_final/：

- inference_predictions_original.jsonl：原生推理原始记录，逐字节保留。
- predictions.jsonl：明确标记 derived_offline 的公开身份解码，选步、概率与时间不变。
- scored_predictions.jsonl：离线加入标签与正确性；不供模型读取。
- metrics.json / metrics.csv 与 metrics_frozen_raw_roles.json：两套评分。
- cases_top_errors.csv、runtime.csv、完整 requests/、顺序敏感 request_manifest.jsonl。
- config.yaml、prompt_template.txt、inference_run_manifest.json、experiment_manifest.json。

其余 results/p1_dev_* 和 p1_ww_locked_v3* 保留所有实际轮次。
data/processed/step_mapping.jsonl 保存原始坐标；step_actor_mapping.jsonl 单列后验公开身份规则。
模型、原始数据、私有标签和大型逐条输入/预测均不入 Git，但本地与服务器保留。
代码冻结 commit、运行源码哈希与后续报告修改 commit 分开记录。
文献 EMFA 数值仅为引用，未同机复现；定位准确率不代表任务恢复率。
