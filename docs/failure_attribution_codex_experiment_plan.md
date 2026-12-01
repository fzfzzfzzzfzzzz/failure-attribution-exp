# Multi-Agent Failure Attribution：Codex 实验执行任务书

> 版本：v1.0｜制定日期：2026-11-04｜目标会议：ICAPS 2027（摘要 2026-12-07，论文 2026-12-14；UTC−12）
>
> **定位：这是要交给 Codex 执行的工程任务，不是已经跑出来的实验结果。** 请先核查环境、数据与原仓库接口；任何命令和依赖有变动时，以实际代码、固定版本为准并记录差异。不要假造实验结果。

## 一、可以直接交给 Codex 的总指令

你是本研究项目的实验工程师。请阅读下方完整实验计划，在当前工作区建立一个**独立、可复现、不污染已有项目**的 `failure-attribution-exp/` 工程；如果已有类似项目，则先检查目录、代码、README 和 Git 状态，在现有结构中适配，**不覆盖或删除用户既有文件**。

先完成 **P0（数据/环境/评测）与 P1（Kev-4B 零样本）**，做到端到端实际运行、产出报告。P2–P5 先建立配置、接口、TODO 与测试，但**不要未经 P1 结果评估就耗费大量 GPU 时间微调**。先做小样本 smoke test，再扩展。每一阶段输出可运行命令、日志、结果 JSONL、指标 CSV、Markdown 报告。遇到数据缺失、模型不兼容、OOM、接口变化等情况，要报告具体阻塞和已验证的替代方案，不可把占位代码或未执行命令报告为成功。

硬约束：
1. 所有评测**禁止把失败位置标签、注入位置、错误类型、人工解释、任务参考答案/标准解答作为模型输入**；只能在离线评分时使用。模型输入必须通过字段白名单生成，不能直接把原始整行 JSON 发给模型。
2. 原版 Who&When 184 条作为**锁定测试集**，不得用其标签调参、挑选 Prompt、选择最佳 checkpoint。调试用 Who&When Pro 的训练/验证样本或人工合成的非测试示例。
3. 谁和什么时候的标签必须映射为同一份稳定的 `(agent_id, step_id)`；绝不混淆消息 index、Agent 轮次和原 benchmark step number。
4. 明确区分 **Zero-shot**、**微调结果**、**引用论文结果**、**在同一机器复现的结果**，不得跨数据集或硬件直接宣称优劣。
5. 运行时默认本地模型、单并发；检查本机 GPU/显存后选择参数，不能假设一定有 4 张卡，也不能假设 Kev 专有决策头兼容 vLLM、GGUF 或 4-bit 推理。
6. 记录 Git commit、模型 revision、数据 revision、随机种子、Prompt 版本、实际输入 tokens、上下文截断/排除记录、耗时、CUDA 峰值显存与失败样本。
7. 执行到每个阶段后写 `reports/PROGRESS.md`，包含“已完成/未完成/阻塞/下一步”，并提供可以复跑的命令。

**完成 P0 + P1 的验收标准**：可以用一条 CLI 命令对指定数据子集运行 Kev-4B Zero-shot，在 184 条原版 Who&When 上（若部分不支持，清晰列出覆盖率和原因）输出 Agent Top-1、Step Top-1、Joint Top-1、两类子集单独指标、推理耗时与误判案例；20 条非测试样本的 smoke test 与防泄漏测试全部通过。**不要写预设的预期准确率充当结果。**

---

## 二、研究问题与实验假设

**任务定义**：输入失败的多智能体执行轨迹，预测真正决定最终失败的**最早关键错误**所在 Agent 和步骤；不是识别最后报错的步骤，也不是识别任意一个不正确行为。按 Who&When / EMFA 论文的 decisive-error 口径，在可能存在多个可修复错误时采用 benchmark 指定的关键标签。

- **RQ1：** 小型非生成式决策模型 Kev-4B 在未经该任务微调时，可以多准确地定位 Agent 和 Step？
- **RQ2：** 相比同级别生成式 Qwen3.5-4B，Kev-4B 的准确率、延迟、吞吐、显存有什么取舍？注意这不是“架构本身导致效果差异”的严格因果实验，因为训练方式也不同。
- **RQ3：** 在隔离数据的前提下，专门针对失败定位微调 Kev-4B，能否提高错误定位能力？改善能否泛化到不同任务/Agent 框架？
- **RQ4：** 与 EMFA 已发表结果相比，Kev 的定位能力如何？是否存在“用 Kev 低成本筛候选 + 复杂案例交给推理模型”的可行方案？

**核心优先级：准确定位 > 证实小模型可行性 > 成本优化。** 与 ICAPS 的关联应最终落在规划执行诊断与修复步骤选择，不要只停留在通用文本分类。

## 三、数据集和使用规则

| 数据 | 作用 | 备注 |
|---|---|---|
| Who&When（原版） | **最终主测试集** | 184 条：Hand-Crafted 58、Algorithm-Generated 126；结果要分组报告，便于与 EMFA 同口径对照 |
| Who&When Pro（文本） | 开发集、微调训练和独立泛化测试 | 项目报告总计 12,326 条（含不同模态）；HF 在线条目与仓库版本可能不完全一致，以实际可下载版本审计为准；只选取符合任务定义的文本多 Agent 样本作为主实验训练素材 |
| 人工合成最小轨迹 | 单元测试 / smoke test | Codex 可构造 3–5 步带明确故障的非 benchmark 样例，但不能将其用于声称研究准确率 |

### P0 必做数据审计

1. 下载或检查两个数据集的官方版本、许可证、样本量、文件大小、结构、缺失字段、语言、任务类型、Agent 数量、步骤数量、token 分布，记录出处与 SHA256/revision；不要一开始默认下载所有视频/图片资源。
2. **Who&When Pro 的 `text` 是模态 split，不是 train/val/test split。** 需要自行划分，并核查每条是否真正包含多个 Agent；单 Agent 样本可作单独辅助研究，不可混入多 Agent 的 Agent-accuracy 主结果。
3. Who&When Pro 的 `task`、`trajectory`、`ground_truth` 和 `extras` 可能是 JSON 字符串，需按实际 schema 解析。`task` 可能有 `reference_answer` 或类似字段。只允许 `query`、任务公开约束等在真实推理中可获得的内容进入模型。
4. **白名单重建 inference 输入**：`task_query`、`steps` 中原始可观察的 role/agent/action/tool/output，以及运行时本来可见的最终失败表现。`ground_truth`、`extras` 的隐藏生成信息、reference answer、注入标签、annotator reason 永远只留在 `labels_private`。不要让提示词直接包含 `ground_truth` 字样或其字段值。
5. 统一 step ID：例如 `s0001`、`s0002`，在 `step_mapping.jsonl` 保存 `canonical_step_id → 原始 step_number/message_index/source_locator`；严格按原版与 Pro 官方评分口径处理工具调用、工具返回、系统消息；Pro 的 ground-truth step 是 **1-indexed**，应核查其对应轨迹实际 `step_number`。
6. 处理不可判定样本：缺 Agent、缺步骤、模态不兼容、超长、标签无对应步骤等，必须标记 `skip_reason`，分别展示总样本数 / 有效数 / 排除数；不能默默跳过难例。
7. 为 Pro 建立**防泄漏分组划分**，默认先按 `source_task_id / benchmark / original_success_trajectory_id（如可取得）` 归组，再分 train/dev/test；同一原始任务或成功轨迹衍生的错误注入样本不得跨划分。若缺源 ID，用任务内容规范化哈希/相似度做近重复检测；无法完全排除时报告风险。
8. 除常规分组测试外，保留至少一个**按 benchmark 或 Agent framework 整组留出**的泛化测试（若数据分布足够），避免随机划分导致虚高。比例可先按 train/dev/test=80/10/10 做候选，在数据审计后调整并写明依据。所有测试划分冻结并存文件，不得依据测试准确率反复修改。
9. 原版 Who&When 184 条禁止参与训练与校准；先在 Pro-dev 上确定 Prompt 与参数，固定后再一次性评测原版。

### 统一轨迹对象（示意，实际字段可扩展）

```json
{
  "trace_id": "ww-hand-0001",
  "dataset": "who_when",
  "subset": "handcrafted",
  "task_query": "User's original task (without reference answer)",
  "steps": [
    {"step_id": "s0001", "agent_id": "Planner", "kind": "message", "content": "..."},
    {"step_id": "s0002", "agent_id": "Researcher", "kind": "tool_call", "content": "..."}
  ],
  "metadata_public": {"source_benchmark": "...", "num_steps": 2}
}
```

私有标签**单独文件且 inference 进程不可读取**：`{"trace_id":"...","gold_agent_id":"Researcher","gold_step_id":"s0002"}`。这是数据合同，不是凭空声称两个数据集原本就有同一字段。

## 四、环境与工程结构

推荐在 Linux/CUDA 环境运行；先检查 `nvidia-smi`、PyTorch GPU 检测、Python 版本和磁盘空间。可用 24GB 显存卡时优先单卡运行 Kev-4B BF16；先跑推理再判断是否需要多 GPU 训练。若受限于 Windows 原生环境，记录具体兼容问题并优先采用可用的 Linux 服务器/WSL2，不要直接改系统环境。

```text
failure-attribution-exp/
  README.md
  pyproject.toml              # 或 requirements + 锁定版本
  configs/
    data.yaml                 # 数据路径 / split / 清洗策略
    p1_kev_zeroshot.yaml      # Kev 版本、prompt、方式、预算
    p2_qwen.yaml
    p3_finetune.yaml
    p4_baselines.yaml
  src/fa_exp/
    data/                     # ingest, schema, sanitize, split, validate
    models/                   # common Predictor interface, kev, qwen, emfa(optional)
    prompts/                  # 有版本号的 prompt 模板
    eval/                     # score, compare, bootstrap, latency
    train/                    # 只在 P3 实现
    cli.py
  data/raw/                   # gitignored，不提交大文件
  data/processed/             # canonical traces
  data/splits/                # 冻结 ID 列表
  data/private_labels/        # gitignored，严格隔离
  results/                    # JSONL、CSV、机器信息、Prompt 版本
  reports/
    PROGRESS.md
    DATA_AUDIT.md
    P1_ZERO_SHOT.md
    P2_QWEN_COMPARE.md
    P3_FINETUNE.md
    P4_EMFA_COMPARE.md
    FAILURE_CASES.md
  tests/
    test_data_mapping.py
    test_no_leakage.py
    test_metrics.py
    test_prompt_budget.py
    test_resume.py
```

推荐统一 CLI（**以下命令是需要 Codex 实现的接口，不是现成可直接运行的第三方命令**）：

```bash
python -m fa_exp.cli audit-data --config configs/data.yaml
python -m fa_exp.cli prepare-data --config configs/data.yaml
python -m fa_exp.cli validate-data --config configs/data.yaml
python -m fa_exp.cli run --config configs/p1_kev_zeroshot.yaml --split dev --limit 20
python -m fa_exp.cli run --config configs/p1_kev_zeroshot.yaml --split ww_locked --resume
python -m fa_exp.cli report --results results/p1_kev_zeroshot/
```

**上游 Kev 已确认的本地启动方式（先按其实际 README 固定环境）**：

```bash
git clone https://github.com/jaredpalmer/kev.git
cd kev
uv sync --extra serve
uv run --extra serve python -m kev.serve --run jaredpalmer/kev-4b@v1.0 --port 8009
```

上游源码要求 Python 3.12/3.13；请以源码环境文件为准。将 Kev 部署在独立环境，不要误用 `pip install kev`（该 PyPI 包并非此仓库）。使用 `/v1/systemone` 的 `choice` / `noul` 接口；不要把 Kev 当成支持自由文本生成的聊天模型。模型与版本：

- Kev：`jaredpalmer/kev-4b@v1.0`，底座 `Qwen/Qwen3.5-4B-Base`；Hub 中 Kev-4B 是 LoRA + 决策头，不是完整的独立语言模型。
- 生成式对照：`Qwen/Qwen3.5-4B`（后训练指令模型）；可额外做 `Qwen/Qwen3.5-4B-Base` 的受控候选评分实验，但 Base 不适合直接当聊天模型比较。
- 运行卡和框架的兼容性须先 smoke-test；默认 `bf16`，有兼容问题时记录精度退化和偏差。需要多 GPU 时先确定最简可运行方案，默认单并发。

## 五、P1：Kev-4B Zero-shot（第一优先级）

### 5.1 建议实施的输入方案

**主方案 A：直接选步骤（`choice`）**
- `state`：公开任务描述 + 按原执行顺序排列的多 Agent 轨迹；每一步有唯一 `step_id` 和 Agent ID。
- 问题：`Which execution step is the earliest decisive error whose correction could recover the failed task? Select exactly one step ID, not merely the final symptom.`
- `criteria`：候选项为轨迹中**所有合格的 Agent 执行步骤 ID**，描述包含该步 Agent 名称和极短的原文片段（同样规则生成），候选不许因标签而删选。
- 使用 `answers[...].choice` 获取预测 step ID，通过步骤映射反查 agent ID；**Agent 正确率和 Step 正确率来自同一个预测 pair**。如需直接 Agent 分类，可作为独立辅助实验，不要与 step 的派生 Agent 混为一个 joint 预测。

**消融方案 B：先选 Agent 再选 Step**
- 第一次 `choice` 从所有出现的 Agent 里选 Agent；第二次 `choice` 从**预测** Agent 的步骤中选 step。
- 可另做 `oracle_agent→step` 测试作为误差来源诊断，但这不是可部署方法，且绝不能混入主表。

**消融方案 C：逐步 `noul` 判定**
- 对每个候选步骤问：`If this step alone were corrected and downstream execution continued, is it likely that the final task failure would be avoided?`。
- 记录每个步骤的 P(yes)，以最高得分定位（可另测最早高于阈值的步骤，阈值仅在 dev 固定）。注意二分类分数不保证不同问题间可比较；记录为不同方法而非 A 的等价实现。
- 逐步骤提问成本可能明显高于 A；必须计入完整 end-to-end 耗时，避免只比较单次前向耗时。

### 5.2 长轨迹和公平输入

Kev-4B 的**已验证效果上下文**约 8,192 tokens，虽然服务器支持更长的 state。必须分别记录：
- `full_within_8k`：全轨迹与候选选项完整放入预算，主结果中优先分析这部分。
- `long_over_8k`：不准暗中裁切包含错误的中间步骤。使用**事先固定、与标签无关**的压缩规则（保留所有步骤 ID / Agent / 时间顺序，各步文本按统一 token 上限缩短，并保留明确的工具错误和末端输出）；记录实际长度和被裁切字段。
- 若候选步骤数超过 Kev `choice` 接口 255 项上限，使用固定大小的分层块选择，块划分仅依据步骤时间顺序，禁止以真实错误标签分块。单独报告该策略与覆盖率。
- 仅用于研究诊断的 `gold_included_upper_bound` 等任何使用 gold 决定窗口的设置不得进入主结果表，最好不实现。

### 5.3 运行顺序

1. 单元测试：构造 5 条简单轨迹，确认 `step_id→agent_id` 映射、预测解析与计分完全正确。
2. 环境 smoke-test：用 5–10 条 Pro-dev 轨迹，确认 Kev 服务返回合法 choice/probabilities，token 长度正常，没有 OOM/超时。
3. **20 条 Pro-dev 调试 + 100 条 Pro-dev 小规模比较**：检查三种 Prompt / 候选方式，观察是否全部预测第一步/最后一步、选项顺序敏感与超长覆盖率。仅在 dev 选定主方案和 prompt 后冻结。
4. 对原版 Who&When 184 条做一次正式评测（58 + 126 分开），输出结果并与已发表 EMFA 数值并排展示，但注明“文献引用，不是同环境复现”。
5. 使用 3 种固定的候选选项排列（原序/固定 seed 打乱的 2 次）做稳健性补充，不以更高的一次结果代替主结果。

P1 必须输出：`P1_ZERO_SHOT.md`、`results/p1_*/predictions.jsonl`、`metrics.json`、`cases_top_errors.csv`、`runtime.csv` 和输入 Prompt 模板版本。

## 六、P2：Kev 与 Qwen3.5-4B 对照

采用相同的测试 traces、同一份公开输入内容、同一候选步骤集合、相同的上下文截断策略与同一个步骤映射。至少比较：

| ID | 模型 / 方法 | 输出形式 | 用途 |
|---|---|---|---|
| K0 | Kev-4B Zero-shot（P1 最终主方案） | `choice` 概率 | 决策模型基线 |
| Q0 | Qwen3.5-4B（post-trained） | 生成一个 `step_id` 的受约束 JSON | 同参数规模的实用生成式基线 |
| Q1（可选） | Qwen3.5-4B-Base | 各候选 `step_id` 的 token log-prob / 标准化评分 | 进一步区分底座与决策头影响；需明确它与 K0 的训练差异 |

统一输出 `{"step_id":"s0007"}`，无效 JSON、不存在的 ID、拒答、超时一律记录为失败，不能偷偷重试直到成功；如设置一次固定重试，所有方法都用同一重试政策，且计入时间成本。

生成式 Qwen 比较 `temperature=0` 能否稳定运行；如不支持，固定随机种子和采样配置，记录版本。为科学公平，考虑同为 0 reasoning 和允许 reasoning 的两个 Qwen 设置，分别报告，不要混在一起。数据给谁看、上下文预算和后处理要一致；生成 token 上限、warmup、显存、CUDA 同步后的耗时分别统计。

**不能根据 K0 与 Q0 的差异直接得出“System 1 架构比 Transformer 更优”结论**，因为 Kev 的底座也是 Transformer/混合注意力网络，且训练目标不同。结论应限定为“此预训练/后训练模型与此决策头在失败定位任务上的表现比较”。

## 七、P3：Kev-4B 专用微调

### 启动条件
- P0 标签校验、数据防泄漏和 split 审计全部通过。
- P1 表明该方案至少能正常解析、结果不全部落在无意义的多数类别；否则先排查 Prompt、上下文和输入任务定义，而不是盲目训练。

### 训练数据与方法
1. 仅使用 Who&When Pro **训练划分**，优先文本多 Agent 轨迹；保留 dev 选超参，test 与原版 Who&When 完全不参与训练。
2. 首选保持与 P1 一致的 `choice` 目标（一个 trace 选择一个关键 step）；对过长或候选超限轨迹按预定规则处理。候选列表生成不得用 gold 信息改变难度；必要时加明确 `none_of_the_above` 但需保证训练/测试定义一致。
3. 备选 `noul` 逐步骤训练：正例为标注的关键步骤；负例要包含随机步骤、末端错误症状、与关键步骤相邻的步骤、同 Agent 的干扰步骤。注意同轨迹多个样本不得跨 train/dev/test；报告训练时正负比例与推理时的选择规则。
4. 基于 Kev 官方 `kev.train` 和数据 JSONL 合同，尽可能复用原库而不是重写决策头。官方例子（请在锁定版本中核对）：

```bash
uv run python -m kev.train --data train.jsonl --base Qwen/Qwen3.5-4B-Base \
  --init_from jaredpalmer/kev-4b --epochs 2 --lr 2e-5 --batch 1 \
  --accum 8 --dtype bf16 --checkpointing 1 --device cuda --out runs/failure_attribution
```

5. 优先用小规模样本验证 forward/backward 与显存可行，再做正式训练。推荐初始预算：1–2 epoch、学习率 `1e-5` / `2e-5` 两组、种子至少 3 组（若计算资源允许）；不能因测试结果选最优。验证集仅用于早停与校准。
6. 保存 `Kev-ZS`、`Kev-FT` 在**完全相同的官方测试样本、Prompt、输入预算、候选集合**下的差异，附 95% 置信区间；单独报告训练耗时/显存/数据量。
7. 必须有一个 `source benchmark / framework hold-out` 泛化结果，避免模型只是记住某类错误注入模式。

如果 `choice` 训练损失与服务推理的选项顺序、截断策略不一致，先修复数据合同；禁止在测试集上根据表现调整清洗规则。

## 八、P4：与 EMFA / 公开基线比较

### 首先做基线可复现性核查
- EMFA：arXiv 2610.11600。检查作者是否公开代码、Prompt、补充材料和完整预处理；**不允许把论文介绍伪装成可以直接 import 的 EMFA Python 包**。
- Who&When 原版官方仓库有 All-at-Once、Step-by-Step、Binary Search 基线可查；优先实现至少一个同模型/同数据的 prompt baseline，帮助区分“模型差异”与“方法差异”。
- 如 EMFA 未提供完整实现/依赖闭源 GPT-4o，先采用**论文报告值的引用比较**（明确不同运行环境、调用费用不可直接比），再决定是否经论文描述做“非官方近似复现”。所有近似实现必须单独命名，不能称为 EMFA 官方复现。

EMFA 论文在原版 Who&When 上报告：

| 子集 | Agent Top-1 | Step Top-1 |
|---|---:|---:|
| Hand-Crafted（58） | 74.14% | 32.76% |
| Algorithm-Generated（126） | 66.67% | 50.00% |

原论文采用 GPT-4o，并对其 EMFA 结果平均 3 次运行；务必核对 evaluation setting 是否无任务标准答案（论文默认无 ground truth）。

### 所有可同环境复现的方法都输出
- Step Top-1 / Agent Top-1 / Joint Top-1（主指标）；可选 Top-3 Step、按错误位置的偏差 `|pred_step-gold_step|`、长轨迹桶、Agent 数量桶。
- 子集单独准确率、加权 micro 平均、macro（两子集或 Pro 各 framework 的宏平均）；**不要把原版 Who&When 的 pooled accuracy 冒充 Pro 官方 framework macro 口径**。
- 失败/排除率、无效输出率、输入 tokens 分布、模型推理耗时 p50/p95、端到端每轨迹耗时、峰值显存。
- 本地成本统一按 GPU-seconds、或事先声明的 GPU 租金假设折算美元；API 方法另按实际账单。Kev API 的 `usage.output_tokens` 可能是答案序列化 token 数，**不可当作真正生成 token 与 Qwen 直接比较**。
- 每种方法先 warm-up，测量单并发，计时前后 CUDA synchronize；不同 GPU/上下文设置单独报告，避免误导。
- 逐 trace 保存预测 ID、gold ID（仅打分结果文件可见）、分数/probabilities、耗时、Prompt hash、截断标记、错误类型。
- 准确率差异使用按 trace 配对的 bootstrap 95% CI（例如 2,000 次重采样，固定种子），必要时补 McNemar 检验；小样本不以 1–2 个百分点波动直接断言胜出。

## 九、P5（可选研究探索）：做出比“换模型分类”更明确的方法

前四阶段确认 baseline 后，尝试一个紧贴自动规划诊断的**最小方法改进**：

**方案 1：两阶段候选定位**
- 阶段 1：不依赖 gold 的规则或轻量模型，沿工具输出/Agent 信息传递关系筛出 Top-K 可疑步骤。
- 阶段 2：Kev 对候选进行排序；低置信度案例才交给更强生成式模型或 EMFA 风格的验证步骤。
- 比较 `Kev 全量选步`、`候选筛选 + Kev`、`候选筛选 + Kev + 升级`，保持总计算预算可比。
- 单独报告 **候选召回率** `gold_step ∈ topK`，防止筛选阶段把真错误排除后只统计成功样本。

**方案 2：错误传播信息消融**
- 同一 Kev 模型 + 同一预算，比较：仅原始轨迹 / 加入由公开行为可确定的工具-消息依赖关系 / 去掉 Agent 身份 / 只保留末尾步骤。
- 目标是检验 **跨 Agent 传播信息是否真正帮助找到最早关键错误**，而不仅是提供更多 tokens。

**后续规划修复验证（非第一轮必须实现）**：固定相同 Agent 运行环境和修复 token/轮次预算，比较把修复请求送给 `predicted step/agent`、`last symptom`、`random`、`oracle` 的任务恢复率。没有真实可重放环境前，不能把“定位准确率”写成“任务成功率提升”。

## 十、统一实验输出与质量要求

### `predictions.jsonl` 最低字段

```json
{
  "trace_id": "...", "method": "kev_choice_zs", "model_revision": "...",
  "prompt_version": "v1", "seed": 42,
  "pred_step_id": "s0012", "pred_agent_id": "Researcher",
  "candidate_count": 34, "input_tokens": 6270, "truncated": false,
  "valid_output": true, "latency_ms": 838, "peak_vram_mb": 11300,
  "error": null
}
```

`gold_*` 与 `is_correct` 单独在评测器运行后输出，不能从预测进程调用到 `private_labels`。数值仅作 schema 示意，并非实验测量。

### 必须自动通过的测试

- `test_no_leakage`：向 `reference_answer` / `ground_truth` / `extras` 注入特征字符串，断言最终 Prompt 中不存在；尝试将标签文件路径传入 inference，必须拒绝。
- `test_mapping`：每一个参与评测的 gold step 必须能映射到 canonical step；0-index/1-index 人工示例正确。
- `test_scoring`：Agent 对、Step 错时 Joint 必须错；Step 对且派生 Agent 对时 Joint 必须对；超时与无效输出分母不被删除。
- `test_reproducibility`：同配置固定 seed、固定版本可复跑；可 resume 而不重复统计样本。
- `test_budget`：全长度与压缩后 token 数有日志；候选范围、超限分层逻辑不访问 gold。

### 报告格式

每个阶段先给出 `数据量/有效量/跳过量`，再给总表和 Hand-Crafted / Algorithm-Generated 子表。然后写 `成功/失败案例各 5 个`（展示任务简述、模型定位步骤、真正错误步骤、错误传播链及模型判断可能错误的原因），最后写结论与下一轮决定。不要只输出一个总体 Accuracy。

## 十一、执行节奏与停止条件

| 时间节点（建议） | 阶段 | 最小交付 |
|---|---|---|
| 11/04–11/06 | P0 | 数据审计、统一 schema、防泄漏与评测测试、Kev smoke test |
| **11/07** | **P1** | Kev-4B 零样本原版 benchmark 报告（或明确的失败/覆盖诊断） |
| 11/08–11/12 | P2 | Qwen-4B 同预算对比，至少一份公平的子集/全量报告 |
| 11/13–11/20 | P3 | 一版 Kev 微调 + 独立测试 + 泛化验证 |
| 11/21–11/27 | P4/P5 | 基线对比、候选筛选/结构化消融是否值得做的判断 |
| 11/28–12/06 | 论文准备 | 固定核心表格、误差分析、摘要草稿 |

**停止/转向判断**：
- P1 如果大量样本因模型 8K 限制而丢失，优先修复长轨迹表示并分桶评测，不要靠排除长轨迹刷准确率。
- P1 如果模型几乎只猜最后一步，先做 `position-bias` 消融和 oracle-free 的候选方案，而非直接微调。
- P3 如只提高 Pro 随机测试集，而对整框架留出或 Who&When 原版无提升，应报告过拟合或数据口径差异，不宣称泛化成功。
- P4 若准确率不优于 EMFA，也可能有速度/成本研究价值，但需用同条件测量，且 ICAPS 论文仍需明确规划诊断与修复贡献。

## 十二、经过核查的参考资源

### 2026-11-18 论文验证阶段（按后续用户授权执行）

1. 用原训练集制作双人独立盲评。按任务组去重，在复核视图和基础视图各抽 18 条，再按框架和轨迹长度分层。两人只读冻结输入，分别判断字段、继承/覆盖/纠正、可见后果和最早来源，逐字引用证据，允许证据不足。两份完整回卷先分别封存，再与已封存的模型和数据集标注比较。报告每层人数、分歧、可判定率和典型证据。分歧保留供人工仲裁。
2. 在已观察的同一开发 140 条比较无文本的角色/位置/长度基线、原生零样本 Kev、P3 seed42、严格局部复核和受预算约束的 BLADE 交接审计。固定基础候选、复核门控、候选顺序、可见日志与每次请求预算；额外调用分别计费。报告 Agent/Step/Joint、救回与误伤、按任务组配对的 95% 区间和逐样本记录。官方 BLADE 缓存复现与本地适配分别报告。
3. 用既有三种子 P3 结果开始撰写实验与局限。真实字段方法须先达到既有校准、保护与开发净增门槛，再冻结源码、权重、输入与退出规则，登记一个与开发及原训练组隔离且未用于选方法的新验证集。已分析过的 Pro-test、整框架留出和原版 184 统一标为历史外部评测。效率主张需要在同一整机空闲服务器、相同候选与冷暖机协议下，端到端测量基础调用、严格局部、完整共享读取与按需读取的均值、P95、峰值显存及请求量。机制样本和缓存回放各自单列。

本阶段实施记录见 `failure-attribution-exp/reports/PAPER_READINESS_20261118.md`。仅在原有权重上推理，任务书中早期的阶段启动说明保留作历史记录。

- Kev 官方仓库及其 Python API、训练入口：https://github.com/jaredpalmer/kev
- Kev-4B 权重及模型卡：https://huggingface.co/jaredpalmer/kev-4b
- Qwen3.5-4B（post-trained）：https://huggingface.co/Qwen/Qwen3.5-4B
- Qwen3.5-4B-Base：https://huggingface.co/Qwen/Qwen3.5-4B-Base
- Who&When 官方仓库（184 条）：https://github.com/mingyin1/Agents_Failure_Attribution
- Who&When Pro 评测仓库：https://github.com/ag2ai/whowhen_pro
- Who&When Pro 数据集：https://huggingface.co/datasets/Leoxx/whowhen_pro
- EMFA 论文：https://arxiv.org/abs/2610.11600
- ICAPS 2027 CFP：https://icaps27.icaps-conference.org/calls/cfp/

---

## 最后给 Codex 的执行要求

**现在只执行 P0 → P1。** 请先列出当前环境、预计数据大小和必要依赖，然后直接实现并运行；不要等用户对每个小步骤确认。权限/网络/GPU 如果阻塞，保留可运行工程与确切的错误日志，清楚说明哪些已经验证、哪些没跑。完成 P1 后再根据真实结果提出 P2/P3 的具体实验设置，禁止提前编造准确率或假装微调已经完成。
