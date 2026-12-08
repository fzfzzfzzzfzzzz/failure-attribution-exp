# Jeff、Clef 与 Kev 在同一批决策题上的表现

在 78 条 Who&When-Pro 开发轨迹上，Jeff-4B 比 Kev-4B 多定位对 22 条失败步骤，Clef-Flash-9B 比 Kev-9B 多定位对 16 条。直接把 Kev 从 4B 换到 9B 只多答对 1 条。数学和程序推理没有出现同样的排序。

| 任务与指标 | 题数 | Kev-4B | Jeff-1.1-Qwen-4B | Kev-9B | Clef-Flash-9B |
|---|---:|---:|---:|---:|---:|
| Who&When-Pro · 失败步骤 | 78 | 33（42.3%） | **55（70.5%）** | 34（43.6%） | 50（64.1%） |
| Who&When-Pro · 执行者 | 78 | 52 | **59** | 44 | 53 |
| Who&When-Pro · 执行者与步骤均正确 | 78 | 29 | **54** | 32 | 45 |
| AQuA-RAT · 数学 | 88 | 41 | 39 | **45** | 39 |
| CommonsenseQA · 常识 | 88 | 63 | 66 | 66 | **77** |
| RegisterMod10 · 执行程序 | 16 | 6 | 4 | **8** | 4 |

表中为答对题数。每列的 78 条失败轨迹相同，分别按三个指标评分。[所有逐题选择与标注](../results/jev_family_20261203/scored.jsonl) · [各任务、框架和历史面板的结果](../results/jev_family_20261203/summary.csv)

## 同一道题上，哪些选择发生了变化

| 配对比较 | 任务 | 原来错、改后对 | 原来对、改后错 | 准确率差（百分点） | 配对 95% 区间 |
|---|---|---:|---:|---:|---:|
| Kev-4B → Jeff-4B | 失败步骤 | 26 | 4 | +28.21 | [+12.50, +44.00] |
| Kev-9B → Clef-9B | 失败步骤 | 20 | 4 | +20.51 | [+10.39, +31.95] |
| Kev-4B → Kev-9B | 失败步骤 | 9 | 8 | +1.28 | [−11.11, +13.25] |
| Clef-9B → Jeff-4B | 失败步骤 | 10 | 5 | +6.41 | [−3.80, +15.49] |
| Kev-9B → Clef-9B | 常识 | 14 | 3 | +12.50 | [+3.41, +21.59] |
| Kev-9B → Clef-9B | 数学 | 13 | 19 | −6.82 | [−19.32, +5.68] |

Jeff 和 Clef 在归因上都超过同规模的 Kev。Jeff 的点估计更高，两者差异的区间仍包含零。数学的总数也掩盖了分歧，例如 Jeff 相对 Kev-4B 改对了 17 道数学题，同时改错 19 道。程序题只有 16 道，Clef 比 Kev-9B 少答对的 4 道全部来自把原先正确的题改错。[完整配对计数与区间](../results/jev_family_20261203/paired.csv)

### 归因分数有多少与步骤位置有关

看过主结果后，我们补算了固定选第一步和最后一步的规则。在这 78 条里，固定选最后一个候选就能答对 48 条。Jeff 比该规则多答对 7 条，差值为 +8.97 个百分点，配对 95% 区间为 [−1.43, +18.84]。Clef 多答对 2 条，差值为 +2.56 个百分点，区间为 [−5.80, +11.39]。这批数据支持两个模型优于相应 Kev 的结论，对它们能否稳定超过末步规则仍有较大不确定性。[位置规则的逐模型对照](../results/jev_family_20261203/who_position.csv)

| 按标注分层 | 轨迹数 | Kev-4B | Jeff-4B | Kev-9B | Clef-9B |
|---|---:|---:|---:|---:|---:|
| 最后一个候选属于标注 | 48 | 26 | 41 | 28 | 40 |
| 最后一个候选一定错误 | 30 | 7 | 14 | 6 | 10 |

Jeff 的 22 条净增中有 7 条来自末步一定错误的组，Clef 的 16 条净增中有 4 条来自这一组。举例来说，在轨迹 `gaia_magentic-one_0076` 中，网页已给出从印度至古实的经文，协调者却把人名 Xerxes 当作寻找地点的线索，让搜索转向伊朗。标注把第 3 步判为起错处，Jeff 和 Clef 均选中该步，两个 Kev 则都指向沿用错误线索的第 4 步。反方向的例子是 `gaia_magentic-one_0131`。编码者在第 2 步答出 *right*，协调者在第 3 步把 *left* 改释为动词过去式并改答 *arrived*。两个 Kev 和 Clef 均命中标注的第 3 步，Jeff 错选第 2 步。[原始公开轨迹](../results/jev_family_20261203/public.jsonl) · [标注与逐题选择](../results/jev_family_20261203/scored.jsonl)

## 只改动一个事实，模型能跟着改答案吗

每格为“原题和改题都答对的对数 / 双向概率移动的对数”。双向概率移动要求新正确项概率上升、旧正确项概率下降。例如 6 / 10 表示 12 对中有 6 对两端皆对，10 对的概率朝预期方向移动。

| 历史主开发题的改动 | 编辑对数 | Kev-4B | Jeff-4B | Kev-9B | Clef-9B |
|---|---:|---:|---:|---:|---:|
| 给出中间量，再换成另一个值 | 12 | 6 / 10 | 6 / 11 | 6 / 11 | 6 / 11 |
| 替换自然题干中的一个前提 | 16 | 7 / 11 | 2 / 10 | 8 / 12 | 7 / 12 |

显式给出中间量时，四个模型都只在 6/12 对上实现正确切换。改变自然前提时，Jeff 两端皆对的只有 2/16 对，可见它在失败归因上的优势没有延伸到这组数学题。不同模型输出概率的温度也不同。历史 Kev-4B 诊断使用 T=1，Kev-9B 的发布温度约为 2.19，因此“概率双向移动”应和首选表现分开读。表中两行共享 12 道基础题，另有每类 3 对的历史补充组，完整计数见附件。[逐对结果](../results/jev_family_20261203/fact_pairs.csv) · [两组面板的全部计数](../results/jev_family_20261203/fact_summary.csv)

## 实验设计

主面板有 270 个公开输入。AQuA-RAT 和 CommonsenseQA 各 88 题，每类取自三个既有面板的 24、16、48 题，来源都是数据集的训练划分。RegisterMod10 有 16 道五选一程序题，要求按顺序执行赋值并返回指定寄存器的值。每个模型读取相同的证据、指令、候选 ID、候选文本和顺序，使用各自发布的原生决策接口。一次请求只问一个选择题。项目曾对这些题作过评估，本轮没有用它们训练模型或选择超参数。[公开输入与来源哈希](../results/jev_family_20261203/manifest.json) · [比较协议](../configs/jev_family_20261203.json)

Who&When-Pro 使用既有开发集 140 条轨迹中的 78 条。纳入条件为历史题面未经截断，原生 Kev 输入不超过 4,096 tokens，候选数在 2 至 16 之间。实收轨迹有 3 至 13 个候选，64 条来自 Magentic-One、12 条来自 Debate、2 条来自 MetaGPT，对应 33 个原始任务。逐条核对了完整历史请求与 Kev 响应记录的请求哈希。Step 指所选步命中数据集标注。Agent 指该步公开执行者命中标注。Joint 要求两者同时命中。12 条轨迹接受三个步骤，其余各接受一个。[面板生成代码](../scripts/jev_family_panel.py)

概率来自各模型的原生选项读出。Jeff 关闭可选的生成式推理，采用部分双向注意力和末位置决策头。Clef-Flash 用联合 schema 决策头读取主干状态，为选项同时打分。Kev 用 LoRA 和指针头。4B 对照中的两个模型分别使用 Qwen3.5 指令底座与 Base 底座，9B 对照的底座版本和后训练过程也有差异。此设计比较已发布模型的整体行为，不能估计只替换决策头的因果效应，也没有测量 Clef 同时处理多个问题时的收益。[Jeff-1.1-Qwen-4B](https://huggingface.co/jgeuter/Jeff-1.1-Qwen-4B) · [Clef-Flash](https://huggingface.co/Cloudflare/clef-flash) · [Kev-4B](https://huggingface.co/jaredpalmer/kev-4b) · [Kev-9B](https://huggingface.co/jaredpalmer/kev-9b)

同题比较给出从错到对、从对到错的题数，以及准确率差的 95% 配对 bootstrap 区间。Who&When-Pro 每次重采样整个原始任务，同任务的多条轨迹一起进入样本。其余任务按历史面板分层重采样题目。共 10,000 次，种子为 20261203。各区间按单项比较计算。Kev-4B 复用归档原生分数，历史运行包括完整前向与服务端前缀缓存两条数值路径。Who&When-Pro 上的 Kev-4B 直接用原服务记录的首选，概率仅保留四位小数。[逐题评分程序](../scripts/jev_family_score.py)

另用历史 AQuA 单事实替换实验检查模型是否跟随事实改选。34 对编辑来自 19 道基础题，共 68 个输入。其中 19 个自然原题端点也在主面板内。改题保留选项，只替换一个数值或前提并改变正确答案。双向移动要求新正确项概率上升且旧正确项概率下降。正确切换要求原题和改题两端都选对。两种编辑分别报告，独立计分。[历史配对设计](../results/system_one_fact_following_20261203/design/pairs.jsonl) · [诊断评分程序](../scripts/jev_family_fact_pairs.py)

三组新增模型各完成 270 个主输入和 68 个诊断输入，共 1,014 次有效决策。输入均完整保留，候选 ID 顺序逐题核对通过。Kev-4B 来自同题归档。本轮均采用零样本原生决策，使用 BF16 主干，未量化。9B 对照选用发布的 Kev-9B v2。原生包装、后训练、温度、LoRA 的合并方式和实际计算内核因模型而异。两套新 9B 模型和 Jeff 的输入、输出及权重版本都有校验记录。[Jeff 运行记录](../results/jev_family_20261203/jeff/environment.json) · [Kev-9B 运行记录](../results/jev_family_20261203/kev9b/metadata.json) · [Clef 运行记录](../results/jev_family_20261203/clef/environment.json)

从工程根目录运行以下命令可在 CPU 上重建题面并从已完成的预测复算表格。

```bash
python scripts/jev_family_panel.py
python scripts/jev_family_fact_pairs.py prepare
python scripts/jev_family_score.py
python scripts/jev_family_fact_pairs.py score
```

重新推理可使用相应模型的入口，通过 `--help` 查看权重路径、输入和独立输出目录的参数。[Jeff 推理入口](../scripts/jev_family_jeff.py) · [Kev-9B 推理入口](../scripts/jev_family_kev9b.py) · [Clef 推理入口](../scripts/jev_family_clef.py)
