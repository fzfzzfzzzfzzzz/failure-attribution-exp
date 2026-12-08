# 数学选择题评测的模型与权重

本次登记以 2026 年 12 月 3 日为准。表中“已发布”指可取得官方权重和推理实现。实际进入某个面板的版本、样本数和推理设备以该面板的逐题记录和运行配置为准。短 SHA 供阅读，评测程序保存完整 SHA。[版本登记与适配代码](../scripts/system_one_math_models.py)

| 优先级 | 模型 | 权重版本 | 骨干、原生读出与运行条件 |
|---|---|---|---|
| P0 | Kev 0.8B / 4B / 9B / 27B | `bf75a6a8` / `6cfce5c2` / `b5d8c18e` / `01b81998` | 前三者分别为 Qwen3.5 对应尺寸的 Base，27B 为 Qwen3.8-27B。四个发布均附带决策头。程序调用官方 checkpoint、选项编码和指针头，使用发布温度。9B 与 27B 沿用项目中已有的不可变版本，便于配对复算。[Kev 实现](https://github.com/jaredpalmer/kev) · [9B 固定版本](https://huggingface.co/jaredpalmer/kev-9b/tree/b5d8c18e44c60888d138b65cb6507ff0a5a448a0) · [27B 固定版本](https://huggingface.co/jaredpalmer/kev-27b/tree/01b81998019be550f0ae858727df49bac9511195) |
| P0 | SanSi 1.4B / 2.6B | `29132e39` / `ce08f611` | Ouro-1.4B `574fa66c` / Ouro-2.6B `1ed04250`。每个发布包含 LoRA 与八套读出，支持 2–26 个选项。官方函数在相同计算轨迹的每一轮返回完整分布，以独立固定循环预算调用测延迟。[发布代码](https://github.com/minnesotanlp/Sansi/tree/a8ad5e6f4059b21a9c23cb77b7ef428b679ad120) · [1.4B 配置](https://huggingface.co/minnesotanlp/SanSi/blob/29132e39d9f4f8d07ec6dab399b0c13ef724e7a9/sansi_config.json) · [2.6B 配置](https://huggingface.co/minnesotanlp/SanSi-2.6B/blob/ce08f611c01d8d7f25683071779dce04a6347f5e/sansi_config.json) |
| P0 | Clef-Flash / Clef | `22b75507` / `171287b2` | Qwen3.5-9B / Qwen3.8-27B 与独立决策 Transformer。权重包含官方 Python 序列化器和原生分类头。沿用项目中已测的发布脚本，拒绝超出本面板 16,384 token 限额的输入。[Flash](https://huggingface.co/Cloudflare/clef-flash) · [Clef](https://huggingface.co/Cloudflare/clef) |
| P0 | Jeva-4B | `f78e14e2` | 发布包自带 Qwen3.5-4B 骨干、LoRA 和集合决策头。使用原始候选文本，关闭跨题选项缓存和空答案，超长输入报错。推理库应单独安装。[权重](https://huggingface.co/LIQIIIII/Jeva-4B) · [运行时](https://github.com/LiQiiiii/Jeva/tree/e2104e0720100f979f2cdd456a1cbbee96da0abd) |
| P1 | Jeff-1.1-Qwen-4B | `e2c4fb2f` | Qwen3.5-4B 的字母读出加可学习校正，应用官方分类型温度，基准采用无生成、长输入拒绝、最多 16 个选项的单次前向。另有 Qwen-27B 与 Gemma 家族的公开权重。[4B 权重](https://huggingface.co/jgeuter/Jeff-1.1-Qwen-4B) · [运行时](https://github.com/j-geuter/Jeff/tree/2c446ca3249f31c83cc4a230f3aed605858da330) · [模型集合](https://huggingface.co/collections/jgeuter/jeff-11-6ada6708f3ed49beaf0f97ae) |
| P1 | JevK5 / JevK5-9B | `c4f7fdb3` / `d6521a18` | Qwen3.5-4B / 9B。原生运行时仅读答案字母 logits，应用发布温度，本面板限 16 项以保持单次前向。[4B](https://huggingface.co/alibiserikbay/JevK5) · [9B](https://huggingface.co/alibiserikbay/JevK5-9B) · [推理实现](https://github.com/allebee/jevk5/tree/f26426d16f59e8bbe1470e5b162cc89329e29b29) |
| P1 | Perplexity Decider Flash v1.3 / Decider v1.3 | `3df8d577` / `1e8da838` | Qwen3.5-4B / Qwen3.8-27B。官方权重包含原生推理包、带双向注意力的骨干和 typed readout，默认本地 `Decider.decide` 路径。[Flash](https://huggingface.co/perplexity-ai/pplx-decider-flash-v1.3) · [27B](https://huggingface.co/perplexity-ai/pplx-decider-v1.3) · [训练说明](https://www.perplexity.ai/hub/blog/perplexity-decider) |
| P2 | AnyJev / Tacit | 1.7B `1cb46fff`、2B `30d2b954`、4B `af3fa1dc`、8B `3e4df896`、9B `884838f1` | AnyJev 的训练免费接口可读取普通 LLM 的字母分布。Tacit 是直接发布的自蒸馏模型，1.7B/4B/8B 使用 Qwen3，2B/9B 使用 Qwen3.5。适配选择官方 one-forward 路径；自适应生成需另设实验。[官方实现](https://github.com/nokia-applied-research/AnyJev/tree/35311c58955716cb8955ce1368a665988bc63735) · [权重集合](https://huggingface.co/collections/morriszjm/anyjev) |
| P2 | RELOAD | 未确认可直接运行的作者权重 | 论文给出 0.4B–4B 的编码器/解码器训练实验，重复中间层块，以控制器选择计算预算。论文引用的 Von 与 Kev 均为参考模型。未确认带已训练循环及控制器的作者检查点，本轮跳过训练复现。[原论文](https://arxiv.org/abs/2611.07736) |
| 探索 | Lev / Laya | Lev-1.4B `89cf8956`、Lev-2.6B `9d85df95`；Laya `44240c3b` | Lev 已发布 Ouro 上的逐轮 LoRA、决策头和深度温度，可作为 SanSi 的同骨干对照。Laya 为编码器决策模型，独立传入同一组选项。两者保留为探索性模型。[Lev 官方发布](https://github.com/OpenLAIR/lev) · [Laya 权重](https://huggingface.co/convaiinnovations/laya) |

## 训练集与公开基准的关系

- SanSi 的作者清单将 MMLU、MMLU-Pro、CommonsenseQA 列为知识类远迁移评测。它们没有出现在作者列出的决策后训练源中。Ouro 预训练语料与各题的逐条交集仍未知。[SanSi 数据构建](https://github.com/minnesotanlp/Sansi/tree/a8ad5e6f4059b21a9c23cb77b7ef428b679ad120/data)
- Kev-27B 固定发布将 MMLU-Pro 纳入开发阶段的准入及种子选择判据；Kev-9B 也报告 MMLU-Pro 开发成绩。这使 MMLU-Pro 和未参与发布选择的数据具有不同的解释范围。精确重叠需结合题号和原始发布清单核对。[27B 模型卡](https://huggingface.co/jaredpalmer/kev-27b/blob/01b81998019be550f0ae858727df49bac9511195/README.md) · [9B 模型卡](https://huggingface.co/jaredpalmer/kev-9b/blob/b5d8c18e44c60888d138b65cb6507ff0a5a448a0/README.md)
- JevK5-4B v0.3 明确使用 GSM8K、CommonsenseQA、AQuA-RAT 的训练划分。其作者披露 v0.2 曾使用 MMLU-Pro 测试样本，v0.3 重新训练并排除了 MMLU、MMLU-Pro 和 BBH。评测应按该版本、该数据集的划分解释结果。[v0.3 模型卡](https://huggingface.co/alibiserikbay/JevK5/blob/c4f7fdb3aeab5582336406e78d3bef11bf98833d/README.md)
- Clef 已在作者评测中报告 MMLU、MMLU-Pro、GSM8K 的选择式成绩。作者预先评测、使用同源训练划分和实际出现同一测试题是三个不同证据等级。其余模型以及各家骨干对本面板原文的预训练覆盖度记录为未知。[Clef 模型卡](https://huggingface.co/Cloudflare/clef)

## 运行环境

单机接口为 `load_adapter(model_key, device=..., model_dir=..., revision=...)`，随后调用 `predict(state, question, options)`。SanSi 支持额外的本地 `backbone_dir` 以及 `predict(..., loops=T)`。每个输出包含按原序的概率和从 0 开始的选择索引。跨题缓存、输入设备、权重加载时间、实际预算与热推理计时按运行配置解释。没有传回输入 token 数的官方接口记录空值。

依赖按家族隔离。Kev 可将项目中的 `vendor/kev` 加入 Python 路径。Jeva 和 Jeff 分别使用对应版本仓库的 `src`，SanSi 使用仓库根目录，JevK5 使用仓库根目录或安装发行包。Perplexity 使用固定权重快照中 `source/src` 及其依赖。Torch、Transformers、PEFT 和各家推理库应以各次运行配置为准，不同模型不能共享未经验证的 Transformers 主版本。

Ouro 对照在两个原始权重上使用 SanSi 的原生提示和相同答案字母，按预算设置发布模型的 `total_ut_steps`，从每轮已归一化的状态取原始 LM head 的选项分布。模型配置的默认循环数为 4。本比较的 1–8 轮衡量固定预算，8 轮进入超出原始默认预算的探索区间。SanSi 1–8 轮均有相应训练读出。每道题的一行记录保留八轮概率，行内延迟对应实际运行的总预算。单独的延迟实验在各基准按预先固定的散列规则取一道原题，以相同样本独立执行八个预算。汇总中相邻轮错改对率除以上一轮答错数，对改错率除以上一轮答对数，分母为零的格子留空。相对第 1 轮的正确率变化区间按基础题配对 bootstrap 2,000 次。[Ouro 1.4B 实现](https://huggingface.co/ByteDance/Ouro-1.4B/blob/574fa66cb8bf5abdc979642d01cf2b79b16bfab1/modeling_ouro.py) · [Ouro 2.6B 实现](https://huggingface.co/ByteDance/Ouro-2.6B/blob/1ed04250da1a9936042725d302e81c8fa2ab5abd/modeling_ouro.py) · [预算计时和汇总](../scripts/system_one_math_sansi.py)

## Lev-1.4B 的原生四轮对照

同一台 RTX 3070 Laptop 上，Lev-1.4B 在 320 道原生数学原题的第 1–4 轮依次答对 78、129、155 和 170 题。第 1 至 4 轮中，118 道由错转对，26 道由对转错，净增 28.75 个百分点。以各基准为层、按题配对重采样 10,000 次的 95% 区间为 +22.2 至 +35.3 个百分点。相同题目、同卡、第 4 轮的 SanSi-1.4B 答对 162 题，Lev 答对 170 题，二者差 +2.5 个百分点，配对区间为 −2.8 至 +7.8。两家模型使用各自发布的输入编码、决策头和精度设置。[Lev 四轮分组统计](../results/system_one_math_20261203/new/lev14_native320/loops.csv) · [SanSi 四轮及扩展预算](SYSTEM_ONE_MATH_SANSI_20261203.md)

本轮使用 seed 0 的发布适配器、官方 FP32 骨干与共享指针头，以及发布者提供的四个逐深度温度。输入通过原生的严格长度检查。主预测沿同一轨迹返回四组概率，单行耗时为整条四轮请求的耗时。另跑 139 条紧凑面板，两次合计覆盖 419 条不同输入。两个面板共有的 40 道原生数学题，四轮每个候选的概率完全一致。对独立抽查题分别运行官方 1、2、3、4 轮固定深度入口，和主预测相应读出的最大概率绝对差为 0。[固定预算核验](../results/system_one_math_20261203/new/lev14_native320/native_parity.json) · [紧凑面板与重复题核验](../results/system_one_math_20261203/new/lev14_compact/repeated_input_check.json)

复跑在独立环境将 OpenLAIR 源码 checkout 放在 `PYTHONPATH` 首位，其 Python 包名为 `kev`。Ouro 基座取发布文件固定版本 `574fa66cb8bf5abdc979642d01cf2b79b16bfab1`。[Lev 固定权重](https://huggingface.co/songdj/Lev-1.4B/tree/89cf89563a21d3d23ffe2db6947c179887c31b4c) · [官方固定深度示例](https://github.com/OpenLAIR/lev/blob/fd584e9b4893ed040054e10995a77aa339ec3313/examples/fixed_depth.py)

```bash
export PYTHONPATH=/path/to/OpenLAIR-lev
P=data/processed/system_one_math_20261203
R=results/system_one_math_20261203
A=/path/to/Lev-1.4B/snapshots/89cf89563a21d3d23ffe2db6947c179887c31b4c
RUN=results/lev_replay
python scripts/system_one_math_run.py --model lev-1.4b --loops 4 --model-dir "$A" --input "$R/diagnostics/sansi_hardware/native320.jsonl" --smoke "$P/smoke.jsonl" --protocol "official FP32; batch one; synchronized" --out "$RUN"
python scripts/system_one_math_lev_verify.py --model-dir "$A" --run "$RUN"
python scripts/system_one_math_sansi.py summarize --input "$RUN/predictions.jsonl" --out "$RUN/loops.csv"
```
