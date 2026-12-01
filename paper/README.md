# ICAPS 2027 论文工作稿

`main.tex` 是英文匿名工作稿，按 ICAPS 2027 主会实证长文组织。`references.bib` 是引用库，`aaai2027.sty` 和 `aaai2027.bst` 来自官方 Author Kit。提交前由作者修订正文、核对引用和披露要求，并确认代码和数据的匿名提供方式。[征稿说明](https://icaps27.icaps-conference.org/calls/cfp/) · [AAAI-27 Author Kit](https://aaai.org/authorkit27/) · [ICAPS 审稿指南](https://icaps27.icaps-conference.org/organisation/reviewing/)

## 编译

在本目录使用带 BibTeX 的 LaTeX 环境，依次运行以下命令。

```text
pdflatex -halt-on-error main.tex
bibtex main
pdflatex -halt-on-error main.tex
pdflatex -halt-on-error main.tex
```

## 正文证据索引

| 正文结论 | 数据与证据 |
|---|---|
| Held-Out Results 的准确率、种子标准差和配对区间 | [逐种子指标](../results/p3_formal_v1/final/metrics.csv)、[完整汇总](../results/p3_formal_v1/final/metrics.json)、[选参记录](../results/p3_formal_v1/selection.json)、[运行报告](../reports/P3_FORMAL.md) |
| 数据筛选、分组与作者身份判定 | [数据审计](../reports/DATA_AUDIT.md)、[正式协议](../reports/P3_FORMAL_PROTOCOL.md)、[冻结清单](../data/splits/p3_formal_v1_freeze.json) |
| 5 个新任务组、10 对字段交换，回答概率平均下降 8.60 pp | [汇总](../results/paper_field_swap_v1/fresh/summary.json)、[逐例和原文核对](../reports/FIELD_SWAP_TRAIN_20261119.md)、[冻结方案](../configs/paper_field_swap.json) |
| 3 个新任务组、24 对上下文与呈现对照，回答概率平均下降 2.90 pp | [逐例得分](../results/paper_context_routing_v1/fresh/case_results.jsonl)、[汇总](../results/paper_context_routing_v1/fresh/summary.json)、[运行报告](../reports/FIELD_CONTEXT_ROUTING_TRAIN_20261119.md)、[冻结方案](../configs/paper_context_routing.json) |
| 来源声明与上游证据是否可见的交互 | [冻结方案](../configs/paper_evidence_visibility.json)、[汇总](../results/paper_evidence_visibility_v1/summary.json)、[运行报告](../reports/EVIDENCE_VISIBILITY_TRAIN_20261119.md)、[原始日志和压缩输入审计](../reports/TEMPORAL_CLAIM_AUDIT_20261119.md) |
| 140 条开发集上的结构对照、局部复核和受限交接审计 | [结构与局部指标](../results/paper_readiness_v1/controls/metrics.json)、[交接审计指标](../results/paper_readiness_v1/blade/comparison_metrics.json)、[方法与案例](../reports/PAPER_READINESS_20261118.md)、[字段读者报告](../reports/FIELD_EVIDENCE_20261118.md) |

正式评估的英文指令来自 [Prompt v3 源码](../src/fa_exp/prompts/build.py)，完整配置见 [基础输入](../configs/p1_selected.yaml) 和 [训练与评估](../configs/p3_formal.yaml)。

> Diagnose the failed execution from its public record. For each candidate, consider whether correcting that step and continuing execution would avert the failure. Select the earliest decisive error step, distinguishing its cause from later consequences.

| 实验材料 | 完整版本 |
|---|---|
| `jaredpalmer/kev-4b` | `6cfce5c2fa4b4bd64026336ab649c5ca78857d52` |
| `jaredpalmer/kev` 源码 | `2074cc44256200bb37540103fa4572901faa10f3` |
| `Qwen/Qwen3.5-4B-Base` | `1001bb4d826a52d1f399e183466143f4da7b741b` |
| `Leoxx/whowhen_pro` text | `0bd196c8a040841c4ae167ab33cc8151de246f1f` |
| `mingyin1/Agents_Failure_Attribution` | `b2bae5c5b06d681d04ea5e9b63b7a30525c04925` |
| `GXG-CS/BLADE` 交接审计组件 | `a3d95cf5d2cfd31651dc65a0a6298e05daa987d9` |

## 下一版写作待补

- 36 条双人盲评材料已制备，当前缺少两份完整回卷和计分结果。现有证据只能描述选定日志中的模型反应，人工可诊断性、标注一致性和证据缺失比例仍待报告。
- 正式三种子、140 条开发对照和训练集机制干预回答各自的研究问题。图复核尚无独立评估。EMFA 引用来自论文，受限 BLADE 采用的是固定路径上的交接审计组件。较早删除、改写和分支复核的完整结果可在补充材料中补入。[删除复核](../reports/SOURCE_DELETION_REPLICATION_20261118.md) · [多措辞对照](../reports/SOURCE_MULTIWORDING_TRAIN_20261118.md) · [分支复核](../reports/BRANCH_TRANSFER_REPLICATION_20261118.md)
- 投稿版仍需作者确认匿名代码与逐例输出的发布范围、补充材料内容和 AI 辅助披露。2027 审稿指南的政策段落目前仍引用 ICAPS-26 及 AAAI-26 的文字，作者应按最终适用要求完成投稿版本。[ICAPS 审稿指南](https://icaps27.icaps-conference.org/organisation/reviewing/)
