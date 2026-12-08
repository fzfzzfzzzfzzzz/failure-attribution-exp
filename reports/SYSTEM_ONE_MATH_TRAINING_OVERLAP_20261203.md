# 数学核心面板与作者训练、开发数据的逐题核对

比较对象为冻结核心面板的 320 道原生数学题，每个基准 32 道。**已核实的训练文件中，题干精确命中为零。** Kev 的开发流程中发现两道有实质内容重合的题，一道连四个选项及顺序都一致，另一道保留了原题和四个选项并增加六个干扰项。作者锁定测试另有一道原题重合。零命中仅适用于下列文件和字面判据，各模型底座的预训练覆盖仍未知。

## 核对范围

| 模型与版本 | 已取得并逐题比较的分区 | 题干命中情况与覆盖边界 |
|---|---|---|
| Kev-0.8B、4B、9B v2 | 五个发布训练来源，按文件记录数分别为 decision-v7/train 12,576、night2/dates_unknowable 1,425、documents-v1/train 5,219、hard-v1/train 6,000、devtools-v1/train 5,320 | 共 30,540 个输入记录，展开 40,772 个问题，零命中。多个尺寸复用来源，训练时 replay、选项随机化和轮数不增加被查的原始记录数。 |
| Kev-27B v1 | 在其 15,401 条最终训练配方中，已查 decision-v7 和 night2 两个输入源，共 14,001 条 | 两个来源零命中。官方清单另列 1,400 个长文本记录。固定公开镜像未提供整份训练文件及长文本输入文件，故这 1,400 条保留为未知。 |
| Kev 开发、校准、锁定测试 | decision-v7/dev 1,204、documents-v1/dev 568、hard-v1/dev 700、devtools-v1/dev 900、transfer-v4/dev 764、transfer-v9/dev 1,264、transfer-r3/calibration 580、transfer-r3/test 1,260、transfer-v4/test 764 个记录 | 命中见下表。公开文件包含某些协议排除的来源和渲染变体。9B 的校准只取 transfer-r3 中指定的 448 题及 transfer-v9 的 200 道 MMLU-Pro；未将整份文件都归为已校准。私有镜像中的 breadth-v1 与 tasksource-heldout-v1 没有逐题核对。 |
| JevK5 4B v0.3、9B v0.3.3 | 两个发布共用的最终混合目录 v03-mix-r20-open2，完整 train 47,460、dev 2,359 | 两个分区均零命中，SHA-256 与作者清单一致。训练内实际有 AQuA-RAT 791 条、GSM8K 2,373 条；开发各有 40 条。开发另有 MMLU auxiliary_train 来源 40 条，正式训练文件无此来源。早期 v0.2 曾用 MMLU-Pro test 的披露对应其他权重。 |
| SanSi-1.4B、2.6B | 两个尺寸共用的 main/train 中，按作者代码和输入重建 12 个 Kev 衍生文件，5,800/12,800 题（45.3%） | 12 个完整文件的解压内容均与作者 SHA-256 一致，零命中。余下 7,000 道训练题及 2,471 道开发题没有完成逐题核对。官方开发清单含原生 MMLU 120、MMLU-Pro 60、Kev v9 衍生 MMLU 16、MMLU-Pro 40 题，故这两类知识基准在作者开发流程中出现过。 |
| Jeff-1.1-Qwen-4B | OpenDecisions 全部 2,352 条，用于选择训练长度 | 零命中。模型卡另列 261,561 条训练问题及独立校准用途，此处没有逐条取得其训练和校准实例。 |
| Jeva-4B | 官方代码中的 4 条微调格式示例 | 示例零命中。作者将其标为格式演示。对应权重、源码及 Jeva-Eval 发布记录未给出可确认属于该权重训练或开发的逐题清单，覆盖记为未知。 |

Kev 各阶段及分区用途见对应模型卡和官方训练清单。[0.8B](https://huggingface.co/jaredpalmer/kev-0.8b/blob/bf75a6a8848ea6960ff2ed108d9ed44c2941174f/README.md) · [4B](https://huggingface.co/jaredpalmer/kev-4b/blob/6cfce5c2fa4b4bd64026336ab649c5ca78857d52/README.md) · [9B v2](https://huggingface.co/jaredpalmer/kev-9b/blob/b5d8c18e44c60888d138b65cb6507ff0a5a448a0/README.md) · [27B v1](https://huggingface.co/jaredpalmer/kev-27b/blob/01b81998019be550f0ae858727df49bac9511195/README.md) · [27B 训练配方](https://github.com/jaredpalmer/kev/blob/2074cc44256200bb37540103fa4572901faa10f3/evals/round6/b1v2/manifest.json)

JevK5 发布归档指定了最终训练目录，9B 模型卡说明 0.3.3 复用相同数据。SanSi 的逐文件校验清单涵盖开发集的学科组成。Jeff 与 Jeva 的材料分别说明选模用途和示例性质。[JevK5 归档](https://huggingface.co/datasets/alibiserikbay/jevk5-archive/blob/ddcc2bc37d4edabbdce88c96f3c96af8e2210ed3/README.md) · [JevK5 9B](https://huggingface.co/alibiserikbay/JevK5-9B/blob/d6521a18a86999190e9d775c915af3d6d6772fc4/README.md) · [SanSi 清单](https://github.com/minnesotanlp/Sansi/blob/a8ad5e6f4059b21a9c23cb77b7ef428b679ad120/data/checksums.json) · [Jeff 模型卡](https://huggingface.co/jgeuter/Jeff-1.1-Qwen-4B/blob/e2c4fb2f00189672c77e9d9a1619a8fd4884ab2d/README.md) · [Jeva 源码](https://github.com/LiQiiiii/Jeva/tree/e2104e0720100f979f2cdd456a1cbbee96da0abd) · [Jeva-Eval](https://huggingface.co/datasets/LIQIIIII/Jeva-Eval/tree/068237c5f9e8c1b66a9e117ee2367b4c699663a2)

## 有匹配的核心题

| 核心 item_id | 作者分区及项目内题号 | 用途与对照结果 |
|---|---|---|
| `MMLU-high_school_statistics/164/original` | transfer-r3/test，`mmlu/test/5596` | 购物券民调误差题，题干、四个选项及顺序一致。9B v2 的 short-states 开发门槛纳入了此分区中非 emotion 来源，包含该题。 |
| `MMLU-elementary_mathematics/123/original` | transfer-v9/development，`mmlu_pro/test/8134` | 五袋黑红笔的题干一致。原题四个选项完整包含在作者十选菜单内。27B v1 用此 200 题板判定候选种子，9B v2 用其拟合发布温度。0.8B、4B 模型卡也报告此板结果，并记录了未采用的候选温度拟合。 |
| `MMLU-abstract_algebra/11/original` | transfer-v4/test，`mmlu/test/11` | 作者锁定测试中出现原题及相同选项顺序，也出现置换和增删选项的版本。四条匹配记录计作一道核心题，单列作者测试重合。 |
| `MMLU-abstract_algebra/92/original` | transfer-r3/test，`mmlu/test/3890` | 两题都问 “Which of the following statements is true?”，四个选项没有一个相同。这个通用问句不能识别同一题，敏感性分析保留该题。 |

共同题敏感性有两个剔除集合。开发集口径统一剔除高中统计 164 和初等数学 123。额外考虑作者锁定测试时再剔除抽象代数 11。各模型先沿用原排行榜的共同题交集，再剔除指定题号，并在十个基准内各自算准确率后等权平均。机器可读清单同时保存两个集合及各证据等级。[题号清单](../results/system_one_math_20261203/diagnostics/training_overlap_item_ids.json)

## 复现与解释

运行 `python -X utf8 scripts/audit_system_one_training_overlap.py`。脚本从固定提交取得源文件，逐条提取完整 state、question、instructions 及其中的文本字段，使用 Unicode NFC 规范化、折叠空白、保留大小写与数学符号。题干完全相同时，再比较全部选项的有序文本和无序多重集。只剥离 SanSi 适配器添加的字母选项前缀。自身正对照还原 320/320 个题号及其有序选项。改写、翻译、等价公式、题干嵌在更长自由文本中及训练时的随机菜单增强未作相似度检索。完整输出逐分区记录文件哈希、记录数、问题数、来源行号和选项交集。[核对脚本](../scripts/audit_system_one_training_overlap.py) · [逐分区结果](../results/system_one_math_20261203/diagnostics/training_overlap.json)
