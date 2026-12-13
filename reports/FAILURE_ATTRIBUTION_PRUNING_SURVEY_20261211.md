# 哪些公开失败归因方法可以用作剪枝对照

核查日期为 2026 年 12 月 11 日。本文关注一个具体接口：在已知失败的多智能体执行轨迹上，筛选器能否在看到责任步骤标注之前交出一组原始步骤编号，供同一个 KEV 读取完整轨迹并终判。原生算法的准确率、从原生中间阶段导出的候选名单、截取最终排名构造的 Top-K 名单，分别回答不同的问题。[当前 KEV 配对实验](KEV_PRUNING_20261210.md)

## 可以实际接入的公开方法

| 方法 | 取得哪些候选 | 核查到的复现材料与适用范围 |
|---|---|---|
| **MASPrism** | Qwen3-0.6B 用第一次预填充的负对数似然找异常步骤，用注意力找上游候选。第二次预填充恢复症状及候选的全文，再计算上游步骤的最终排名。可以接第一次的候选，也可以从公开的最终排名取前 K，两者需分别命名。 | ASE 制品提供可运行代码和 184 条原版轨迹的精简预测。论文采用不提供任务参考答案的条件。存档能省去生成原版最终排名的推理；在 MacNet 上需另跑，并使用实际轨迹字段适配输入。[原论文](https://arxiv.org/html/2605.07509) · [作者制品 DOI](https://doi.org/10.5281/zenodo.19940111) · [逐例排名镜像](https://github.com/GuihaiChen1998/Lycc42-masprism-ase26/blob/3bafb6ba510d3263bf248ba15a77cb4b5501febd/results/raw_outputs_sanitized/rq1/whowhen_predictions_minimal.csv) |
| **TRIAGE** | 对各步做多轮可疑度评估，再用结构影响选出送入修复评估的候选。官方流程输出 `2b_cascade/replay_allowlist.jsonl` 的 `allowed_step_ids`，默认修复候选数为 3。 | 官方代码及脚本化离线示例可运行，默认提示排除任务参考答案。该名单约束哪些步骤进入修复评估；作者最终的归因排名仍包含所有候选。用这份名单限定 KEV 的输出，应注明是 TRIAGE 筛选阶段与 KEV 的组合。TriageBench 中委员会评定的修复优先级属于评估标签。[AACL 论文](https://aclanthology.org/2026.aacl-short.27/) · [候选名单源码](https://github.com/jimmywang585/triage-failure-attribution/blob/84019e5336f13edcbdc6e2a86884b7c95a0c1511/triage/stage2b.py#L185-L234) · [作者仓库](https://github.com/jimmywang585/triage-failure-attribution) |
| **CHIEF** | 建立层次因果图后，第 5 阶段 `step5_predict_candidate_set` 返回 `candidate_error_steps` 及原步号，第 6 阶段做原生终判。第 5 阶段适合直接保存名单。 | 官方代码提供模型端点配置与 `--without_ground_truth`。第 5 阶段提示要求至少 5 个候选，对原版长轨迹更有意义，在每条只有 4 个候选的 MacNet 上应记录全保留和越界的实际频数。论文对照应同时注明是否使用带注释的检索示例。核查到的整集最终预测文件没有保存第 5 阶段名单，取得名单需要运行相应阶段。[论文](https://arxiv.org/abs/2602.23701) · [第 5 阶段](https://github.com/Mr-Capybara/CHIEF/blob/2b47170c41913c8bdea34397f7d52c65360dcef9/CHIEF.py#L962-L989) · [运行及保存逻辑](https://github.com/Mr-Capybara/CHIEF/blob/2b47170c41913c8bdea34397f7d52c65360dcef9/CHIEF.py#L1267-L1333) |
| **Who&When Binary Search / Hybrid** | Binary Search 在当前时间区间内选择前半或后半，递归到单个回合。Hybrid 先预测责任智能体，排除其他智能体的行动，再逐步定位。 | 官方 CLI 提供 Binary Search，可运行本地指令模型。单候选时沿用原分数和重新打分必然相同，因此研究重打分效应要截取预先指定的中间区间，并单列原生单步终点。原版程序会读取任务参考答案，开放记录条件需显式去掉它。Hybrid 在原论文有描述和实验，官方基础 CLI 无独立开关。“预测智能体的全部步骤 + 全文 KEV”是按论文规则做的适配。[ICML 论文及 Hybrid 表 3](https://arxiv.org/html/2505.00212#S5.T3) · [官方源码](https://github.com/ag2ai/Agents_Failure_Attribution/blob/main/Automated_FA/Lib/utils.py) · [本地固定版入口](../vendor/who_when/Automated_FA/inference.py) |
| **FAMAS** | 借助同任务多次成功或失败执行，以动作簇的出现情况计算可疑分数。将原失败轨迹中的步骤映回动作簇，再按可疑分数留前 K。 | 官方提供聚类、多次重跑工件和离线频谱评分代码，本次已经复算。任务成败属于额外证据，适合单列多轨迹条件。动作簇与原步骤可一对多，须预先指定边界同分规则。原版已有工件，迁移到 MacNet 需要可比的同任务多次运行。[论文](https://arxiv.org/abs/2509.13782) · [固定版频谱实现](https://github.com/geyu00/FAMAS/blob/9e4fd182abcb0626e77f7c61f627c6c9430f4c78/code/spectrum/sbfl_martix.py) |

## 在本项目 134 条原版轨迹上的核验

**MASPrism 有可评估的现成排名。** 作者制品 RQ1 的原版预测覆盖 184 条。按子集与实例、题目 ID 和原历史长度核对，项目的 134 条全部能对齐。制品排名采用原始历史的零基下标。13 条名单中出现了当前任务不允许选择的人类起始消息，需先过滤，再从保留的排名取前 K。采用项目的冻结标签，排名第一命中 46/134，前 3 个合规候选覆盖 81/134，全部已发布合规候选覆盖 97/134。取前 3 时有 4 条只剩不到 3 项。制品里两条人工构造轨迹的评分键超出了对应历史长度，以上数字统一采用本项目的基准键。81 条是可由终判命中的上限，实际命中取决于 KEV 如何选择。[作者制品](https://doi.org/10.5281/zenodo.19940111) · [逐例发布文件](https://github.com/GuihaiChen1998/Lycc42-masprism-ase26/blob/3bafb6ba510d3263bf248ba15a77cb4b5501febd/results/raw_outputs_sanitized/rq1/whowhen_predictions_minimal.csv)

**TRIAGE 已验证到筛选接口。** 在临时目录运行官方固定版的 `examples/offline_demo.py`，脚本化模型完成可疑度评分、修复及验证，生成真实格式的候选名单与最终排名。再把项目 134 份原始记录及原注释转成官方适配器要求的 CSV，运行数据加载，得到 132 条解析与校验成功，其中 3 条因责任智能体字段不匹配被撤出，最终 129 条进入下游。这个检查使用本地冻结版数据和官方加载器。正式对照宜从本项目固定的公开输入直接映射到 TRIAGE 的步骤结构，逐项核对回原步号，并公布原生数据加载的覆盖率。此轮没有做 134 条的 TRIAGE 模型推理。[离线示例](https://github.com/jimmywang585/triage-failure-attribution/blob/84019e5336f13edcbdc6e2a86884b7c95a0c1511/examples/offline_demo.py) · [数据加载与撤出逻辑](https://github.com/jimmywang585/triage-failure-attribution/blob/84019e5336f13edcbdc6e2a86884b7c95a0c1511/triage/datasets/who_and_when.py)

**CHIEF 的参考答案开关和检索库是两个独立的信息来源。** 关闭任务参考答案后，第 1 阶段仍可按题干检索带注释步骤的示例。对项目题干与作者 GAIA 知识库进行规范化精确匹配，102/134 条轨迹、96/124 个不同任务组在库中有同题文本。这是知识库覆盖检查，实际检索命中还取决于检索后端。若主实验限定只看公开执行记录，可使用源码中的无检索回退并明确标注配置。若保留原生检索，则应记录每题检索到的示例和同题情况。[检索代码](https://github.com/Mr-Capybara/CHIEF/blob/2b47170c41913c8bdea34397f7d52c65360dcef9/CHIEF.py#L335-L357) · [GAIA 检索库](https://github.com/Mr-Capybara/CHIEF/blob/2b47170c41913c8bdea34397f7d52c65360dcef9/rag/kb/gaia_kb.json)

**FAMAS 的频谱可离线复算。** 从官方 175 份工件重建频谱，能对齐本项目的 129 条轨迹，含 115 条自动生成和 14 条人工构造。另 5 条在工件中缺失。129 条共有 1,170 个项目可选步骤，其中 708 个有频谱分数。按前 3 名、截止分数相同的全部保留，得到 429 个候选，覆盖 83/129 条标注。若同分按时间先后只保留至多 3 项，覆盖降为 77/129。各基线应匹配实际 K。该评分使用多次执行的成败，归因标签用于评分；论文也已在 Who&When 上分析过参数选择。[频谱实现](https://github.com/geyu00/FAMAS/blob/9e4fd182abcb0626e77f7c61f627c6c9430f4c78/code/spectrum/sbfl_martix.py) · [原论文参数分析](https://arxiv.org/html/2509.13782#S5.SS4)

**MASPrism 与 KEV 自身初排的等规模覆盖。** 每条轨迹先确定能从制品保留几步，然后令 KEV 在同一条上也保留这么多步。下表采用共同的 134 条和评分键。排名前 3 时，51 条只有 MASPrism 名单覆盖标注，另有 31 条只有 KEV 名单覆盖标注，因而两种筛选器提供了不同的测试机会。[逐轨迹对齐表](../results/pruning_literature_20261211/masprism/aligned.csv) · [复算脚本](../scripts/masprism_archive_audit.py)

| 每条最多保留 | MASPrism 覆盖 | KEV-4B 同 K 覆盖 |
|---|---:|---:|
| 1 | 46/134 | 26/134 |
| 3 | 81/134 | 61/134 |
| 5 | 97/134 | 87/134 |

MASPrism 制品中两条入选轨迹的旧评分键与 Who&When 较早的上游版本一致，两版执行历史相同。FAMAS 的短名单、同分情况和未覆盖案例也已逐条保存，供下一轮构建 KEV 的实测菜单。[旧版标注示例](https://github.com/ag2ai/Agents_Failure_Attribution/blob/d14db544ed3/Who%26When/Hand-Crafted/54.json) · [冻结版标注](https://github.com/ag2ai/Agents_Failure_Attribution/blob/b2bae5c5b06d681d04ea5e9b63b7a30525c04925/Who%26When/Hand-Crafted/54.json) · [FAMAS 逐轨迹名单](../results/pruning_literature_20261211/famas/shortlists.jsonl) · [FAMAS 覆盖核验](../results/pruning_literature_20261211/famas/summary.json)

## 与主线密切相关、需要额外实现的方法

- **FALAT** 按任务和失败输出建立外部预期，对不重叠窗口做分层摘要，识别异常候选，再按传播、纠正或影响中止等依赖类型收窄。反事实验证前的高置信清单最多 3 项，可以直接定义与 KEV 的组合。论文给出阶段说明、提示附录及 API 推理设置，本次未核实到作者发布的可运行实现或逐轨迹名单。适合列为按论文重实现的对照。[论文方法与附录](https://arxiv.org/html/2606.00765)
- **EMFA** 用传播分支和循环分支各提出至多 2 个候选，取并集后再验证。作者 arXiv 源包内有算法细节和代表性提示。未核实到成套官方代码、完整模板或逐轨迹候选，项目原 P4 也记录尚未执行。可重实现筛选阶段并单独评估覆盖。[原论文](https://arxiv.org/html/2610.11600v1) · [源包与补充材料](https://arxiv.org/src/2610.11600) · [项目 P4 记录](P4_EMFA_COMPARE.md)
- **DeFA** 显式召回可疑事件，并使用依赖传播信息诊断。作者做过固定候选集合的消融，移除传播解释后，候选覆盖率维持 83.2%，步骤准确率从 52.7% 变为 40.2%。这可用于讨论终判所读证据的作用。当前 KEV 对照固定执行证据并改变允许选择的步骤，二者测量的效应不同。[DeFA 方法与消融](https://arxiv.org/html/2610.01256v1)
- **BLADE、AgentRx** 可以作为证据增强方法。BLADE 选择审计哪些上游交接，官方终判仍列入全部事件。AgentRx 将约束违规报告交给裁判。把违规步骤或审计端点设为唯一可选项，需要说明是另行构造的剪枝规则。[BLADE 终判源码](https://github.com/GXG-CS/BLADE/blob/a3d95cf5d2cfd31651dc65a0a6298e05daa987d9/blade/operators/diagnosis.py#L18-L39) · [AgentRx 官方项目](https://github.com/microsoft/AgentRx)

## 最小可比实验

第一轮用 **MASPrism 最终排名前 3、TRIAGE 修复评估名单、当前依赖追查**。每条轨迹固定各筛选器实际留下的 K，在相同轨迹上匹配 KEV 初排前 K 和随机 K。把候选恢复到原始时间顺序，向 KEV 提供相同的完整证据、指令和步骤文本。记录标注覆盖、沿用原分数的命中、重打分的命中，分别给出改对、改错、错换另一错项，以及原选对且标注仍在时的改错分母。另报单候选、全保留、过滤后缺项的条数。原算法的端到端结果单列，有公开成品排名的还应报告其自身 Top-1。这样能比较不同来源的候选集合，也能直接检验外部筛选器是否触发 KEV 的有害改判。[现有配对统计](../scripts/kev_pruning_score_20261210.py)
