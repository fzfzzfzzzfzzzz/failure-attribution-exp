# 选项扰动能否帮助冻结模型纠错？

2026-12-01 · 272 道题 · 三种实现 · 112 道最终评估题

原生 KEV 在 112 道最终评估题上的答对数由 64 变为 62，纠正 3 题、改错 5 题。三个任务的答对数都与同查询次数的纯重排持平。三项任务分别评估，合计仅用于核对题数。

## 完整候选池上的纠错

每一行均在验证集上从真实子菜单均值、组合均值、B3、B4 中选定一种方法，再在测试题上与该模型的原题答案逐题比较。R 是原先答错、最终答对的题数，H 是原先答对、最终答错的题数。区间为按来源组配对重采样 2,000 次所得的净准确率差，单位为百分点。

| 任务 | 模型 | 验证所选方法 | 题数 | 答对题数 | 准确率 % | R / H | 净差 [95% 区间] | 均菜单数 / 秒 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| CommonsenseQA | 原生 KEV | 真实子菜单均值 | 48 | 36 → 33 | 75.0 → 68.8 | 0 / 3 | -6.2 [-14.6, +0.0] | 5.0 / 0.77 |
| AQuA-RAT | 原生 KEV | B3 | 48 | 26 → 26 | 54.2 → 54.2 | 2 / 2 | +0.0 [-8.3, +8.3] | 11.0 / 1.75 |
| Who&When | 原生 KEV | 重排与子菜单均值 | 16 | 2 → 3 | 12.5 → 18.8 | 1 / 0 | +6.2 [+0.0, +18.8] | 8.1 / 15.32 |
| CommonsenseQA | 树形 KEV | 真实子菜单均值 | 48 | 35 → 35 | 72.9 → 72.9 | 0 / 0 | +0.0 [+0.0, +0.0] | 6.0 / 0.80 |
| AQuA-RAT | 树形 KEV | B3 | 48 | 27 → 27 | 56.2 → 56.2 | 5 / 5 | +0.0 [-12.5, +12.5] | 11.0 / 1.19 |
| Who&When | 树形 KEV | 真实子菜单均值 | 16 | 1 → 1 | 6.2 → 6.2 | 0 / 0 | +0.0 [+0.0, +0.0] | 5.0 / 18.78 |
| CommonsenseQA | Amit CI | B4 | 48 | 28 → 26 | 58.3 → 54.2 | 0 / 2 | -4.2 [-10.4, +0.0] | 11.0 / 0.54 |
| AQuA-RAT | Amit CI | B4 | 48 | 15 → 17 | 31.2 → 35.4 | 7 / 5 | +4.2 [-10.4, +18.8] | 11.0 / 0.79 |
| Who&When | Amit CI | 真实子菜单均值 | 16 | 3 → 3 | 18.8 → 18.8 | 0 / 0 | +0.0 [+0.0, +0.0] | 4.0 / 6.51 |

[全方法的条件纠错率、伤害率、错换错和成本](../results/choice_response_20261201/analysis/main.csv)。Amit CI 使用独立权重，树形与原生 KEV 共享检查点。

## 新增信息与特征消融

B0 用原始分数、候选排名、与最强对手的间隔及整题分布。B1 加入重排特征，B2 加入屏蔽后的子菜单特征，B3 将同一套统计量换成真实子菜单响应，B4 加入匹配的屏蔽参照和残差。下表列出测试答对题数。最强简单方法由验证集确定。

| 任务 | 模型 | B0 | B1 | B2 | B3 | B4 | 验证所选简单法 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| CommonsenseQA | 原生 KEV | 36 | 35 | 34 | 34 | 35 | 33（真实子菜单均值） |
| AQuA-RAT | 原生 KEV | 24 | 27 | 27 | 26 | 27 | 26（原题） |
| Who&When | 原生 KEV | 2 | 4 | 3 | 2 | 2 | 2（原题） |
| CommonsenseQA | 树形 KEV | 35 | 35 | 35 | 35 | 35 | 35（原题） |
| AQuA-RAT | 树形 KEV | 27 | 28 | 27 | 27 | 26 | 27（原题） |
| Who&When | 树形 KEV | 1 | 1 | 2 | 2 | 1 | 1（原题） |
| CommonsenseQA | Amit CI | 28 | 28 | 28 | 28 | 26 | 28（原题） |
| AQuA-RAT | Amit CI | 13 | 14 | 19 | 19 | 17 | 15（原题） |
| Who&When | Amit CI | 1 | 2 | 2 | 2 | 2 | 3（原题） |

| 任务（原生 KEV） | 配对比较 | 答对数 | R / H | 净差百分点 [95% 区间] |
| --- | --- | --- | --- | --- |
| CommonsenseQA | mask_mean → delete_mean | 34 → 33 | 0 / 1 | -2.1 [-6.2, +0.0] |
| CommonsenseQA | B2 → B3 | 34 → 34 | 0 / 0 | +0.0 [+0.0, +0.0] |
| CommonsenseQA | B2 → B4 | 34 → 35 | 1 / 0 | +2.1 [+0.0, +6.2] |
| CommonsenseQA | perm_equal_selected_real → selected_real | 33 → 33 | 0 / 0 | +0.0 [+0.0, +0.0] |
| AQuA-RAT | mask_mean → delete_mean | 26 → 27 | 2 / 1 | +2.1 [-4.2, +8.3] |
| AQuA-RAT | B2 → B3 | 27 → 26 | 1 / 2 | -2.1 [-10.4, +4.2] |
| AQuA-RAT | B2 → B4 | 27 → 27 | 0 / 0 | +0.0 [+0.0, +0.0] |
| AQuA-RAT | perm_equal_selected_real → selected_real | 26 → 26 | 1 / 1 | +0.0 [-6.2, +6.2] |
| Who&When | mask_mean → delete_mean | 2 → 2 | 1 / 1 | +0.0 [-18.8, +18.8] |
| Who&When | B2 → B3 | 3 → 2 | 0 / 1 | -6.2 [-18.8, +0.0] |
| Who&When | B2 → B4 | 3 → 2 | 0 / 1 | -6.2 [-18.8, +0.0] |
| Who&When | perm_equal_selected_real → selected_real | 3 → 3 | 0 / 0 | +0.0 [+0.0, +0.0] |

同预算重排按验证所选方法逐题匹配菜单数。屏蔽分数直接在真实删项的父排列上截取幸存候选并重做 log-softmax。[全部配对比较](../results/choice_response_20261201/analysis/comparisons.csv)

## 外部删除错误选项

两端均使用同一冻结方法，左端输入原题，右端重新接收保留金标的候选池。每题分别删首个、末个、哈希随机一个、哈希随机约 40% 的错项（40% 以完整池大小为基数），四个条件等权。伤害率分母为各方法原先答对的题。共同答对列固定为两种方法原先都答对的题。

| 任务 | 模型 | 条件伤害率 %（单次→增强） | 伤害率差百分点 [95% 区间] | 条件纠错率 %（单次→增强） | 共同答对上的伤害事件 / 机会 |
| --- | --- | --- | --- | --- | --- |
| CommonsenseQA | 原生 KEV | 2.1 → 0.0 | -2.1 [-4.6, +0.0] | 10.4 → 25.0 | 3 → 0 / 132 |
| AQuA-RAT | 原生 KEV | 9.6 → 2.9 | -6.7 [-16.3, +0.3] | 26.1 → 22.7 | 6 → 2 / 96 |
| Who&When | 原生 KEV | 0.0 → 8.3 | +8.3 [+0.0, +18.8] | 1.8 → 0.0 | 0 → 0 / 8 |
| CommonsenseQA | 树形 KEV | 0.0 → 0.0 | +0.0 [+0.0, +0.0] | 17.3 → 17.3 | 0 → 0 / 140 |
| AQuA-RAT | 树形 KEV | 0.0 → 3.7 | +3.7 [+0.9, +7.1] | 13.1 → 22.6 | 0 → 2 / 88 |
| Who&When | 树形 KEV | 0.0 → 0.0 | +0.0 [+0.0, +0.0] | 3.3 → 6.7 | 0 → 0 / 4 |
| CommonsenseQA | Amit CI | 0.0 → 12.5 | +12.5 [+5.0, +21.4] | 10.0 → 14.8 | 0 → 13 / 104 |
| AQuA-RAT | Amit CI | 0.0 → 26.5 | +26.5 [+11.7, +43.3] | 14.4 → 21.8 | 0 → 7 / 40 |
| Who&When | Amit CI | 0.0 → 0.0 | +0.0 [+0.0, +0.0] | 1.9 → 1.9 | 0 → 0 / 12 |

[各删法、删除数、原赢家保留情况及逆序一致率](../results/choice_response_20261201/analysis/external.csv) · [按题配对的稳健性差值](../results/choice_response_20261201/analysis/external_paired.csv)。同题的多个变体使用同一组重采样权重，零事件的退化区间不能界定真实风险。

原生 KEV 在两项普通选择题上的外部伤害事件减少。CommonsenseQA 也增加了删项后的纠错，但其完整池准确率下降。AQuA-RAT 的伤害率差区间跨越零，纠错事件从 23 减至 20。Who&When 在 16 条轨迹上多出一次伤害。三项结果支持分别衡量完整池准确率和外部删项稳健性。

AQuA-RAT 开发集第 206 题删掉 A 后，单次推理由正确的 D 改选 E，B3 仍选 D。首删和随机单删在这道题上生成了相同菜单。Who&When 的 ww-algorithm_generated-0102 中，组合均值在完整池把 s0006 纠正为标注的 s0002，外层删掉四个错误步骤后又选回 s0006。

## 推理预算与泛化

普通选择题均有五个选项。原题读出用一次菜单，完整重排取原序、逆序和循环位移共六种，每项各删一次。全重排对照追加不同的完整排列直到与混合方法的菜单数相同。较大的 Who&When 菜单用两组互补子集覆盖所有候选。

| 原生 KEV | 方法 | 答对数 | R / H | 均菜单数 | 均前向次数 | 均处理 token | 均秒数 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| CommonsenseQA | 原题 | 36/48 | 0 / 0 | 1.0 | 2.0 | 57 | 0.15 |
| CommonsenseQA | 重排均值 | 35/48 | 1 / 2 | 6.0 | 12.0 | 344 | 0.93 |
| CommonsenseQA | 屏蔽均值 | 34/48 | 1 / 3 | 5.0 | 10.0 | 287 | 0.77 |
| CommonsenseQA | 真实子菜单均值 | 33/48 | 0 / 3 | 5.0 | 10.0 | 258 | 0.77 |
| CommonsenseQA | 重排与子菜单均值 | 35/48 | 1 / 2 | 11.0 | 22.0 | 603 | 1.70 |
| CommonsenseQA | 全预算重排 | 33/48 | 0 / 3 | 11.0 | 22.0 | 631 | 1.70 |
| CommonsenseQA | selected_real | 33/48 | 0 / 3 | 5.0 | 10.0 | 258 | 0.77 |
| AQuA-RAT | 原题 | 26/48 | 0 / 0 | 1.0 | 2.0 | 106 | 0.16 |
| AQuA-RAT | 重排均值 | 26/48 | 3 / 3 | 6.0 | 12.0 | 636 | 0.95 |
| AQuA-RAT | 屏蔽均值 | 26/48 | 2 / 2 | 5.0 | 10.0 | 530 | 0.79 |
| AQuA-RAT | 真实子菜单均值 | 27/48 | 3 / 2 | 5.0 | 10.0 | 488 | 0.80 |
| AQuA-RAT | 重排与子菜单均值 | 25/48 | 2 / 3 | 11.0 | 22.0 | 1,124 | 1.75 |
| AQuA-RAT | 全预算重排 | 26/48 | 3 / 3 | 11.0 | 22.0 | 1,166 | 1.75 |
| AQuA-RAT | selected_real | 26/48 | 2 / 2 | 11.0 | 22.0 | 1,124 | 1.75 |
| Who&When | 原题 | 2/16 | 0 / 0 | 1.0 | 2.0 | 3,075 | 1.94 |
| Who&When | 重排均值 | 3/16 | 1 / 0 | 4.1 | 8.1 | 12,418 | 7.86 |
| Who&When | 屏蔽均值 | 2/16 | 1 / 1 | 4.0 | 8.0 | 12,301 | 7.78 |
| Who&When | 真实子菜单均值 | 2/16 | 0 / 0 | 4.0 | 8.0 | 11,834 | 7.47 |
| Who&When | 重排与子菜单均值 | 3/16 | 1 / 0 | 8.1 | 16.1 | 24,251 | 15.32 |
| Who&When | 全预算重排 | 3/16 | 1 / 0 | 8.1 | 16.1 | 24,719 | 15.63 |
| Who&When | selected_real | 3/16 | 1 / 0 | 8.1 | 16.1 | 24,251 | 15.32 |

![原生 KEV 在三项任务上的准确率与每题菜单请求数](../results/choice_response_20261201/accuracy_cost.png)

[全部预算档位](../results/choice_response_20261201/analysis/budgets.csv) · [按候选数、长度及原始分差分层](../results/choice_response_20261201/analysis/strata.csv) · [跨普通选择任务直接迁移](../results/choice_response_20261201/analysis/transfer.csv) · [Who&When 按来源五折的折外结果](../results/choice_response_20261201/analysis/cv.csv)

原生 KEV 的跨任务结果直接沿用来源任务的标准化和权重。Who&When 的补充结果每折按完整来源组留出八题，其余 32 题用于拟合。区间以已产生的折外预测为条件。

| 迁移方向或评估 | 方法 | 题数 | 原题→评分器答对数 | R / H | 净差百分点 [95% 区间] |
| --- | --- | --- | --- | --- | --- |
| CommonsenseQA → AQuA-RAT | B2 | 48 | 26 → 26 | 2 / 2 | +0.0 [-8.3, +8.3] |
| CommonsenseQA → AQuA-RAT | B3 | 48 | 26 → 26 | 1 / 1 | +0.0 [-6.2, +6.2] |
| CommonsenseQA → AQuA-RAT | B4 | 48 | 26 → 22 | 2 / 6 | -8.3 [-20.8, +2.1] |
| AQuA-RAT → CommonsenseQA | B2 | 48 | 36 → 34 | 0 / 2 | -4.2 [-10.4, +0.0] |
| AQuA-RAT → CommonsenseQA | B3 | 48 | 36 → 34 | 0 / 2 | -4.2 [-10.4, +0.0] |
| AQuA-RAT → CommonsenseQA | B4 | 48 | 36 → 34 | 0 / 2 | -4.2 [-10.4, +0.0] |
| Who&When 五折折外 | B2 | 40 | 8 → 1 | 0 / 7 | -17.5 [-30.0, -7.5] |
| Who&When 五折折外 | B3 | 40 | 8 → 3 | 3 / 8 | -12.5 [-30.0, +2.5] |
| Who&When 五折折外 | B4 | 40 | 8 → 4 | 3 / 7 | -10.0 [-25.0, +5.0] |

## 逐题复核示例

每项任务、每种转移各取记录顺序中的首例。表中保留原题语言和官方答案。

| 任务 | 转移 | 题号 | 题干 | 原答案 | 增强答案 | 官方答案 |
| --- | --- | --- | --- | --- | --- | --- |
| CommonsenseQA | 伤害 | 46bc1a50eeead10509a43a048e01194e | Where would you find a single shower curtain being used? | A（bathtub） | D（shower stall） | A（bathtub） |
| CommonsenseQA | 持续选错 | 13fc28f53423a9b3a656c9431df1b3b5 | What is the thing that is agitated in your head when kissing? | A（sexual stimulation） | A（sexual stimulation） | E（happiness） |
| AQuA-RAT | 纠错 | 148 | The total weight of a tin and the cookies it contains is 2 pounds. After 3/4 of the cookies are eaten, the tin and the remaining cookies weigh 0.8 pounds. What is the weight of the empty tin in pounds? | B（0.6） | C（0.4） | C（0.4） |
| AQuA-RAT | 伤害 | 204 | Of a certain high school graduating class, 25 percent of the students continued their formal education, and 50 percent of those who continued their formal education went to four-year colleges. If 100 students in the class went to four-year colleges, how many students were in the graduating class? | C（240） | A（500） | C（240） |
| AQuA-RAT | 持续选错 | 1 | Three birds are flying at a fast rate of 900 kilometers per hour. What is their speed in miles per minute? [1km = 0.6 miles] | E（10） | E（10） | A（32400） |

事后核算上表两道数学题发现，官方标注均与题干算术冲突。第 1 题是 900 × 0.6 ÷ 60 = 9 英里/分钟，第 204 题是 100 ÷ (0.25 × 0.5) = 800 人，两题选项均不含算出的答案。保留官方主表，单独剔除这两题后，原生 KEV 单次答对 25/46，B2 屏蔽为 27/46，验证选定的 B3 为 26/46，同查询数重排为 26/46。这是对所列案例的事后检查，其余题未做全面人工重标。

## 真实重跑与单纯屏蔽的差距

正式批次共 27 次独立重复输入，最大的原始 logit 差为 0。下表取各题原始完整池的内部删项，逐个子菜单计算幸存候选中最大的绝对 log 概率残差。翻转比较同一子菜单上 M 和 D 的赢家。

| 数据集 | 模型 | 题数（全划分） | 匹配菜单 | 残差中位数 | 残差 P95 | 赢家翻转数 |
| --- | --- | --- | --- | --- | --- | --- |
| AQuA-RAT | Amit CI | 116 | 580 | 0.0746 | 0.212 | 9 |
| AQuA-RAT | 原生 KEV | 116 | 580 | 1.36 | 4.46 | 124 |
| AQuA-RAT | 树形 KEV | 116 | 580 | 0.00764 | 0.0924 | 0 |
| CommonsenseQA | Amit CI | 116 | 580 | 0.095 | 0.223 | 10 |
| CommonsenseQA | 原生 KEV | 116 | 580 | 1.03 | 2.85 | 45 |
| CommonsenseQA | 树形 KEV | 116 | 580 | 0.0388 | 0.14 | 0 |
| Who&When | Amit CI | 40 | 167 | 0.0968 | 0.186 | 2 |
| Who&When | 原生 KEV | 40 | 167 | 0.607 | 1.35 | 31 |
| Who&When | 树形 KEV | 40 | 167 | 0.00817 | 0.0374 | 0 |

Amit CI 的完整排列及匹配删项合计触发 124 对超出重复噪声的 BF16 赢家翻转。冻结抽样选中 46 对，FP32 完整复跑 46 对，其中仍翻转 0 对。[精度复核清单](../results/choice_response_20261201/precision/ci_fp32_manifest.json) · [逐对 FP32 分数](../results/choice_response_20261201/precision/ci_fp32_pairs.jsonl)

## 数据、诊断和复现

三种模型的正式采集合计执行 32,325 次菜单推理，含相同输入重复试验。每种模型有 781 个不同的有序输入池。等价的外层菜单合并计算，部署成本单独记到相应方法。所有登记题目及适用条件都有完整结果。备用设备在预检时禁止计算，一次树形分片启动时显存不足，均已换卡完成。最终缺失题数为零。Who&When 有一个外层菜单仅剩两个候选，按冻结规则只跑完整排列，缺少子菜单观察的方法使用预定回退。[运行和完整性校验](../results/choice_response_20261201/run_digests.json) · [训练／验证冻结的读出器](../results/choice_response_20261201/fit/frozen.json)

CommonsenseQA 与 AQuA-RAT 使用项目过去未评测的官方开发集题目，每项 48 题训练、20 题验证、48 题测试。排除了分别 200、100 道已评测题。AQuA-RAT 另排除 24 道显式跨选项引用、10 道裸 None 选项以及一道选项缺失或重复的题。

Who&When 使用完整输入不超过 8,192 token 的历史队列，选择 40 个不同官方来源任务，每组一条轨迹，按长度分层分为 16/8/16。40 条中有 4 条的官方责任 agent 与标注步骤执行者不同。主表给步骤准确率，另外保留官方角色、步骤和联合命中。五折补充也使用同一历史题库。[角色、步骤和联合评分](../results/choice_response_20261201/analysis/official_who.csv)

三模型固定 BF16 主干、FP32 打分头、温度 1、关闭 TF32，每批一个菜单，原题模板保留稳定选项键。真实删除仅改变菜单。Who&When 的完整轨迹逐字固定。回归读出器按题等权优化带 L2=0.1 的列表式交叉熵。验证集同分时先选查询少的，再按预先登记顺序取第一个。每种方法的推理开销按自身使用的菜单计费。树形模型的分支预填充仅在当前输入池内共用。

范围限于固定探针、简单集成和共享线性读出。未执行第四个模型家族、自适应探针、非线性读出或改答案阈值消融。本轮同预算基线使用全菜单重排均值。小样本的零伤害和配对区间均应随原题数一起解读。

[数据及版本](../results/choice_response_20261201/data_manifest.json) · [探针清单](../results/choice_response_20261201/probe_manifest.jsonl) · [原始逐候选 logits](../results/choice_response_20261201/responses.jsonl) · [每个探针的赢家和匹配屏蔽分数](../results/choice_response_20261201/probe_predictions.jsonl) · [候选特征](../results/choice_response_20261201/analysis/features.jsonl) · [逐题最终预测与分数](../results/choice_response_20261201/analysis/predictions.jsonl)

[曝光、位置和两两共现偏差](../results/choice_response_20261201/analysis/diagnostics.csv) · [训练题按原始排名的特征诊断](../results/choice_response_20261201/analysis/training_signals.csv) · [训练题内特征相关性](../results/choice_response_20261201/analysis/feature_redundancy.csv) · [纠错、伤害及稳定错误案例](../results/choice_response_20261201/analysis/cases.csv) · [完全相同输入重跑](../results/choice_response_20261201/precision/exact_repeats.csv) · [匹配删项与排列的数值诊断](../results/choice_response_20261201/precision/numerical_summary.csv)

![三个模型在匹配子菜单上的真实删除与屏蔽偏差](../results/choice_response_20261201/matched_residuals.png)

从仓库根目录依次执行以下命令。推理命令使用 Linux、CUDA、已登记的检查点和项目的模型运行环境。每个模型可按 --index 与 --shards 分片。实际每个分片使用的设备、依赖哈希和权重版本记录在 parts/*.model.json 中。

~~~bash
python scripts/choice_response_data.py
python scripts/choice_response_collect.py prepare
for m in native tree ci; do
  python scripts/choice_response_collect.py collect --smoke --model $m --gpu 0
  python scripts/choice_response_collect.py collect --model $m --gpu 0
done
python scripts/choice_response_finish.py
p=results/choice_response_20261201
python scripts/choice_response_precision.py diagnose --responses $p/parts/ci_0_1.jsonl --out $p/ci_audit
python scripts/choice_response_precision.py replay --inputs $p/inputs.jsonl --flips $p/ci_audit/ci_flips.jsonl --out $p/precision --gpu 0
python scripts/choice_response_report.py
~~~
