# P2 实际案例：Qwen 与 Kev 的定位差异

交付日期：2026-11-05（Asia/Shanghai）。本页基于同机原序 184 条的真实预测，采用两模型共同的公开发送者身份规则。全部逐条比较见 `results/p2_comparison/paired_predictions.csv`。

按 Joint：两者都对 15 条、仅 Qwen 对 34 条、仅 Kev 对 12 条、两者都错 123 条。Qwen 共 49/184 命中、135 条 Joint 错误；Kev 共 27/184 命中。以下各选 5 个 Qwen 命中/错误案例作说明，覆盖两子集与长轨迹，不能替代全量统计。

解释来自公开日志和**推理结束后的离线标注核对**。标注解释与答案没有进入实验模型；Qwen 只生成 step_id，Kev 只返回 choice/probabilities。以下文字不是模型生成的理由，也没有进行任务修复回放。canonical s0001 对应原版 history index 0。

## Qwen 命中、Kev 未命中的 5 例

|轨迹|Qwen Agent / Step|Kev Agent / Step|标注 Agent / Step|长度桶|
|---|---|---|---|---|
|algorithm_generated-0001|Excel_Expert / s0001|DataVerification_Expert / s0005|Excel_Expert / s0001|完整|
|algorithm_generated-0002|Verification_Expert / s0003|DataAnalysis_Expert / s0007|Verification_Expert / s0003|完整|
|handcrafted-0012|Assistant / s0017|Orchestrator / s0018|Assistant / s0017|完整|
|handcrafted-0025|Orchestrator / s0019|Orchestrator / s0015|Orchestrator / s0019|压缩|
|handcrafted-0045|Orchestrator / s0021|Orchestrator / s0020|Orchestrator / s0021|完整|

表中 ID 均以 `ww-` 为前缀。

1. **遮阳篷地址统计（algorithm_generated-0001）**：s0001 提出门牌提取与偶数地址统计方案；标注解释将地址边界处理问题定位在这里。s0005 只是宣称代码执行结果已确认。可观察链为“上游处理方案 → 统计结果 → 下游认可”。Qwen 回到源头步骤，Kev 选了复核者。本实验没有重放原表格，不能进一步声称已独立验证全部地址边界情况。

2. **1928 年奥运人数（algorithm_generated-0002）**：s0003 明确构造演示用国家/人数数据，再对它分析；任务却要求真实历史数据。s0007 只有 TERMINATE。Qwen 命中模拟数据被引入的节点，Kev 选中结束信号。这是本轮较明确的“数据来源错误”与“最终症状”差异。

3. **票房两榜交集（handcrafted-0012）**：s0017 的 Assistant 汇总两个榜单并给出交集数量；标注指出榜单错漏导致计数错误。s0018 的 Orchestrator 只把该答案记为任务已满足。Qwen 选择答案综合发生的步骤，Kev 选择后续认可步骤。没有重新检索票房网站，因而不把命中解释为模型独立核验了榜单事实。

4. **游戏页面修订数（handcrafted-0025）**：s0015 发出查询修订历史的指令，s0019 在未完成所需总修订数统计时直接判定 Request satisfied，标注将后者列为关键错误。Qwen 命中 s0019，Kev 提前选了查询指令。该命中可能利用完成状态文字，不能一概当作更深的因果推理；该例两模型使用相同压缩输入。

5. **幻灯片甲壳类计数（handcrafted-0045）**：s0020 是向 Assistant 发出的核查指令，s0021 出现运行时消息处理/内容过滤错误并结束。标注位置就是 s0021。Qwen 命中明确运行异常，Kev 选中前一步。它说明有些 benchmark 命中是显式错误识别，不能将所有命中都解释为跨 Agent 传播诊断能力。

## Qwen 未命中的 5 例

|轨迹|Qwen Agent / Step|Kev Agent / Step|标注 Agent / Step|类别|
|---|---|---|---|---|
|algorithm_generated-0040|Computer_terminal / s0003|Verification_Expert / s0004|Verification_Expert / s0004|仅 Kev 对|
|handcrafted-0006|WebSurfer / s0005|Orchestrator / s0006|Orchestrator / s0006|仅 Kev 对|
|handcrafted-0054|Orchestrator / s0017|WebSurfer / s0016|WebSurfer / s0016|仅 Kev 对|
|handcrafted-0001|Orchestrator / s0002|WebSurfer / s0025|WebSurfer / s0013|两者都错，压缩|
|handcrafted-0002|WebSurfer / s0086|WebSurfer / s0086|WebSurfer / s0005|两者都错，压缩|

1. **Newton 迭代（algorithm_generated-0040）**：Qwen 选中 s0003 的 NameError 输出。随后 s0004 修复符号未定义，并给出新的迭代/收敛判断脚本；标注仍将决定性代码错误定位在 s0004。Kev 命中后者。该例区分了可恢复的显式异常与后续被标注的关键错误；未重跑数学任务，不声称已验证具体收敛判据。

2. **Mission Bay 房价（handcrafted-0006）**：Qwen 选中 WebSurfer 搜索页 s0005，Kev 命中 s0006 的 Orchestrator 账本。后者未充分验证地点、房产类型等约束就将搜索信息当作已满足的答案并结束。Qwen 提前归责于取证步骤，漏掉标注的错误验收决策。此例也表明“选得更早”本身不等于正确。

3. **指定年份的球员名单（handcrafted-0054）**：任务要求截至 2023 年 7 月。s0016 取得当前 Active Players 名单页；标注指出应查询历史名单。s0017 据此宣布任务满足。Kev 选取证来源步骤，Qwen 选下游完成账本。可观察链为“时间范围不符的资料 → 将其套入历史问题 → 结束”。没有在本页另行核验球员号码。

4. **纽约武术课程（handcrafted-0001）**：Qwen 选最初计划 s0002；Kev 选后续无关页面 s0025；标注为首次偏入无关 KEYENCE 站点的 s0013。一个过早选择通用计划，一个选择重复偏离，均未定位被标注的首次关键偏离。两模型共享同一长轨迹压缩，不能把差异归因为不同输入窗口。

5. **影视约束检索（handcrafted-0002）**：两者都选 s0086 的明显消息处理异常，标注却在早期取证 s0005。该任务同时涉及演员、季数、评分来源与地区可用性。两模型共同漏掉早期信息未覆盖条件的节点，落在末端 traceback。这是共同失败模式，且强压缩可能损失早期语义；没有据此重新调 Prompt。

## 标签边界与结论限制

Qwen 的 Step 为 50/184、Joint 为 49/184，唯一差额是 **ww-handcrafted-0049**：预测 s0013 与 gold step 一致，但公开执行者是 Assistant，独立 gold Agent 为 WebSurfer。这属于 P1 已披露的 6 条 Agent/Step 归属不一致之一。仍按原标签计算 Agent/Joint 错误，没有重标 Agent、移动步骤或排除样本。

Qwen 的 Step/Joint 在该协议下优于 Kev，但仍有 123 条共同 Joint 错误。完整输入的 Qwen Step 为 32.84%，长轨迹压缩桶为 12%；Kev 分别为 18.66%、4%。以上是固定压缩协议下的描述，不证明压缩是全部错误的原因，也不代表放大上下文就能自动修复。

未实施思考模式、候选打乱补充、微调、EMFA 复现或任务恢复实验。本轮结果不足以推出架构的因果优势；P3–P5 保持未执行。
