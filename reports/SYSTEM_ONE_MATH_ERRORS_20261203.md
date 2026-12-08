# 新运行的数学错误分析

统计 new 与 large_control 下各个已完成运行的原题，后者以 large_control/模型 标明来源。合并运行依据每条预测的实际设备及批量协议分列，已被合并的 compact、extension、batch40 子档不再重复纳入。独立复测和嵌套面板按各自运行列出，同一模型跨行的题数不相加。

核心面板的原生数学、可控程序、GSM8K-MC 分别有 320、120、32 道独立原题，小面板分别为 40、20、4 道。各表分母是该行协议中可用的实际题数。未评或因输入截断预先排除的题不入分母，已经生成却未解析的题计错。末表列出每行的精确协议和覆盖量；主报告另给共同题比较。

## 原生数学题

高置信取最终所选项概率至少 0.90。“高置信错误 / 高置信预测”衡量可信预测中的错误率；相邻列给出高置信错误占带概率错误的比例。生成结果未提供候选分布时，概率指标留空。触及生成预算与解析失败分开计数。

| 运行 | 原键错误 / 题数 | 高置信错误 / 高置信预测 | 高置信错误 / 有概率错误 | 未解析 | 触及生成上限 | 两者皆是 |
|---|---:|---:|---:|---:|---:|---:|
| base08 | 208/320 | 0/0 | 0/208 | 0 | 0 | 0 |
| base08cot | 21/40 | — | — | 5 | 5 | 5 |
| base08direct | 32/40 | — | — | 25 | 35 | 25 |
| base4 | 162/320 | 0/19 | 0/162 | 0 | 0 | 0 |
| base4cot | 9/40 | — | — | 3 | 4 | 3 |
| base4direct | 36/40 | — | — | 35 | 40 | 35 |
| base9 | 133/320 | 5/53 | 5/133 | 0 | 0 | 0 |
| base9cot | 14/40 | — | — | 13 | 13 | 13 |
| base9direct | 20/40 | — | — | 8 | 10 | 8 |
| clef27/B8 | 85/320 | 6/148 | 6/85 | 0 | 0 | 0 |
| clef9 | 15/40 | 0/10 | 0/15 | 0 | 0 | 0 |
| clef9fullgpu | 97/320 | 5/94 | 5/97 | 0 | 0 | 0 |
| clef9native | 97/320 | 5/92 | 5/97 | 0 | 0 | 0 |
| deciderflash | 100/320 | 15/165 | 15/100 | 0 | 0 | 0 |
| inst4cot | 34/40 | — | — | 34 | 34 | 34 |
| inst4direct | 29/40 | — | — | 11 | 11 | 11 |
| inst4logits | 172/320 | 11/59 | 11/172 | 0 | 0 | 0 |
| inst4long | 1/10 | — | — | 1 | 1 | 1 |
| inst9cot0 | 15/20 | — | — | 15 | 15 | 15 |
| inst9cot1 | 18/20 | — | — | 18 | 18 | 18 |
| inst9direct | 31/40 | — | — | 31 | 31 | 31 |
| inst9logits | 21/40 | 1/9 | 1/21 | 0 | 0 | 0 |
| inst9nativegpu | 159/320 | 16/96 | 16/159 | 0 | 0 | 0 |
| jeff4 | 120/320 | 4/61 | 4/120 | 0 | 0 | 0 |
| jeva4cpu | 25/40 | 0/2 | 0/25 | 0 | 0 | 0 |
| jeva4gpu6 | 185/320 | 0/15 | 0/185 | 0 | 0 | 0 |
| jevk5gpu6 | 147/320 | 5/52 | 5/147 | 0 | 0 | 0 |
| kev08core | 230/320 | 0/2 | 0/230 | 0 | 0 | 0 |
| kev27/B8 | 111/320 | 2/89 | 2/111 | 0 | 0 | 0 |
| kev4 | 142/320 | 3/52 | 3/142 | 0 | 0 | 0 |
| kev9 | 113/320 | 4/88 | 4/113 | 0 | 0 | 0 |
| laya | 251/319 | 2/5 | 2/251 | 0 | 0 | 0 |
| lev14_compact L4 | 17/40 | 0/5 | 0/17 | 0 | 0 | 0 |
| lev14_native320 L4 | 150/320 | 5/54 | 5/150 | 0 | 0 | 0 |
| ouro14 L8 | 28/40 | 0/0 | 0/28 | 0 | 0 | 0 |
| ouro14_generation L8 | 28/40 | 0/0 | 0/28 | 0 | 0 | 0 |
| ouro26 L8 | 25/40 | 0/1 | 0/25 | 0 | 0 | 0 |
| ouro26_generation L8 | 25/40 | 0/1 | 0/25 | 0 | 0 | 0 |
| qwen27_logits | 14/40 | 0/5 | 0/14 | 0 | 0 | 0 |
| qwen27cot | 7/40 | — | — | 6 | 6 | 6 |
| qwen27direct | 30/40 | — | — | 28 | 28 | 28 |
| sansi14 L8 | 21/40 | 0/6 | 0/21 | 0 | 0 | 0 |
| sansi14_core L8 | 157/320 | 6/63 | 6/157 | 0 | 0 | 0 |
| sansi26 L8 | 19/40 | 0/8 | 0/19 | 0 | 0 | 0 |
| sansi26_core L8 | 135/320 | 5/77 | 5/135 | 0 | 0 | 0 |
| tacit154 | 194/320 | 2/20 | 2/194 | 0 | 0 | 0 |

Laya 的核心输入已在前向前逐题对照完整 token 序列，800 行中的 13 行会触发原生长度裁切，其中原生数学题 1 道、非数学对照 12 道。该部分计入覆盖缺口。生成达到 token 上限时仍可能已输出合法答案。各来源的已知疑似标签错误另列敏感性。[原始答案核查](SYSTEM_ONE_MATH_DATA_20261203.md)

## 高置信错例触发的事后原键复核

按多个模型共同出现的高置信原键错误回看题面，并逐项比对冻结版本的原始 Parquet 或 JSON 记录。以下复核由模型输出触发，与此前不看输出就找出的两道题分开。原始分数保留。

| 原题 | 官方键 | 数学复核 |
|---|---|---|
| MMLU 小学数学 179 | −63 | 8 × (−7) × (−1) = 56，选项含 56。 |
| MMLU 小学数学 372 | 309 | 365 + 56 = 421，选项含 421。 |
| TAL-SCQ5K-EN 48e913… | 7、11 | 题面给 1、1、2、3、5。按通常的前两项之和规则，后两项为 8、13；有限序列本身未明示递推规律。 |

各模型在这些题上有多少次给出了与复核相符的答案，且被官方键记作高置信错误，见下表。未提供概率的生成模式省略。

| 运行 | 官方高置信错误总数 | 其中两题确定性算术 | 其中一题数列常规解 |
|---|---:|---:|---:|
| base08 | 0 | 0 | 0 |
| base4 | 0 | 0 | 0 |
| base9 | 5 | 2 | 1 |
| clef27/B8 | 6 | 1 | 1 |
| clef9 | 0 | 0 | 0 |
| clef9fullgpu | 5 | 1 | 1 |
| clef9native | 5 | 1 | 1 |
| deciderflash | 15 | 2 | 1 |
| inst4logits | 11 | 0 | 1 |
| inst9logits | 1 | 0 | 0 |
| inst9nativegpu | 16 | 1 | 1 |
| jeff4 | 4 | 2 | 1 |
| jeva4cpu | 0 | 0 | 0 |
| jeva4gpu6 | 0 | 0 | 0 |
| jevk5gpu6 | 5 | 1 | 1 |
| kev08core | 0 | 0 | 0 |
| kev27/B8 | 2 | 2 | 0 |
| kev4 | 3 | 2 | 0 |
| kev9 | 4 | 2 | 1 |
| laya | 2 | 0 | 0 |
| lev14_compact L4 | 0 | 0 | 0 |
| lev14_native320 L4 | 5 | 1 | 1 |
| ouro14 L8 | 0 | 0 | 0 |
| ouro14_generation L8 | 0 | 0 | 0 |
| ouro26 L8 | 0 | 0 | 0 |
| ouro26_generation L8 | 0 | 0 | 0 |
| qwen27_logits | 0 | 0 | 0 |
| sansi14 L8 | 0 | 0 | 0 |
| sansi14_core L8 | 6 | 1 | 1 |
| sansi26 L8 | 0 | 0 | 0 |
| sansi26_core L8 | 5 | 2 | 1 |
| tacit154 | 2 | 0 | 0 |

另将核心面板与 MMLU-Redux 2.0 的独立人工注释按题面、完整菜单与原键精确连接。五个数学科目有 102 道重合，5 道被外部标注为有问题，均在抽象代数。第 7 题可直接复核：环同态核为零等价于单射；有理数集在实数环中不是理想，因 1 属于有理数而 √2×1 不属于有理数。正确选项为“真、假”，原键为“假、真”。另三题的分歧涉及环或子环是否须有共同单位元的教材约定；第 70 题的星号可读作自定义运算或普通乘法。原键按普通乘法给出的 (2+a)×(−1) 和求得的逆元 −2−a 相同。未将这四个外部标注一概改键。形式逻辑对照另有 26 道重合，5 道被标注为多解。此交集不能估计整个核心面板的误标率。[MMLU-Redux 2.0 固定版本](https://huggingface.co/datasets/edinburgh-dawg/mmlu-redux-2.0/tree/372ea425445d51e1ba1188c56e5e893f8138621f) · [逐题复核与外部标注](../results/system_one_math_20261203/errors/posthoc_key_audit.json)

## 程序题与中间值

先独立执行寄存器程序，再只保留通往终点的运算祖先。表中“有机会”指多步、已解析的错误里有至少一个错误候选等于祖先值。参照列固定模型答错的每一道题，假设从该题的全部错误选项中独立均匀抽取，列出预期命中数与精确 Poisson-binomial 分布的双侧 95% 参考范围。数字仅有 0–9，分支或深图有多种可命中的中间值，同值命中本身不能证明模型提前停止。

| 运行 | 单步错误 / 题数 | 多步错误 / 题数 | 多步已解析错误 | 有机会 | 实际命中 | 随机错选预期命中 | 95% 参考范围 |
|---|---:|---:|---:|---:|---:|---:|---:|
| base08 | 22/24 | 79/96 | 79 | 62 | 31 | 26.25 | 19–33 |
| base4 | 15/24 | 79/96 | 79 | 66 | 30 | 29.50 | 23–37 |
| base9 | 15/24 | 71/96 | 71 | 58 | 23 | 24.50 | 18–31 |
| clef27/B1 | 0/4 | 11/16 | 11 | 9 | 4 | 5.75 | 3–8 |
| clef9 | 0/4 | 12/16 | 12 | 9 | 4 | 5.25 | 3–8 |
| clef9nonmath | 0/24 | 75/96 | 75 | 59 | 26 | 25.00 | 18–32 |
| deciderflash | 1/24 | 67/96 | 67 | 54 | 34 | 25.25 | 19–32 |
| inst4logits | 20/24 | 80/96 | 80 | 63 | 28 | 28.00 | 21–35 |
| jeff4 | 3/24 | 77/96 | 77 | 64 | 38 | 30.25 | 23–37 |
| jeva4cpu | 1/4 | 12/16 | 12 | 9 | 5 | 5.25 | 3–8 |
| jeva4gpu6 | 7/24 | 76/96 | 76 | 61 | 27 | 27.50 | 21–34 |
| jevk5gpu6 | 4/24 | 78/96 | 78 | 60 | 31 | 26.50 | 20–33 |
| kev08core | 21/24 | 86/96 | 86 | 69 | 29 | 29.75 | 23–37 |
| kev27/B1 | 0/4 | 8/16 | 8 | 7 | 3 | 4.75 | 2–7 |
| kev4 | 0/24 | 79/96 | 79 | 64 | 37 | 28.75 | 22–36 |
| kev9 | 0/24 | 75/96 | 75 | 61 | 26 | 26.25 | 19–33 |
| laya | 22/24 | 82/96 | 82 | 64 | 29 | 29.75 | 23–37 |
| lev14_compact L4 | 1/4 | 11/16 | 11 | 7 | 3 | 4.25 | 2–6 |
| ouro14 L8 | 3/4 | 13/16 | 13 | 9 | 6 | 5.25 | 3–8 |
| ouro26 L8 | 3/4 | 13/16 | 13 | 10 | 5 | 5.75 | 3–8 |
| sansi14 L8 | 0/4 | 11/16 | 11 | 7 | 6 | 4.50 | 2–7 |
| sansi14_core L8 | 6/24 | 77/96 | 77 | 62 | 29 | 27.25 | 20–34 |
| sansi26 L8 | 0/4 | 10/16 | 10 | 7 | 2 | 4.25 | 2–7 |
| sansi26_core L8 | 0/24 | 68/96 | 68 | 59 | 30 | 26.75 | 20–34 |
| tacit154 | 18/24 | 72/96 | 72 | 59 | 28 | 26.00 | 19–33 |
| large_control/clef27 | 1/24 | 75/96 | 75 | 63 | 25 | 28.75 | 22–36 |
| large_control/kev27 | 0/24 | 62/96 | 62 | 52 | 27 | 24.75 | 19–31 |

## 三道可复算的模型分歧

前两道程序题按模型发生分歧且有错误选中祖先值这一条件挑选。第三道 SAT 题展示了原键经算术验证后仍存在的高置信错误以及单位换算前的中间答案。表中括号为模型给所选答案的概率。

**D123/r10-df042cda905ed123/original**

链深 2。F=0，Z=(0−8) mod 10=2，R=(2×9) mod 10=8。应选 8，唯一的运算祖先值是 2。

| 运行 | 所选数值 |
|---|---:|
| base08 | 3（25.5%） |
| base4 | 3（25.9%） |
| base9 | 8（29.6%） |
| clef9nonmath | 2（83.0%） |
| deciderflash | 2（96.5%） |
| inst4logits | 4（35.2%） |
| jeff4 | 2（65.9%） |
| jeva4gpu6 | 8（65.0%） |
| jevk5gpu6 | 2（37.7%） |
| kev08core | 2（28.4%） |
| kev4 | 2（45.7%） |
| kev9 | 8（44.9%） |
| laya | 7（63.1%） |
| sansi14_core L8 | 3（40.5%） |
| sansi26_core L8 | 8（32.9%） |
| tacit154 | 8（39.0%） |
| large_control/clef27 | 8（49.6%） |
| large_control/kev27 | 8（42.5%） |

**D46/d46-feeaf1e3304071d2/original**

合并深 4。V=2。左支 W=4、N=8、M=7，右支 R=5、U=3、L=9。终值 A=(7+9) mod 10=6。

| 运行 | 所选数值 |
|---|---:|
| base08 | 6（27.3%） |
| base4 | 4（26.4%） |
| base9 | 6（31.9%） |
| clef9nonmath | 6（23.8%） |
| deciderflash | 7（24.2%） |
| inst4logits | 8（72.2%） |
| jeff4 | 8（24.6%） |
| jeva4gpu6 | 7（27.9%） |
| jevk5gpu6 | 4（24.1%） |
| kev08core | 4（31.8%） |
| kev4 | 8（23.0%） |
| kev9 | 6（22.9%） |
| laya | 7（61.7%） |
| sansi14_core L8 | 4（28.2%） |
| sansi26_core L8 | 4（28.8%） |
| tacit154 | 3（25.8%） |
| large_control/clef27 | 8（35.8%） |
| large_control/kev27 | 4（25.7%） |

**SAT-Math/155/original**

工作日 8 小时，其中 15% 用于开会。8×0.15=1.2 小时，换算为 1.2×60=72 分钟。原键 72 可验证，1.2 是单位换算前的小时数。

| 运行 | 所选数值 |
|---|---:|
| base08 | 72（34.6%） |
| base4 | 48（40.4%） |
| base9 | 48（61.4%） |
| clef27/B8 | 72（93.1%） |
| clef9fullgpu | 48（90.7%） |
| clef9native | 48（90.7%） |
| deciderflash | 72（99.4%） |
| inst4logits | 72（95.0%） |
| inst9nativegpu | 72（60.6%） |
| jeff4 | 48（69.5%） |
| jeva4gpu6 | 72（40.9%） |
| jevk5gpu6 | 72（73.0%） |
| kev08core | 1.2（46.6%） |
| kev27/B8 | 72（93.1%） |
| kev4 | 72（88.1%） |
| kev9 | 1.2（60.4%） |
| laya | 15（75.3%） |
| lev14_native320 L4 | 48（70.3%） |
| sansi14_core L8 | 48（84.7%） |
| sansi26_core L8 | 48（77.1%） |
| tacit154 | 48（44.7%） |

## GSM8K 转换题的干扰项来源

这些标签标出构造者怎样产生了入选的错误数值。同一数字可能由不同错误步骤产生，计算过程未知。

| 运行 | 题数 | 选中前序计算值 | 替换最后运算符 | 返回最后操作数 | 未解析 |
|---|---:|---:|---:|---:|---:|
| base08 | 32 | 17 | 7 | 0 | 0 |
| base4 | 32 | 12 | 0 | 0 | 0 |
| base9 | 32 | 8 | 2 | 0 | 0 |
| clef27/B1 | 4 | 2 | 0 | 0 | 0 |
| clef9 | 4 | 2 | 0 | 0 | 0 |
| clef9nonmath | 32 | 17 | 0 | 0 | 0 |
| deciderflash | 32 | 2 | 1 | 0 | 0 |
| inst4logits | 32 | 16 | 3 | 0 | 0 |
| jeff4 | 32 | 12 | 0 | 0 | 0 |
| jeva4cpu | 4 | 1 | 0 | 0 | 0 |
| jeva4gpu6 | 32 | 15 | 2 | 0 | 0 |
| jevk5gpu6 | 32 | 16 | 0 | 0 | 0 |
| kev08core | 32 | 19 | 2 | 0 | 0 |
| kev27/B1 | 4 | 0 | 0 | 0 | 0 |
| kev4 | 32 | 11 | 0 | 0 | 0 |
| kev9 | 32 | 8 | 0 | 0 | 0 |
| laya | 32 | 16 | 5 | 0 | 0 |
| lev14_compact L4 | 4 | 1 | 0 | 0 | 0 |
| ouro14 L8 | 4 | 0 | 0 | 0 | 0 |
| ouro26 L8 | 4 | 2 | 0 | 0 | 0 |
| sansi14 L8 | 4 | 1 | 0 | 0 | 0 |
| sansi14_core L8 | 32 | 12 | 2 | 0 | 0 |
| sansi26 L8 | 4 | 1 | 0 | 0 | 0 |
| sansi26_core L8 | 32 | 8 | 1 | 0 | 0 |
| tacit154 | 32 | 12 | 3 | 0 | 0 |

对自然题，单次错误选择不足以区分概念误解、算术笔误、变量追踪错误或选项干扰。程序统计给出可证的数值匹配，菜单扰动通过同一个题面、不同候选的实际选择直接衡量选项敏感性。

## 实际运行协议与可用原题

| 运行 | 模型 | 推理模式 | 生成 token 上限 | 原生数学 | 可控程序 | GSM8K-MC | 逐题记录中的协议 |
|---|---|---|---:|---:|---:|---:|---|
| base08 | Qwen3.5-0.8B-Base | option_logits | — | 320 | 120 | 32 | lab151-3090gpu7-bf16-b1-warm-e2e |
| base08cot | Qwen3.5-0.8B-Base | cot | 1024 | 40 | 0 | 0 | lab151-3090gpu7-bf16-b1-warm-e2e |
| base08direct | Qwen3.5-0.8B-Base | direct | 16 | 40 | 0 | 0 | lab151-3090gpu7-bf16-b1-warm-e2e |
| base4 | Qwen3.5-4B-Base | option_logits | — | 320 | 120 | 32 | lab158-3090gpu1-bf16-b1-warm-e2e |
| base4cot | Qwen3.5-4B-Base | cot | 1024 | 40 | 0 | 0 | lab151-3090gpu6-bf16-b1-warm-e2e |
| base4direct | Qwen3.5-4B-Base | direct | 16 | 40 | 0 | 0 | lab151-3090gpu6-bf16-b1-warm-e2e |
| base9 | Qwen3.5-9B-Base | option_logits | — | 320 | 120 | 32 | lab154-3090gpu4-bf16-b1-warm-e2e |
| base9cot | Qwen3.5-9B-Base | cot | 1024 | 40 | 0 | 0 | lab154-3090gpu4-bf16-b1-warm-e2e |
| base9direct | Qwen3.5-9B-Base | direct | 16 | 40 | 0 | 0 | lab154-3090gpu1-bf16-b1-warm-e2e |
| clef27/B1 | clef | decision | — | 0 | 20 | 4 | localhost.localdomain-GPU7,3,2,5-BF16-batch1-CPU-offload-19-resident-aux12 |
| clef27/B8 | clef | decision | — | 320 | 0 | 0 | localhost.localdomain-GPU7,3,2,5-BF16-batch8-CPU-offload-19-resident-aux12 |
| clef9 | clef-flash | decision | — | 40 | 20 | 4 | lab158-CPU-bf16-b1-warm-e2e |
| clef9fullgpu | clef-flash | decision | — | 320 | 0 | 0 | lab158-3090gpu1-bf16-b1-warm-e2e |
| clef9native | clef-flash | decision | — | 320 | 0 | 0 | stresstest-GPUGPU-7d94876b-0b6f-06d3-e5d0-53e2cf10b7ef-BF16-batch4-CPU-offload-2-resident |
| clef9nonmath | clef-flash | decision | — | 0 | 120 | 32 | lab158-3090gpu1-bf16-b1-warm-e2e |
| deciderflash | decider-flash | decision | — | 320 | 120 | 32 | lab154-3090gpu1-bf16-b1-warm-e2e |
| inst4cot | Qwen3.5-4B | cot | 1024 | 40 | 0 | 0 | lab158-3090gpu1-bf16-b1-warm-e2e |
| inst4direct | Qwen3.5-4B | direct | 32 | 40 | 0 | 0 | lab158-3090gpu1-bf16-b1-warm-e2e |
| inst4logits | Qwen3.5-4B | option_logits | — | 320 | 120 | 32 | lab151-3090gpu6-bf16-b1-warm-e2e |
| inst4long | Qwen3.5-4B | cot | 4096 | 10 | 0 | 0 | lab151-3090gpu6-bf16-b1-warm-e2e |
| inst9cot0 | Qwen3.5-9B | cot | 1024 | 20 | 0 | 0 | lab158-3090gpu0-bf16-b1-warm-e2e |
| inst9cot1 | Qwen3.5-9B | cot | 1024 | 20 | 0 | 0 | lab158-3090gpu2-bf16-b1-warm-e2e |
| inst9direct | Qwen3.5-9B | direct | 32 | 40 | 0 | 0 | lab158-3090gpu0-bf16-b1-warm-e2e |
| inst9logits | Qwen3.5-9B | option_logits | — | 40 | 0 | 0 | lab158-CPU-bf16-b1-warm-e2e |
| inst9nativegpu | Qwen3.5-9B | option_logits | — | 320 | 0 | 0 | lab158-3090gpu1-bf16-b1-warm-e2e |
| jeff4 | jeff-4b | decision | — | 320 | 120 | 32 | lab158-3090gpu2-bf16-b1-warm-e2e |
| jeva4cpu | jeva-4b | decision | — | 40 | 20 | 4 | lab151-cpu-b1-warm-e2e |
| jeva4gpu6 | jeva-4b | decision | — | 320 | 120 | 32 | lab151-3090gpu6-bf16-b1-warm-e2e |
| jevk5gpu6 | jevk5-4b | decision | — | 320 | 120 | 32 | lab151-3090gpu6-bf16-b1-warm-e2e |
| kev08core | kev-0.8b | decision | — | 320 | 120 | 32 | lab151-3090gpu3-bf16-b1-warm-e2e |
| kev27/B1 | kev-27b | decision | — | 0 | 20 | 4 | localhost.localdomain-GPU7-BF16-singleton-CPU-offload-17-resident |
| kev27/B8 | kev-27b | decision | — | 320 | 0 | 0 | localhost.localdomain-GPU7-BF16-batch8-CPU-offload-17-resident |
| kev4 | kev-4b | decision | — | 320 | 120 | 32 | lab151-3090gpu6-bf16-b1-warm-e2e |
| kev9 | kev-9b | decision | — | 320 | 120 | 32 | lab154-3090gpu1-bf16-b1-warm-e2e |
| laya | laya | decision | — | 319 | 120 | 32 | local-5800H-CPU-fp32-batch1-warm-end-to-end |
| lev14_compact L4 | lev-1.4b | decision | — | 40 | 20 | 4 | RTX3070 Laptop; official OpenLAIR FP32 readout and backbone; four depth-calibrated native outputs; batch one; synchronized encoder-to-CPU |
| lev14_native320 L4 | lev-1.4b | decision | — | 320 | 0 | 0 | RTX3070 Laptop; official OpenLAIR FP32 readout and backbone; four depth-calibrated native outputs; batch one; synchronized encoder-to-CPU |
| ouro14 L8 | ouro-1.4b | option_logits | — | 40 | 20 | 4 | RTX3070-Laptop-8GiB; BF16; native torch CUDA; batch=1; fresh input; warm synchronized encode-to-CPU |
| ouro14_generation L8 | ouro-1.4b | option_logits | — | 40 | 0 | 0 | RTX3070-Laptop-8GiB; BF16; native torch CUDA; batch=1; fresh input; warm synchronized encode-to-CPU |
| ouro26 L8 | ouro-2.6b | option_logits | — | 40 | 20 | 4 | RTX3070-Laptop-8GiB; BF16; native torch CUDA; batch=1; fresh input; warm synchronized encode-to-CPU |
| ouro26_generation L8 | ouro-2.6b | option_logits | — | 40 | 0 | 0 | RTX3070-Laptop-8GiB; BF16; native torch CUDA; batch=1; fresh input; warm synchronized encode-to-CPU |
| qwen27_logits | Qwen3.8-27B | option_logits | — | 40 | 0 | 0 | localhost.localdomain-GPU3-BF16-batch4-CPU-offload-2-resident |
| qwen27cot | Qwen3.8-27B | cot | 1024 | 40 | 0 | 0 | lab158-3090gpu012-bf16-b4-warm-e2e |
| qwen27direct | Qwen3.8-27B | direct | 32 | 40 | 0 | 0 | lab158-3090gpu012-bf16-b4-warm-e2e |
| sansi14 L8 | sansi-1.4b | decision | — | 40 | 20 | 4 | RTX3070-Laptop-8GiB; BF16; native torch CUDA; batch=1; fresh input; warm synchronized encode-to-CPU |
| sansi14_core L8 | sansi-1.4b | decision | — | 320 | 120 | 32 | RTX3070-Laptop-8GiB; BF16; native torch CUDA; batch=1; fresh input; warm synchronized encode-to-CPU |
| sansi26 L8 | sansi-2.6b | decision | — | 40 | 20 | 4 | RTX3070-Laptop-8GiB; BF16; native torch CUDA; batch=1; fresh input; warm synchronized encode-to-CPU |
| sansi26_core L8 | sansi-2.6b | decision | — | 320 | 120 | 32 | stresstest RTX3090 GPU2 shared; BF16 native CUDA; batch=1; synchronized encode-to-CPU; cross-model timing excluded |
| tacit154 | tacit-1.7b | decision | — | 320 | 120 | 32 | lab154-3090gpu5-bf16-b1-warm-e2e |
| large_control/clef27 | clef | decision | — | 0 | 120 | 0 | localhost.localdomain-GPU7,3,2,5-BF16-batch8-CPU-offload-19-resident-aux12 |
| large_control/kev27 | kev-27b | decision | — | 0 | 120 | 0 | localhost.localdomain-GPU7-BF16-batch8-CPU-offload-17-resident |

[逐题错误清单](../results/system_one_math_20261203/errors/wrong_items.jsonl) · [汇总与示例原始概率](../results/system_one_math_20261203/errors/summary.json)
