# 剪枝如何改变多智能体失败归因？

这份中文稿用于讨论论证和编辑文字。直接阅读 `main.pdf` 可以看双栏版式。需要逐段改写时，打开同目录的 [中文稿](中文稿.md)。两份稿件的正文、数据、图表和参考文献来自同一次编译，Markdown 把图表紧接在首次讨论它们的段落后面。

## 版式与投稿的区别

正文按 [ICAPS 2027 长文要求](https://icaps27.icaps-conference.org/calls/cfp/)控制在八页以内。中文版采用 Letter 纸，正文区域为 7 × 9 英寸，双栏间距 0.375 英寸，匿名署名，正文为 10 磅，表内为 9 磅。所有图都以矢量 PDF 插入，PNG 供 Markdown 阅读。参考文献使用原版 `aaai2027.bst`。

[AAAI 2027 作者包](https://aaai.org/authorkit27/)的样式要求 PDFLaTeX，并禁止加载 CJK 包。为直接排印中文，这一版使用独立的 `icapszh.cls` 配合 XeLaTeX。没有改写官方样式或关闭它的检查。正式英文投稿需使用官方作者包重新排版，核对当届匿名要求及实际页数。中文压缩到几页不能预测英译后的篇幅。

行文参考了 [ICAPS 2026 最佳论文](https://icaps26.icaps-conference.org/program/awards/)中 [Xi 等人对轨迹与建模过程的图示](https://arxiv.org/abs/2604.19043)，以及 [ICAPS 2025 获最佳学生论文荣誉提名](https://icaps25.icaps-conference.org/program/awards/)的 [Zaidins 等人对计划修复方法的比较](https://ojs.aaai.org/index.php/ICAPS/article/view/36131)。论文中的例子、插图和统计表按本项目实验记录重新制作。

## 编辑与编译

`main.tex` 是排版源稿。中文稿是单独的审阅副本，修改 Markdown 不会自动回写 LaTeX。新版导出程序采用新文件名以保护已有批注。编译需要 XeLaTeX、BibTeX、xeCJK、natbib、amsmath、booktabs、caption 和 placeins。当前稿在 Windows 上使用宋体、黑体、Times New Roman 和 Arial，中文字体另有 Fandol 回退配置。

在这个目录运行以下命令即可重建 PDF，已附的五幅矢量图可以直接使用。

```powershell
xelatex -interaction=nonstopmode -halt-on-error main.tex
bibtex main
xelatex -interaction=nonstopmode -halt-on-error main.tex
xelatex -interaction=nonstopmode -halt-on-error main.tex
```

如果要另导出 Markdown，完成编译后执行 `python -X utf8 export_md.py 新版本.md`。程序只针对这份稿的表头和引用格式，增删图表时也应更新导出规则。

重绘图形需要 Python、ReportLab、PyMuPDF 及 Windows 微软雅黑和 Arial 字体。执行 `python make_figures.py` 即可重绘。在原项目目录运行时加上 `--refresh` 可额外校验图 2 的区间及图 3 的分差。

## 图表复核

下表给出相对原项目根目录的定位信息。独立源码包不带模型权重或实验原始数据，重编译论文不需要它们。

| 文中位置 | 原项目中的实验文件 |
|---|---|
| 图 1，几何题 | `vendor/who_when/Who&When/Algorithm-Generated/48.json`、`results/hybrid27_review_20261212/review/case_margins.jsonl` |
| 图 2，表 1，实际剪枝 | `results/hybrid_pruning_20261211/analysis/summary.csv`、`results/external_pruning_20261211/analysis/summary.csv`、`results/pruning_abcd_20261213/A/analysis/summary.csv`、`results/hybrid27_full_20261212/analysis/within_stages.csv` |
| 图 3，表 2、3，单删和双删 | `reports/PRUNING_B_20261213.md`、`results/pruning_abcd_20261213/B/counterexamples.csv`、`results/hybrid27_review_20261212/review/summary.json` |
| 图 4，固定位置换文字 | `reports/KEV_MENU_FOLLOWUP_20261204.md` |
| 表 4、5，跨模型和跨任务 | `reports/PRUNING_C_20261213.md`、`results/pruning_abcd_20261213/C/analysis/paired.csv`、`results/kev_scale_stability_20261203/analysis/questions.csv` |
| 同底座、通用模型和代码任务 | `reports/KEV_QWEN_CANDIDATE_REVERSAL.md`、`reports/QWEN35_4B_27B_PROTECTED_WHO_20261201.md`、`results/kev_pruning_20261210/macnet/report.md` |
| 图 5，树形结构 | `scripts/kev_liu_tree.py`、`scripts/kev_liu_tree_who_run.py`、`vendor/kev/kev/model.py` |
| 表 6、7，结构对照与精度 | `reports/KEV_MENU_PAIRED_20261201.md`、`reports/PRUNING_D_20261213.md`、`results/pruning_abcd_20261213/D/gpu/paired.csv`、`results/pruning_abcd_20261213/D/precision/comparison.csv` |

表 2 和表 4 的原生 KEV 倒序改选 64 次来自整序列计算。表 6 的 63 次来自结构对照运行。表 5 用每道题是否至少一次改错统计，表 6 用三种方法共同满足条件的删项配对统计，分母不同。表 7 的 489 份名单来自 134 道题，同一道题会被不同方法重复使用。
