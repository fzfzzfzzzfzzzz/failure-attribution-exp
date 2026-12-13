# How Does Pruning Change Failure Attribution in Multi-Agent Systems?

先打开 [compare.html](compare.html) 逐段对照。它把中文放在左侧、英文放在右侧，顶部菜单可以跳到任意小节。点击图片可以放大。图片和公式已经包含在文件内，离线也能读。正式版式请看 [英文 PDF](main.pdf)，修改文字可以用 [英文 Markdown](English.md) 或 [LaTeX 源稿](main.tex)。

正文沿用中文稿的九节结构、五张图、七张表和三个公式。第七页结束正文，第八页是参考文献。图 4 用 X、Y、Z 对应甲、乙、丙，A、B、C 始终对应全名单上的选择、沿用原分数选出的幸存步骤、在同一份短名单上重新打分后的选择。英文采用自然的学术表达，部分长句有拆分。第 3、4、6 节根据原项目记录补充了模型和运行环境、筛选参数及样本选取细节。配对实验及原始数据与中文稿相同。

## 排版与复核

[ICAPS 2027 作者要求](https://icaps27.icaps-conference.org/calls/cfp/)规定长文正文最多八页，参考文献可另占页。此稿使用 [AAAI 2027 作者包](https://aaai.org/authorkit27/)中的原版 aaai2027.sty 与 aaai2027.bst，以 pdfLaTeX 的 submission 模式排成匿名双栏稿。英文排版稿用于核对与修改，未提交会议。若已有会议登记的标题和摘要，需要在定稿时与之核对。正式投递前还要检查各辅助实验的完整提示、版本与资源限制等复现信息。

在本目录运行以下命令即可编译。已包含矢量图，编译不需要原始数据和模型。

```powershell
pdflatex -interaction=nonstopmode -halt-on-error main.tex
bibtex main
pdflatex -interaction=nonstopmode -halt-on-error main.tex
pdflatex -interaction=nonstopmode -halt-on-error main.tex
```

重绘英文图可执行 `python -X utf8 make_figures.py`，需要 ReportLab、PyMuPDF，以及 Arial 或 Liberation Sans。原项目环境中可加 `--refresh` 读取图 2 和图 3 的实验数据。

## 继续修改

两个 Markdown 文件是可独立修改的审阅副本。改 Markdown 不会自动回写 LaTeX 或 PDF。若修改的是 LaTeX，在编译后可用下列命令导出新的 Markdown 与对照页。导出程序按当前稿的结构处理图表和参考文献，增加或删除图表时需要相应调整。

```powershell
python -X utf8 export_md.py English-revised.md
python -X utf8 build_parallel.py --en English-revised.md --output compare-revised.html
```

若已在 Markdown 中修改中文或英文，可直接运行 `python -X utf8 build_parallel.py --output compare-revised.html`。脚本默认读取同目录 English.md 和相邻目录 icaps_zh_2027 中的中文稿.md。保留两份稿里的标题层级、插图和公式次序即可逐段对应。中文及英文对照文件仅用于内部审阅。

## 实验记录

原项目中可从以下相对路径复核英文补充信息。压缩包未附实验数据或模型权重。

| 内容 | 路径 |
|---|---|
| 归因题提示及选项摘录 | `src/fa_exp/prompts/build.py`、`configs/p1_selected.yaml` |
| 输入预算与样本筛选 | `results/kev_original_8k_deletion/preparation.json` |
| Hybrid 筛选和 KEV 环境 | `results/hybrid_pruning_20261211/hybrid/protocol.json`、`results/hybrid_pruning_20261211/hybrid/kev4/setup.json` |
| 二分筛选 | `results/pruning_abcd_20261213/A/protocol.json`、`results/pruning_abcd_20261213/A/selector_setup.json` |
| 跨任务取样 | `results/kev_scale_stability_20261203/manifest.json` |
| 结构与精度复核 | `reports/PRUNING_D_20261213.md`、`results/pruning_abcd_20261213/D/precision/comparison.csv` |

