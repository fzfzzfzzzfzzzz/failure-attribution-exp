# KEV 内部推理实验

[中文报告](../../reports/KEV_LATENT_20261213.md) · [54 行结果表](../../reports/KEV_LATENT_20261213/matrix.csv) · [架构与缓存审查](REVIEW.md) · [预案](PROTOCOL.md) · [增补](SUPPLEMENT.md) · [等预算对照](MATCHED.md)

新增模块均位于本目录。现有主干、指针、Tree 实现和旧 D1–D3 代码保持原样。所有训练和评测产物在 [run01](../../results/kev_latent_20261213/run01/) 下。仓库已有规则忽略 `results/`，搬迁时需要同时保存该目录。

## 输入和依赖

使用本机 Python、PyTorch 2.5.1+cu121、NumPy、Matplotlib。从仓库根目录执行。训练默认使用 2 个 CPU 线程，正式计时使用本机 GPU。依赖以下已有资产，程序只读复用。

- [已封存的 1,747 份特征](../loop_isolation_20261213/frozen/)、[分区清单](../loop_isolation_20261213/pro/manifest.json)、[特征加载器](../loop_isolation_20261213/features.py)、[原始指针](../../models/kev-4b/head.pt)。必须保留分片、五个 ZIP、原始索引、提取代码与哈希，不要使用 Python 的 `-O`。
- [原生 KEV 历史加载器](native.py) 校验请求、模型修订、权重与候选。依赖 `results/kev_unfinetuned_dev`、`results/p3_formal_v1/evaluation/zs_unmerged`、`results/pruning_abcd_20261213/D`。
- [原有 RecoveryHead](../../scripts/system_one_d123_model.py) 直接用于 legacy 控制。第二轮训练前不读取测试指标。前缀对照只复用主训练的种子与批次，可在主训练配置已生成后单独执行。

## 从头复现

以下 PowerShell 命令每次使用新的输出目录。各步骤应在前一步成功退出后执行。新实验不要复用 `run01`。

```powershell
$code = 'research/kev_latent_20261213'
$out = 'results/kev_latent_20261213/' + (Get-Date -Format 'yyyyMMdd_HHmmss_fff')
$env:OPENBLAS_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '2'
python -B -m unittest discover -s $code -v
python -B -u "$code/train_latent.py" --out $out --threads 2
python -B -u "$code/prefix.py" --out $out
python -B -u "$code/score.py" --out $out
python -B -u "$code/diagnose.py" --out $out
python -B -u "$code/efficiency.py" --out $out --device cpu
python -B -u "$code/efficiency.py" --out $out --device cuda
python -B -u "$code/warm.py" --out $out
python -B -u "$code/stress.py" --out $out --device cuda
python -B -u "$code/summarize.py" --out $out
```

只做冒烟可以运行 `python -B "$code/train_latent.py" --out $out --smoke`。训练自动先做固定深度冒烟，固定训练完成后再对 E 做冒烟。目标、梯度、状态跨轮变化和菜单对齐分别写入 `smoke*.json`。主程序校验既有配置与 checkpoint 哈希，仅复用完整写出的配置与种子组合。没有保存优化器中间步。评测和计时文件采用独占写入，避免覆盖。训练与评测可以在 CPU 上执行。CUDA 的显存、延时和最终汇总核验依赖相应设备记录。

## 定位证据

- `weights/*.json` 为配置、种子、训练时间、每 epoch 的开发命中、梯度和损失。同名 `.pt` 为新增模块的 state_dict。按锁定清单的 `source` 字段定位权重，自适应复用固定四轮权重。组合只引用两个已锁定的读出。
- `eval/<split>/scores.jsonl.gz` 为逐题每轮分数、扰动菜单和分数。新模块的首行分数为 P0。旧冻结主干循环只存 Tree 和最终结果，组合存 Tree 和最终融合分数。没有原生扰动前向时相应字段留空。`cases.csv` 保留每题每种子的预测路径、正确性与扰动变化。`rounds.csv` 区分前一轮和起点两种比较。
- `summary.json`、`by_seed.json` 中比例为 0–1，`*_pp` 为百分点。`paired.csv` 可按 model 和 baseline 查询任意差值，`strata.csv` 可按任务、框架、压缩、步骤和 token 长度筛选。`diagnostics.*` 包含交换输入、重置状态、冻结概率和等预算随机控制。
- `exhaustive.*` 为测试后补做的穷举单项删除，`compute_cuda.json` 为 E 及其一轮对照覆盖全部测试样本与种子的计时。汇总表的 GPU 成本取统一开发面板，不能与全测试成本混用。

已完成的实验可以在另一个新目录重建汇总与核验，不需要重新训练。

```powershell
python -B research/kev_latent_20261213/summarize.py --out results/kev_latent_20261213/run01 --dest ('results/kev_latent_20261213/check_' + (Get-Date -Format 'yyyyMMdd_HHmmss_fff'))
```
