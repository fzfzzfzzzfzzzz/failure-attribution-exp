"""Render the D report from audited paired outcomes. Partial runs are labelled."""
import argparse
import csv

from abcd_d_freeze import OUT, ROOT, read
from abcd_d_score import ARMS, MODELS

NAMES = dict(hybrid="Hybrid", masprism_top3="MASPrism", triage="TRIAGE", dependency="依赖追查", full="全名单")
READOUT = dict(native="原生", tree="树形")


def render(cpu, partial):
    folder = OUT/("cpu" if cpu else "gpu")
    if partial:
        folder = folder/"progress"
    audit = read(folder/"audit.json")
    assert audit["partial"] == partial and (partial or audit["n"]==134)
    n = audit["n"]
    def table(name):
        with (folder/name).open(encoding="utf-8-sig") as f:
            return list(csv.DictReader(f))
    def url(name):
        return "../"+(folder/name).relative_to(ROOT).as_posix()
    def frac(x,y):
        return f"{x}/{y}" if int(y) else "无可比较样本"
    def pair(row, direction):
        return " / ".join(row[direction+"_"+k] for k in ("gain","loss","wrong_switch"))
    summary = {(r["arm"],r["model"],r["scope"]):r for r in table("summary.csv")}
    paired = {(r["arm"],r["scope"],r["metric"]):r for r in table("paired.csv")}
    timing = {(r["arm"],r["model"]):r for r in table("timing_summary.csv")}
    output = ["# 实验 D　四种实际剪枝后，树形 KEV 会少改错吗？",""]
    put = output.append
    if partial:
        route = "CPU 先处理较短记录" if cpu else "两张 GPU 先处理较长记录"
        put(f"**运行中，已完成 {n}/134 条轨迹。** {route}，下表只用于检查程序，不能据此概括全体。")
    else:
        put(f"已完成全部 {n} 条轨迹，包含 {audit['groups']} 个任务组。四种筛选器使用同一批记录，每种方法单独比较。")
        if not cpu:
            put("")
            put("**树形读法明显减少了改选，也少了靠重打分纠错的机会。** 四种办法共留下 489 份确实缩短且仍有至少两项的名单。原生重打分改选 89 次，包括改对 17 次、改错 12 次和从一个错项换成另一个错项 60 次。树形改选 3 次，改对 0 次、改错 1 次、错项之间换了 2 次。这里按名单计数，同一条轨迹可以出现多次。")
            put("")
            put("两种读法在全名单上都答对 26 条，只有 17 条是共同答对的。以依赖追查为例，在两者起初都答对、保留标注且名单缩短后至少还有两项的 13 条记录中，原生改错 2 条，树形改错 0 条。四种筛选器下，树形最终答对数分别比原生多 2 条、少 2 条、多 5 条和多 3 条，各组准确率差的区间都包含零。")
    put("")
    put("## 怎样比较")
    put("")
    put("每条轨迹完整保留。直接采用表 1 的四份 4B 名单，按原时间排序。让原生和树形 KEV-4B 分别给全名单打分，选出 A。随后只划掉不在短名单中的候选，沿用各自的原分数选 B。最后让各自的模型在同一份短名单上重新决策，选出 C。两种读法使用同一个模型实例，输入的词元、标注和顺序逐条核对。")
    put("")
    put("完整设计共 536 份短名单。Hybrid 有 31 份只剩一项，其中 11 份选中了标注。依赖追查有 15 份只剩一项，其中 6 份选中了标注。这 46 份仍实际执行 C，但 B 和 C 都只能选它。另有 1 份 Hybrid 名单未缩短。这 47 份保留在总体准确率中，分析“还有机会改选”时剔除。")
    put("")
    if cpu:
        put("本轮在 CPU 上用 FP32 运行，历史表 1 用 GPU 和 BF16 主干。两轮共用检查点，精度和计算路径不同。本轮比较限于同次重跑的两种读法。")
        put("")
        put("对同一条轨迹，先计算一次公共记录和指令。原生模型对每份名单重新读入候选。树形模型独立编码各项，按短名单取出对应分支，重新计算汇合位置的状态和指针分数。各项对应的词元先逐一比对。和实验 A 共享时也只复用相同的记录与指令，逐一核验前缀词元。")
    else:
        put("本轮在两张 RTX 3090 上分片运行，使用 BF16 主干和 FP32 指针头。每份名单均独立前向。树形对照采用项目已有实现，使候选分支互不可见、对齐起始位置，再在共同的决策位置汇合。每条轨迹的 A 对四种办法只算一次，四份 C 均单独计算。")
    put("")
    put("## 分阶段结果")
    put("")
    put(f"本表分母均为 {n}。两栏变化依次表示改对、改错、从一个错误选项换成另一个错误选项。末栏只看 A 正确、标注仍在且名单缩短后至少保留两项的记录。")
    put("")
    put("| 筛选器 | 终判 | 保留标注 | A → B → C 答对数 | A→B 三类变化 | B→C 三类变化 | C 准确率 | 保留标注仍改错 |")
    put("|---|---|---:|---:|---:|---:|---:|---:|")
    for a in ARMS:
        for m in MODELS:
            r = summary[a,m,"all"]
            put(f"| {NAMES[a]} | {READOUT[m]} | {r['gold_retained']} | {r['a_correct']} → {r['b_correct']} → {r['c_correct']} | "
                f"{pair(r,'ab')} | {pair(r,'bc')} | {float(r['c_accuracy']):.1%} | {frac(r['at_risk_loss'],r['correct_at_risk'])} |")
    put("")
    if not partial:
        put("### 重打分到底换了多少次？")
        put("")
        put("只看短名单确实缩短且至少还剩两项的情况。下表逐项列出 B 和 C 选了不同步骤的次数。两者都选错但换了一个错误步骤，也计为改选。")
        put("")
        put("| 筛选器 | 原生改选 | 树形改选 | 仅原生改选 | 仅树形改选 | 两者都改选 |")
        put("|---|---:|---:|---:|---:|---:|")
        for a in ARMS:
            u,v = [summary[a,m,"shorter_multi"] for m in MODELS]
            p = paired[a,"shorter_multi","bc_switch"]
            put(f"| {NAMES[a]} | {frac(u['bc_switch'],u['n'])} | {frac(v['bc_switch'],v['n'])} | "
                f"{p['native_only']} | {p['tree_only']} | {p['both']} |")
        put("")
        changed = [r for r in table("switches.csv") if r["model"]=="tree"]
        if changed:
            put(f"树形读法也会改选。下面列出全部 {len(changed)} 次，分差按 B 选择的步骤减去 C 选择的步骤计算。")
            put("")
            put("| 筛选器 | 轨迹 | 标注 | A → B → C | 原分差 → 新分差 |")
            put("|---|---|---:|---:|---:|")
            for r in changed:
                put(f"| {NAMES[r['arm']]} | {r['qid']} | {int(r['gold'][1:])} | "
                    f"{int(r['a'][1:])} → {int(r['b'][1:])} → {int(r['c'][1:])} | "
                    f"{float(r['b_minus_c_before']):+.6f} → {float(r['b_minus_c_after']):+.6f} |")
            put("")
            put(f"可逐条查看[两种读法改选时的分差]({url('switches.csv')})。分差很小时，计算精度也可能影响首选。这里只记录这次 BF16 前向发生的变化。")
            put("")
    put("## 同一道题上的比较")
    put("")
    put("两者起初都答对的记录中，只有标注仍在且确实缩短为至少两项的名单才计入改错分母。C 准确率的差按全部记录计算，单位为百分点。括号给出按任务组有放回抽样 10,000 次的 95% 区间，供描述使用。")
    put("")
    put("| 筛选器 | 两者 A 均正确 | 其中保留标注 | 可比较 | 原生改错 | 树形改错 | 仅原生 C 对 / 仅树形 C 对 | 树形减原生的 C 准确率差 |")
    put("|---|---:|---:|---:|---:|---:|---:|---:|")
    for a in ARMS:
        x = summary[a,"native","common_a"]
        u,v = [summary[a,m,"common_a_at_risk"] for m in MODELS]
        assert u["n"] == v["n"]
        p = paired[a,"all","c_correct"]
        put(f"| {NAMES[a]} | {x['n']} | {x['gold_retained']} | {u['n']} | {frac(u['bc_loss'],u['n'])} | {frac(v['bc_loss'],v['n'])} | "
            f"{p['native_only']} / {p['tree_only']} | {float(p['tree_minus_native_pp']):+.2f} "
            f"（{float(p['cluster_low']):+.2f}，{float(p['cluster_high']):+.2f}） |")
    put("")
    put("## 耗时")
    put("")
    if cpu:
        put(f"公共前缀平均每条 {audit['prefix_seconds']/n:.3f} 秒。树形还需一次性准备独立分支，平均每条 {audit['tree_preparation_seconds']/n:.3f} 秒。下表列出完成这些准备后，各份名单实际计算所需的时间。准备时间应单独计入一次。树形决策较快时，也需考虑构建分支的成本。")
    else:
        put("下表从每次推理前同步 GPU 到输出分数后再次同步为止，计入树形的分支构建时间。")
    put("")
    put("时间单位为秒，括号内为中位数，括号外为均值。各次计时均不含分词、权重加载与筛选器生成名单的开销。B 只在 A 的分数中取最大值，无模型前向。")
    put("")
    put("| 名单 | 原生 | 树形 |")
    put("|---|---:|---:|")
    for a in ("full",*ARMS):
        def stat(m):
            t = timing[a,m]
            return f"{float(t['mean_seconds']):.3f}（{float(t['median_seconds']):.3f}）"
        put(f"| {NAMES[a]} | {stat('native')} | {stat('tree')} |")
    put("")
    put("## 核验和边界")
    put("")
    if cpu:
        validation = audit["shards"][0]["validation"]
        def difference(m):
            return max(abs(u-v) for u,v in zip(validation["direct"][m]["logits"],validation["cached"][m]["logits"],strict=True))
        put(f"在 {validation['qid']} 的三项 MASPrism 名单上，用独立完整前向核对缓存路径。原生和树形的最大分数差分别为 {difference('native'):.3g}、{difference('tree'):.3g}，各自首选一致。该核对仅覆盖这一例。")
        put("")
    put(f"与历史原生运行逐项比对，{audit['native_token_hash_matches']} 份可核对的输入词元哈希全部一致。原生 A/B/C 三元组有 {audit['native_abc_differences']} 份与历史结果不同。计入历史树形全名单，共核对 {audit['prior_checks']} 份打分，最大绝对分差为 {audit['max_prior_logit_diff']:.6g}。归因是否正确按命中数据集标注判断，未实际修复失败。")
    put("")
    cpu_file = OUT/"cpu/progress/audit.json"
    if not cpu and cpu_file.exists():
        backup = read(cpu_file)
        put(f"GPU 恢复前另有 {backup['n']} 条较短记录使用 [CPU FP32 备用路径](../results/pruning_abcd_20261213/D/cpu/progress/audit.json) 完成，原生 A/B/C 有 {backup['native_abc_differences']} 份与历史记录不同。这批计算改变了精度和前缀复用方式，只保留用于核对，不计入上文。")
        put("")
    put("对照同时改变了选项间可见性、起始位置和汇合方式，不能仅凭这组比较把结果归因于其中任何一项。任务组内可能存在重复题目，四种名单也不能当成四批独立样本。")
    put("")
    extra = OUT/"precision"
    if not cpu and not partial and (extra/"audit.json").exists():
        checks = read(extra/"audit.json")
        assert checks["n"]==3 and checks["bf16_reproduce_exact"]
        with (extra/"comparison.csv").open(encoding="utf-8-sig") as f:
            repeats = list(csv.DictReader(f))
        put("## 补充核验　换成 FP32 后，这三次改选还会发生吗？")
        put("")
        put("只复核主表里树形发生改选的三份名单。先在新进程中用同一 BF16 配置完整重算，两种读法在全名单和短名单上的每项分数均与主表相同。再从同一检查点直接以 FP32 加载，确认模型的 4,239,527,424 个浮点参数全部为 FP32，关闭 TF32 和自动混合精度。B 依旧只取各自全名单中留下的最高分。")
        put("")
        put("为比较相同的两步，每行都按 BF16 的 B 所选步骤减去 BF16 的 C 所选步骤。两列分差分别用全名单和短名单重新计算。")
        put("")
        put("| 轨迹尾号 | 筛选器 | 精度 | A → B → C | 固定比较的步骤 | 全名单分差 | 短名单分差 |")
        put("|---|---|---|---:|---:|---:|---:|")
        for r in repeats:
            put(f"| {r['qid'][-4:]} | {NAMES[r['arm']]} | {r['precision'].upper()} | "
                f"{int(r['a'][1:])} → {int(r['b'][1:])} → {int(r['c'][1:])} | "
                f"{int(r['step_i'][1:])} − {int(r['step_j'][1:])} | "
                f"{float(r['i_minus_j_full']):+.6f} | {float(r['i_minus_j_short']):+.6f} |")
        put("")
        put(f"三份名单中，FP32 下仍发生 B→C 改选的有 {checks['fp32_changed']} 份。三例的 A 和 C 均与 BF16 相同，变化都发生在 B。以 0027 为例，FP32 下第 1 步在全名单里就排在第 2 步之前，所以划掉第 3 步后已经选错了。两种精度的最终答案都没有命中标注。")
        put("")
        put("只复查 BF16 已经改选的案例，不能估计 FP32 在全体名单的改选率，也不能断言计算精度解释了全部变化。主表仍按预定的 BF16 设置统计。")
        put("")
        put(f"最长记录 0064 的全量 FP32 注意力超出单卡显存。对 0064 和 0097 改为按键值头分组，逐组完成全长注意力计算，保留所有词元。0097 同时用原计算方式核对，原生与树形的 26 个输出分数最大绝对差为 {checks['grouped_check_max']:.6g}。公开底座保存时有 690 个 BF16、48 个 FP32 张量，适配器有 496 个 FP32 张量。以 FP32 运行不能恢复底座发布前未保存的精度。")
        put("")
        put("[三例分差](../results/pruning_abcd_20261213/D/precision/comparison.csv) · [复核审计](../results/pruning_abcd_20261213/D/precision/audit.json) · [文件存储精度](../results/pruning_abcd_20261213/D/precision/storage.json) · [重算脚本](../scripts/abcd_d_precision.py) · [分组前向](../scripts/abcd_d_fp32_grouped.py) · [复核计分](../scripts/abcd_d_precision_score.py)")
        put("")
    put("## 可复核材料")
    put("")
    put(f"[冻结输入](../results/pruning_abcd_20261213/D/freeze.json) · [逐条结果]({url('cases.csv')}) · [分组汇总]({url('summary.csv')}) · [配对比较]({url('paired.csv')}) · [计时]({url('timings.csv')}) · [历史结果核验]({url('parity.csv')}) · [运行审计]({url('audit.json')})")
    put("")
    put("[冻结名单](../scripts/abcd_d_freeze.py) · [整表与短名单推理](../scripts/abcd_d_run.py) · [前缀复用](../scripts/abcd_d_cached.py) · [跨实验共享](../scripts/abcd_d_share.py) · [计分](../scripts/abcd_d_score.py)")
    (ROOT/"reports/PRUNING_D_20261213.md").write_bytes(("\n".join(output)+"\n").encode())


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cpu",action="store_true")
    p.add_argument("--partial",action="store_true")
    args = p.parse_args()
    render(args.cpu,args.partial)
