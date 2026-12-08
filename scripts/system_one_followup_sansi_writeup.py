"""Render the finished follow-up report from all paired predictions and offline source checks."""
import json
from collections import Counter
from pathlib import Path
from statistics import mean
from system_one_followup_sansi import DATA, OUT, ROOT, read_rows


def pc(x):return f"{100*x:+.2f}"
def ci(a):return f"[{pc(a[0])}, {pc(a[1])}]"
def pnum(p):return f"{p:.4g}"
def path(target):return "../"+target.relative_to(ROOT).as_posix()


def main():
    s=json.loads((OUT/"summary.json").read_bytes())
    keys=[ph+"_sansi-"+size for ph in ["discovery","validation"] for size in ["2.6b","1.4b"]]
    assert set(s)==set(keys)
    L=[];a=L.append
    a("# SanSi 第 6 至 8 轮为什么改变答案？\n")
    a("旧面板用于发现，新面板使用同版本公开题库及程序池中上一轮未评的题目。新原生 600 题全部属于第 3 项的 1,815 题，两项跨模型结论共享题目。选题规则在看到第 3 项任何模型结果前冻结。正数表示第 8 轮正确率上升，区间为题内配对、层内重采样 10,000 次得到的 95% 百分位区间。程序与原生差均以百分点计。[预锁方案]("+path(DATA/"sansi_protocol.md")+") · [验证集清单]("+path(DATA/"sansi_validation_manifest.json")+")\n")
    a("2.6B 的旧原生题在 T6 答对 196/320，T8 降至 185/320。独立 600 题上则由 359 降至 353，净差 −1.00 个百分点，95% 区间 [−2.67, +0.67]。新程序题净正确数持平（73/175→73/175），按十层等权仍为 0.00 个百分点。受控相对原生的额外收益仅 +1.00 个百分点，区间 [−4.63, +6.52]。新题上原生下降的点估计同向，幅度缩小；两类任务的差异仍不确定。1.4B 的原生新题只净减一题。\n")
    a("## 预设主比较\n")
    a("| 面板 | 模型 | 原生 T8−T6，95% 区间 | 受控 T8−T6，95% 区间 | 受控减原生，95% 区间 |")
    a("|---|---|---:|---:|---:|")
    for k in keys:
        q=s[k];phase,size=k.split("_sansi-");vals=[(q[g]["delta_macro"],q[g]["ci"]) for g in ["native_math","controlled"]]+[(q["interaction"]["value"],q["interaction"]["ci"])]
        a("| "+" | ".join(["发现" if phase=="discovery" else "独立验证",size.upper()]+[pc(x)+" "+ci(y) for x,y in vals])+" |")
    a("\n十个原生题源各自等权。受控面板的十个来源/形态/深度层也各自等权。验证集 D123 四个层各 32 道，D46 六层尚余 7 至 8 道，汇总区间保留这种小样本波动。以下列出按题计数的结果，便于核对两种加权口径。\n")
    a("| 面板、模型 | 组别 | 题数 | T6→T8 答对数 | 错→对 | 对→错 | 微平均差，百分点 | 精确配对检验 p |")
    a("|---|---|---:|---:|---:|---:|---:|---:|")
    for k in keys:
        for g in ["native_math","controlled"]:
            v=s[k][g]
            a(f"| {k} | {g} | {v['n']} | {v['T6']}→{v['T8']} | {v['WC']} | {v['CW']} | {pc(v['delta_micro'])} | {pnum(v['mcnemar_micro'])} |")
    for section in ["discovery","validation"]:
        k=section+"_sansi-2.6b";rows=read_rows(OUT/(k+"_questions.jsonl"))
        a("\n## "+("发现" if section=="discovery" else "独立新题验证")+" · 2.6B\n")
        a("| 来源、程序形态与深度 | 题数 | T6→T8 错→对 | 对→错 | 两端错或对不变 | 净差，百分点 |")
        a("|---|---:|---:|---:|---:|---:|")
        for g in ["native_math","controlled"]:
            for v in s[k][g]["strata"]:
                a(f"| {v['stratum']} | {v['n']} | {v['WC']} | {v['CW']} | {v['CC']+v['WW']} | {pc(v['delta'])} |")
        a("\n### 翻转时点与金标概率\n")
        a("| 组别 | 转移 | 题数 | T7/T8 首次离开 T6 的首选 | T7/T8 首次改变正误 | T6→T8 平均金标概率 | 错选项有明确中间值证据 |")
        a("|---|---|---:|---:|---:|---:|---:|")
        for g in ["native_math","controlled"]:
            for trans in ["CW","WC"]:
                z=[r for r in rows if r["group"]==g and r["class68"]==trans]
                def counts(f):return "/".join(str(sum(r[f]==i for r in z)) for i in [7,8])
                prob=f"{mean(r['p_gold6'] for r in z):.3f}→{mean(r['p_gold8'] for r in z):.3f}" if z else "—"
                a(f"| {g} | {trans} | {len(z)} | {counts('first_post6_choice_change')} | {counts('first_post6_correctness_change')} | {prob} | {sum(bool(r['wrong_is_intermediate']) for r in z)} |")
        a("\nCW 表示第 6 轮答对、第 8 轮答错；WC 表示反向。中间值证据列比较该方向的错误选项。程序只纳入影响目标的计算寄存器，原生只纳入逐题验证的算式。末答及选项概率不能确定模型在内部执行了某一步。\n")
        for group in ["native_math","controlled"]:
            z=[r for r in rows if r["group"]==group and r["class68"]=="CW" and r["wrong_is_intermediate"]]
            z.sort(key=lambda r: (0 if r["base_id"] in {"MMLU-high_school_statistics/74","TAL-SCQ5K-EN/d62f3fc2c53a48afad8f689b22fd3a2c"} else 1,r["base_id"]))
            for r in z[:3]:
                w=r["evidence_wrong_id"];g=r["gold"]; proof=" / ".join(r["verified_intermediates"][w]).replace("|","／")
                a(f"- {r['base_id']}，T6 正确选 {g}「{r['choices'][r['option_ids'].index(g)]}」，T8 改为 {w}「{r['choices'][r['option_ids'].index(w)]}」。可核查的中间结果为 {proof}。")
        native_flips=[r for r in rows if r["group"]=="native_math" and r["class68"] in ("CW","WC")]
        supplied=sum(bool(r["source_has_worked_solution"]) for r in native_flips)
        a(f"\n{len(native_flips)} 道原生正误翻转中，{supplied} 道有上游文字解析，{len(native_flips)-supplied} 道上游只提供末答。另按题面独立复算所有这些题，并保留每题复核注释。")
        if section=="discovery":
            a("15 道对→错中，抽象代数与大学数学共 7 道。9 道在 T7 已离开 T6 首选，另 6 道到 T8 才离开。逐题复核没有识别出错误首选严格等于中间计算值的例子，其中多道是两命题真值或集合范围的判断。大学数学 56 的错误选项 4 对应多项式空间的维数；它发生在反向翻转，T8 已改回维数之和 5。")
        else:
            a("16 道对→错中，5 道的错误选项与某个明示或独立复算的中间量精确相同。该数包含可替代解法的一条前缀，如概率题的一种固定起手序列。中间量最明确的例子是合方差4.085、等式左端24。9 道新程序退化中，7 道菜单中存在可核验祖先值，只有 1 道确实改选该值；9 道反向纠正中则有6道从祖先寄存器值改回终值。证据支持个别题停留在中间数的解释，不能解释全部退化。")
        a("\n原生 CW/WC 转移的证据覆盖为 "+ "，".join(f"{n} 题 {t}" for t,n in sorted(Counter(r["status"] for r in rows if r["group"]=="native_math" and r["class68"] in ("CW","WC")).items()))+"。每题的八个首选、正确项概率、最早判错轮以及尾部持续偏移轮次保存在逐题文件。[逐题复核]("+path(OUT/(k+"_questions.jsonl"))+")\n")
    a("## 标签复核\n")
    a("主表保留官方发布答案。已独立解出可替代候选的既有确证题，在复核分支采用替代键；无对应候选、四舍五入争议及外部问题标记另作排除。在 MMLU-Redux 命中范围之外仍可能有未发现的错标。\n")
    a("| 面板、模型 | 原生官方净差 | 修正已核实并排除其他已知问题 | 排除全部已知问题 |");a("|---|---:|---:|---:|")
    for k in keys:
        q=s[k]; sens=q["key_sensitivity"]
        a(f"| {k} | {pc(q['native_math']['delta_macro'])} | {pc(sens['correct_confirmed_remove_unresolved']['delta_macro'])}（n={sens['correct_confirmed_remove_unresolved']['n']}） | {pc(sens['omit_all_flagged_and_confirmed']['delta_macro'])}（n={sens['omit_all_flagged_and_confirmed']['n']}） |")
    a("\n严格去重的题集另排除以往项目已有作答的 50 题、作者套件交集 14 题及另行冻结的坏键/多解 3 题，600 题中保留 533。其覆盖仍来自十个题源，下面按题源等权。[冻结排除清单]("+path(OUT.parent/"e3/confirm_filters.json")+")\n")
    for k in keys:
        if "strict533" in s[k]:
            z=s[k]["strict533"]
            a(f"- {k} 在严格 533 题上错→对 {z['WC']}，对→错 {z['CW']}，源等权 T8−T6 为 {pc(z['delta_macro'])} 个百分点，95% 区间 {ci(z['ci'])}。")
    a("\n旧面板的 MMLU-abstract_algebra/65 在 T6 选“真、假”、T8 选“真、真”。原键是前者，MMLU-Redux 复核者选后者；是否要求环含单位元取决于采用的定义。按复核答案，这一道由退化变成纠正；剔除已知争议后总体仍下降。下面两道新发现的争议均未出现在预锁的严格排除清单中，另在错标敏感性分支排除。")
    affected=[]
    qfile=OUT/"validation_sansi-2.6b_questions.jsonl"
    for row in read_rows(qfile):
        if row["status"]=="key_suspect" and row["class68"] in ("CW","WC"):
            affected.append(row)
    for row in affected:
        a(f"- 新原生卷 {row['base_id']}，按官方键记为 {row['class68']}。{row['review_note']}")
    a("\n## 文件与复跑\n")
    for k in keys:
        a(f"- {k} 的[按层计数]("+path(OUT/(k+"_strata.csv"))+")、[转移摘要]("+path(OUT/(k+"_transitions.csv"))+")、[首偏移轮分布]("+path(OUT/(k+"_onsets.csv"))+")和[每题证据]("+path(OUT/(k+"_questions.jsonl"))+")。")
    a("\n新题两档均采用官方 SanSi LoRA、对应 Ouro 权重、八轮原生校准头、BF16、batch 1。旧面板 2.6B 使用 RTX 3090，1.4B 使用 RTX 3070 Laptop。新题的卡与运行参数见 [2.6B]("+path(OUT/"sansi26/config.json")+") 和 [1.4B]("+path(OUT/"sansi14/config.json")+")。使用上次已固定哈希的 runner 与权重。两档各抽查一道题对照官方独立决策入口，八轮所有候选概率最大绝对差均为0。实际 GPU 为 2.6B 的 GPU2 和 1.4B 的 GPU3；均使用 Torch 2.6.0+cu124、Transformers 4.57.1 与 PEFT 0.21.0。\n")
    a("```bash\npython scripts/system_one_followup_sansi_panel.py\n# 在 lab158 指定已冻结输入与上次官方模型环境后分别执行\nbash scripts/system_one_followup_sansi_gpu.sh 26 2\nbash scripts/system_one_followup_sansi_gpu.sh 14 3\n# 收回两档逐题结果后\npython scripts/system_one_followup_sansi_sources.py\npython scripts/system_one_followup_sansi.py\npython scripts/system_one_followup_sansi_writeup.py\n```")
    (ROOT/"reports/SYSTEM_ONE_FOLLOWUP_SANSI_20261204.md").write_text("\n".join(L)+"\n",encoding="utf-8")


if __name__=="__main__":main()
