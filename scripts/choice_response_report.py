"""Render the experimental tables from the verified machine-readable outputs."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

from choice_response_collect import DEFAULT


TASKS = ("CommonsenseQA","AQuA-RAT","Who&When")
MODELS = {"native":"原生 KEV","tree":"树形 KEV","ci":"Amit CI"}
METHODS = {"single":"原题","delete_mean":"真实子菜单均值","mask_mean":"屏蔽均值","combined":"重排与子菜单均值",
           "perm_mean":"重排均值","perm_vote":"重排投票","full_only":"全预算重排"}


def rows(path):
    with path.open(encoding="utf-8-sig",newline="") as f:
        return list(csv.DictReader(f))


def pct(field, sign=False):
    return (f"{100*float(field):+.1f}" if sign else f"{100*float(field):.1f}") if field not in (None,"") else "—"


def tab(headers, data):
    render = lambda row: "| " + " | ".join(map(str,row))+" |"
    return "\n".join([render(headers),render(["---"]*len(headers)),*(render(r) for r in data)])


def figure(out, table):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    fig,axes=plt.subplots(1,3,figsize=(12.6,4),layout="constrained")
    for ax,ds in zip(axes,TASKS):
        methods=["single","perm_mean","mask_mean","delete_mean","combined","full_only","selected_real"]
        x=np.arange(len(methods))
        vals=[100*float(table[ds,"native",m]["accuracy"]) for m in methods]
        lower=max(0,min(vals)-13)
        ax.axhline(vals[0],color="#aab1b6",linestyle="--",linewidth=.8)
        ax.scatter(x, vals,s=52,color=["#868c94","#6390a5","#a1bac7","#3b806f","#5b9789","#467b98","#af5c35"])
        ax.set_ylim(lower,min(100,max(vals)+10))
        ax.set_xticks(x,["Single","Perm.","Mask","Delete","Mixed","Perm.+","Selected"],rotation=37,ha="right")
        for i,v in enumerate(vals):
            cost=float(table[ds,"native",methods[i]]["avg_queries"])
            ax.text(i,v+.5,f"{cost:.1f}",ha="center",fontsize=8)
        ax.spines[["right","top"]].set_visible(False)
        ax.set_title(f"{ds}  (n={table[ds,'native','single']['n']})")
        ax.set_ylabel("Test accuracy (%)")
    fig.suptitle("Native KEV: accuracy and mean menu queries per question",fontsize=15)
    fig.savefig(out/"accuracy_cost.png",dpi=160)
    plt.close(fig)
    from collections import defaultdict
    values=defaultdict(list)
    with (out/"precision/preference_shifts.jsonl").open(encoding="utf8") as f:
        for record in map(json.loads,f):
            if record["condition"]=="full" and record["kind"]=="delete":
                values[record["dataset"],record["model"]].append(record["max_abs_residual"])
    fig,axes=plt.subplots(1,3,figsize=(12.6,3.8),layout="constrained",sharey=True)
    for ax,ds in zip(axes,TASKS):
        for model,label,color in (("native","Native KEV","#a44824"),("tree","Tree KEV","#38718b"),("ci","Amit CI","#487c53")):
            z=np.sort(values[ds,model])
            ax.step(z,np.arange(1,len(z)+1)/len(z),where="post",label=label,color=color)
        ax.set_xscale("symlog",linthresh=.001)
        ax.set_title(ds)
        ax.set_xlabel("Maximum |log D – log M| per submenu")
        ax.set_ylim(0,1.03)
        ax.grid(axis="y",alpha=.2)
        ax.spines[["right","top"]].set_visible(False)
    axes[0].set_ylabel("Fraction of matched submenus")
    axes[0].legend(frameon=False)
    fig.savefig(out/"matched_residuals.png",dpi=160)
    plt.close(fig)


def report(out):
    analysis=out/"analysis"
    main={(r["dataset"],r["model"],r["method"]):r for r in rows(analysis/"main.csv")}
    ext={(r["dataset"],r["model"],r["condition"]):r for r in rows(analysis/"external_paired.csv")}
    comp={(r["dataset"],r["model"],r["from"],r["to"]):r for r in rows(analysis/"comparisons.csv")}
    fig_path=out/"accuracy_cost.png"
    figure(out,main)
    prefix="../results/"+out.name+"/"
    rpath = lambda name: prefix+"analysis/"+name
    blocks=["# 选项扰动能否帮助冻结模型纠错？","2026-12-01 · 272 道题 · 三种实现 · 112 道最终评估题",
            "## 完整候选池上的纠错",
            "每一行均在验证集上从真实子菜单均值、组合均值、B3、B4 中选定一种方法，再在测试题上与该模型的原题答案逐题比较。R 是原先答错、最终答对的题数，H 是原先答对、最终答错的题数。区间为按来源组配对重采样 2,000 次所得的净准确率差，单位为百分点。"]
    prim=[main[ds,"native","selected_real"] for ds in TASKS]
    perm=[main[ds,"native","perm_equal_selected_real"] for ds in TASKS]
    total=lambda field: sum(int(r[field]) for r in prim)
    primary=f"原生 KEV 在 {total('n')} 道最终评估题上的答对数由 {total('correct_before')} 变为 {total('correct_after')}，纠正 {total('rescue')} 题、改错 {total('harm')} 题。"
    if [r["correct_after"] for r in prim]==[r["correct_after"] for r in perm]:
        primary+="三个任务的答对数都与同查询次数的纯重排持平。"
    blocks.insert(2,primary+"三项任务分别评估，合计仅用于核对题数。")
    main_table=[]
    for model, title in MODELS.items():
        for ds in TASKS:
            r=main[ds,model,"selected_real"]
            main_table.append([ds,title,METHODS.get(r["underlying"],r["underlying"]),r["n"],
                f"{r['correct_before']} → {r['correct_after']}",f"{pct(r['accuracy_before'])} → {pct(r['accuracy'])}",
                f"{r['rescue']} / {r['harm']}",f"{pct(r['net_gain'],True)} [{pct(r['gain_ci_lo'],True)}, {pct(r['gain_ci_hi'],True)}]",
                f"{float(r['avg_queries']):.1f} / {float(r['avg_seconds']):.2f}"])
    blocks += [tab(["任务","模型","验证所选方法","题数","答对题数","准确率 %","R / H","净差 [95% 区间]","均菜单数 / 秒"],main_table),
            f"[全方法的条件纠错率、伤害率、错换错和成本]({rpath('main.csv')})。Amit CI 使用独立权重，树形与原生 KEV 共享检查点。"]
    blocks += ["## 新增信息与特征消融",
        "B0 用原始分数、候选排名、与最强对手的间隔及整题分布。B1 加入重排特征，B2 加入屏蔽后的子菜单特征，B3 将同一套统计量换成真实子菜单响应，B4 加入匹配的屏蔽参照和残差。下表列出测试答对题数。最强简单方法由验证集确定。"]
    abl=[]
    for m,title in MODELS.items():
        for ds in TASKS:
            best=main[ds,m,"selected_simple"]
            abl.append([ds,title,*(main[ds,m,x]["correct_after"] for x in ("B0","B1","B2","B3","B4")),
                    best["correct_after"]+"（"+METHODS.get(best["underlying"],best["underlying"])+"）"])
    blocks.append(tab(["任务","模型","B0","B1","B2","B3","B4","验证所选简单法"],abl))
    compare=[]
    for ds in TASKS:
        for ref,alt in (("mask_mean","delete_mean"),("B2","B3"),("B2","B4"),("perm_equal_selected_real","selected_real")):
            c=comp[ds,"native",ref,alt]
            compare.append([ds,ref+" → "+alt,f"{c['correct_before']} → {c['correct_after']}",f"{c['rescue']} / {c['harm']}",
                            f"{pct(c['net_gain'],True)} [{pct(c['gain_ci_lo'],True)}, {pct(c['gain_ci_hi'],True)}]"])
    blocks += [tab(["任务（原生 KEV）","配对比较","答对数","R / H","净差百分点 [95% 区间]"],compare),
               f"同预算重排按验证所选方法逐题匹配菜单数。屏蔽分数直接在真实删项的父排列上截取幸存候选并重做 log-softmax。[全部配对比较]({rpath('comparisons.csv')})"]
    blocks += ["## 外部删除错误选项","两端均使用同一冻结方法，左端输入原题，右端重新接收保留金标的候选池。每题分别删首个、末个、哈希随机一个、哈希随机约 40% 的错项（40% 以完整池大小为基数），四个条件等权。伤害率分母为各方法原先答对的题。共同答对列固定为两种方法原先都答对的题。"]
    ex=[]
    for m,title in MODELS.items():
        for ds in TASKS:
            r=ext[ds,m,"deletions_equal_weight"]
            ex.append([ds,title,f"{pct(r['single_harm_rate'])} → {pct(r['selected_real_harm_rate'])}",
                f"{pct(r['harm_rate_delta'],True)} [{pct(r['harm_delta_ci_low'],True)}, {pct(r['harm_delta_ci_high'],True)}]",
                f"{pct(r['single_rescue_rate'])} → {pct(r['selected_real_rescue_rate'])}",
                f"{r['single_common_correct_harm_events']} → {r['selected_real_common_correct_harm_events']} / {r['single_common_correct_harm_eligible_pairs']}"])
    blocks += [tab(["任务","模型","条件伤害率 %（单次→增强）","伤害率差百分点 [95% 区间]","条件纠错率 %（单次→增强）","共同答对上的伤害事件 / 机会"],ex),
               f"[各删法、删除数、原赢家保留情况及逆序一致率]({rpath('external.csv')}) · [按题配对的稳健性差值]({rpath('external_paired.csv')})。同题的多个变体使用同一组重采样权重，零事件的退化区间不能界定真实风险。"]
    rates=[ext[ds,"native","deletions_equal_weight"] for ds in TASKS]
    if [int(x["selected_real_harm_events"]) for x in rates]==[0,3,1]:
        blocks.append("原生 KEV 在两项普通选择题上的外部伤害事件减少。CommonsenseQA 也增加了删项后的纠错，但其完整池准确率下降。AQuA-RAT 的伤害率差区间跨越零，纠错事件从 23 减至 20。Who&When 在 16 条轨迹上多出一次伤害。三项结果支持分别衡量完整池准确率和外部删项稳健性。")
        blocks.append("AQuA-RAT 开发集第 206 题删掉 A 后，单次推理由正确的 D 改选 E，B3 仍选 D。首删和随机单删在这道题上生成了相同菜单。Who&When 的 ww-algorithm_generated-0102 中，组合均值在完整池把 s0006 纠正为标注的 s0002，外层删掉四个错误步骤后又选回 s0006。")
    blocks += ["## 推理预算与泛化","普通选择题均有五个选项。原题读出用一次菜单，完整重排取原序、逆序和循环位移共六种，每项各删一次。全重排对照追加不同的完整排列直到与混合方法的菜单数相同。较大的 Who&When 菜单用两组互补子集覆盖所有候选。"]
    budget=[]
    for ds in TASKS:
        for tag in ("single","perm_mean","mask_mean","delete_mean","combined","full_only","selected_real"):
            r=main[ds,"native",tag]
            budget.append([ds,METHODS.get(tag,tag),r["correct_after"]+"/"+r["n"],f"{r['rescue']} / {r['harm']}",f"{float(r['avg_queries']):.1f}",
                           f"{float(r['avg_forwards']):.1f}",f"{float(r['avg_processed_tokens']):,.0f}",f"{float(r['avg_seconds']):.2f}"])
    blocks += [tab(["原生 KEV","方法","答对数","R / H","均菜单数","均前向次数","均处理 token","均秒数"],budget),
        f"![原生 KEV 在三项任务上的准确率与每题菜单请求数]({prefix+fig_path.name})",
        f"[全部预算档位]({rpath('budgets.csv')}) · [按候选数、长度及原始分差分层]({rpath('strata.csv')}) · [跨普通选择任务直接迁移]({rpath('transfer.csv')}) · [Who&When 按来源五折的折外结果]({rpath('cv.csv')})"]
    blocks += ["## 数据、诊断和复现",
        "CommonsenseQA 与 AQuA-RAT 使用项目过去未评测的官方开发集题目，每项 48 题训练、20 题验证、48 题测试。排除了分别 200、100 道已评测题。AQuA-RAT 另排除 24 道显式跨选项引用、10 道裸 None 选项以及一道选项缺失或重复的题。",
        "Who&When 使用完整输入不超过 8,192 token 的历史队列，选择 40 个不同官方来源任务，每组一条轨迹，按长度分层分为 16/8/16。40 条中有 4 条的官方责任 agent 与标注步骤执行者不同。主表给步骤准确率，另外保留官方角色、步骤和联合命中。五折补充也使用同一历史题库。"+f"[角色、步骤和联合评分]({rpath('official_who.csv')})",
        "三模型固定 BF16 主干、FP32 打分头、温度 1、关闭 TF32，每批一个菜单，原题模板保留稳定选项键。真实删除仅改变菜单。Who&When 的完整轨迹逐字固定。回归读出器按题等权优化带 L2=0.1 的列表式交叉熵。验证集同分时先选查询少的，再按预先登记顺序取第一个。每种方法的推理开销按自身使用的菜单计费。树形模型的分支预填充仅在当前输入池内共用。",
        "范围限于固定探针、简单集成和共享线性读出。未执行第四个模型家族、自适应探针、非线性读出或改答案阈值消融。本轮同预算基线使用全菜单重排均值。小样本的零伤害和配对区间均应随原题数一起解读。",
        f"[数据及版本]({prefix}data_manifest.json) · [探针清单]({prefix}probe_manifest.jsonl) · [原始逐候选 logits]({prefix}responses.jsonl) · [每个探针的赢家和匹配屏蔽分数]({prefix}probe_predictions.jsonl) · [候选特征]({rpath('features.jsonl')}) · [逐题最终预测与分数]({rpath('predictions.jsonl')})",
        f"[曝光、位置和两两共现偏差]({rpath('diagnostics.csv')}) · [训练题按原始排名的特征诊断]({rpath('training_signals.csv')}) · [训练题内特征相关性]({rpath('feature_redundancy.csv')}) · [纠错、伤害及稳定错误案例]({rpath('cases.csv')}) · [完全相同输入重跑]({prefix}precision/exact_repeats.csv) · [匹配删项与排列的数值诊断]({prefix}precision/numerical_summary.csv)",
        f"![三个模型在匹配子菜单上的真实删除与屏蔽偏差]({prefix}matched_residuals.png)",
        "从仓库根目录依次执行以下命令。推理命令使用 Linux、CUDA、已登记的检查点和项目的模型运行环境。每个模型可按 --index 与 --shards 分片。实际每个分片使用的设备、依赖哈希和权重版本记录在 parts/*.model.json 中。",
        "\n".join(["~~~bash","python scripts/choice_response_data.py","python scripts/choice_response_collect.py prepare",
        "for m in native tree ci; do","  python scripts/choice_response_collect.py collect --smoke --model $m --gpu 0",
        "  python scripts/choice_response_collect.py collect --model $m --gpu 0","done",
        "python scripts/choice_response_finish.py","p=results/choice_response_20261201",
        "python scripts/choice_response_precision.py diagnose --responses $p/parts/ci_0_1.jsonl --out $p/ci_audit",
        "python scripts/choice_response_precision.py replay --inputs $p/inputs.jsonl --flips $p/ci_audit/ci_flips.jsonl --out $p/precision --gpu 0",
        "python scripts/choice_response_report.py","~~~"])]
    general=[]
    for r in rows(analysis/"transfer.csv"):
        if r["model"]=="native" and r["reference"]=="single" and r["method"] in ("B2","B3","B4"):
            general.append([r["source"]+" → "+r["target"],r["method"],r["n"],f"{r['correct_before']} → {r['correct_after']}",
                            f"{r['rescue']} / {r['harm']}",f"{pct(r['net_gain'],True)} [{pct(r['gain_ci_lo'],True)}, {pct(r['gain_ci_hi'],True)}]"])
    for r in rows(analysis/"cv.csv"):
        if r["model"]=="native" and r["reference"]=="single" and r["method"] in ("B2","B3","B4"):
            general.append(["Who&When 五折折外",r["method"],r["n"],f"{r['correct_before']} → {r['correct_after']}",
                            f"{r['rescue']} / {r['harm']}",f"{pct(r['net_gain'],True)} [{pct(r['gain_ci_lo'],True)}, {pct(r['gain_ci_hi'],True)}]"])
    insert_at=blocks.index("## 数据、诊断和复现")
    blocks[insert_at:insert_at]=["原生 KEV 的跨任务结果直接沿用来源任务的标准化和权重。Who&When 的补充结果每折按完整来源组留出八题，其余 32 题用于拟合。区间以已产生的折外预测为条件。",
            tab(["迁移方向或评估","方法","题数","原题→评分器答对数","R / H","净差百分点 [95% 区间]"],general)]
    details=[]
    source={(r["dataset"],r["qid"]):r for r in map(json.loads,(out/"inputs.jsonl").read_text(encoding="utf8").splitlines())}
    cases=rows(analysis/"cases.csv")
    for ds in TASKS[:2]:
        for kind,title in (("rescue","纠错"),("harm","伤害"),("stable_wrong","持续选错")):
            case=next((r for r in cases if (r["dataset"],r["model"],r["method"],r["category"])==(ds,"native","selected_real",kind)),None)
            if case is None:
                continue
            r=source[ds,case["qid"]]
            options={o["id"]:" ".join(o["text"].split()).replace("|","／") for o in r["candidates"]}
            describe=lambda k: k+"（"+options[k]+"）"
            details.append([ds,title,r["qid"]," ".join(r["evidence"].split()).replace("|","／"),
                            describe(case["from"]),describe(case["to"]),describe(case["gold"])])
    insert_at=blocks.index("## 数据、诊断和复现")
    blocks[insert_at:insert_at]=["## 逐题复核示例","每项任务、每种转移各取记录顺序中的首例。表中保留原题语言和官方答案。",tab(["任务","转移","题号","题干","原答案","增强答案","官方答案"],details)]
    sensitivity={}
    with (analysis/"predictions.jsonl").open(encoding="utf8") as f:
        for s in map(json.loads,f):
            if (s["dataset"],s["model"],s["condition"])==("AQuA-RAT","native","full") and s["qid"] not in ("1","204"):
                bucket=sensitivity.setdefault(s["method"],[0,0])
                bucket[0]+=int(s["prediction"] in s["gold"])
                bucket[1]+=1
    counts=lambda m:"/".join(map(str,sensitivity[m]))
    blocks.insert(blocks.index("## 数据、诊断和复现"),
        "事后核算上表两道数学题发现，官方标注均与题干算术冲突。第 1 题是 900 × 0.6 ÷ 60 = 9 英里/分钟，第 204 题是 100 ÷ (0.25 × 0.5) = 800 人，两题选项均不含算出的答案。"
        +f"保留官方主表，单独剔除这两题后，原生 KEV 单次答对 {counts('single')}，B2 屏蔽为 {counts('B2')}，验证选定的 B3 为 {counts('selected_real')}，同查询数重排为 {counts('perm_equal_selected_real')}。这是对所列案例的事后检查，其余题未做全面人工重标。")
    numeric=[r for r in rows(out/"precision/numerical_summary.csv") if r["scope"]=="original_pools" and r["contrast"]=="delete"]
    repeats=rows(out/"precision/exact_repeats.csv")
    diagnostic_table=[[r["dataset"],MODELS[r["model"]],r["questions"],r["matched_pairs"],
        f"{float(r['median_max_abs_log_residual']):.3g}",f"{float(r['p95_max_abs_log_residual']):.3g}",r["flips"]] for r in numeric]
    findings=["## 真实重跑与单纯屏蔽的差距",
        f"正式批次共 {len(repeats)} 次独立重复输入，最大的原始 logit 差为 {max(float(r['raw_max_shift']) for r in repeats):.4g}。下表取各题原始完整池的内部删项，逐个子菜单计算幸存候选中最大的绝对 log 概率残差。翻转比较同一子菜单上 M 和 D 的赢家。",
        tab(["数据集","模型","题数（全划分）","匹配菜单","残差中位数","残差 P95","赢家翻转数"],diagnostic_table)]
    fp32=out/"precision/ci_fp32_summary.json"
    if fp32.exists():
        z=json.loads(fp32.read_text(encoding="utf8"))
        findings.append(f"Amit CI 的完整排列及匹配删项合计触发 {z['flagged']} 对超出重复噪声的 BF16 赢家翻转。冻结抽样选中 {z['selected']} 对，FP32 完整复跑 {z['tested']} 对，其中仍翻转 {z['flips_persist']} 对。"
                        +f"[精度复核清单]({prefix}precision/ci_fp32_manifest.json) · [逐对 FP32 分数]({prefix}precision/ci_fp32_pairs.jsonl)")
    insert_at=blocks.index("## 数据、诊断和复现")
    blocks[insert_at:insert_at]=findings
    digests=json.loads((out/"run_digests.json").read_text(encoding="utf8"))
    measured=digests["audit"]["measured_bulk_totals"]
    n_menus=sum(int(v["real_menu_evaluations_including_repeats"]) for v in measured.values())
    blocks.insert(blocks.index("## 数据、诊断和复现")+1,
        f"三种模型的正式采集合计执行 {n_menus:,} 次菜单推理，含相同输入重复试验。每种模型有 {int(measured['native']['distinct_input_pools'])} 个不同的有序输入池。等价的外层菜单合并计算，部署成本单独记到相应方法。所有登记题目及适用条件都有完整结果。备用设备在预检时禁止计算，一次树形分片启动时显存不足，均已换卡完成。最终缺失题数为零。Who&When 有一个外层菜单仅剩两个候选，按冻结规则只跑完整排列，缺少子菜单观察的方法使用预定回退。"
        +f"[运行和完整性校验]({prefix}run_digests.json) · [训练／验证冻结的读出器]({prefix}fit/frozen.json)")
    dest=Path(__file__).resolve().parents[1]/"reports/CHOICE_RESPONSE_20261201.md"
    dest.write_text("\n\n".join(blocks)+"\n",encoding="utf8")
    for file in (Path(__file__).resolve(),dest,out/"accuracy_cost.png",out/"matched_residuals.png"):
        digests[str(file.relative_to(dest.parent.parent))]=hashlib.sha256(file.read_bytes()).hexdigest()
    (out/"run_digests.json").write_text(json.dumps(digests,indent=2)+"\n",encoding="utf8")
    print(dest)


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out",type=Path,default=DEFAULT)
    report(ap.parse_args().out)
