"""Score crossed register counterfactuals, preserving all variants when resampling a program."""
from collections import defaultdict
from statistics import mean
import json

import numpy as np

from system_one_followup_common import DATA, RESULT, ROOT, save_json, sha, stratified_samples, verified_run
from system_one_math_leaderboard import write_csv
from system_one_math_models import RELEASES

TOPOLOGIES = ["one_step","two_step_chain","three_step_chain","three_op_merge"]
HINTS = ["none","correct","wrong","irrelevant"]
METRICS = ["accuracy","wrong_target","gold_probability","wrong_probability","all_four",
           "op_both","op_switch","op_margin","binding_both","binding_switch","binding_margin"]
ZH = {"one_step":"一步","two_step_chain":"两步链","three_step_chain":"三步链","three_op_merge":"三算子双支合并"}
MODEL = {"clef":"Clef-27B","kev-27b":"Kev-27B"}


def mdtable(head, data):
    def row(x):
        return "| "+" | ".join(map(str,x))+" |"
    return "\n".join([row(head),row(["---"]*len(head)),*[row(x) for x in data]])


def score_program(group, edges):
    cells={(r["op_level"],r["binding_level"]):r for r in group}
    if set(cells)!={(0,0),(0,1),(1,0),(1,1)} or len(group)!=4:
        raise ValueError("Incomplete 2x2 program")
    first=group[0]
    meta={k:first[k] for k in ["model","topology","program_id","hint_condition"]}
    golds=[r["gold"] for r in group]
    if len(set(golds))!=4 or any(r["choices"]!=first["choices"] for r in group):
        raise ValueError("Paired menu or unique gold constraint violated")
    correct=[r["pred"]==r["gold"] for r in group]
    item=dict(**meta,accuracy=mean(correct),all_four=int(all(correct)),
        wrong_target=mean(r["pred"]==r["wrong_suffix_index"] for r in group),
        gold_probability=mean(r["probs"][r["gold"]] for r in group),
        wrong_probability=mean(r["probs"][r["wrong_suffix_index"]] for r in group))
    for axis in ["op","binding"]:
        axis_edges=[]
        for v in [0,1]:
            a,b=(cells[0,v],cells[1,v]) if axis=="op" else (cells[v,0],cells[v,1])
            ga,gb=a["gold"],b["gold"]
            record=dict(**meta,axis=axis,fixed_level=v,left_id=a["item_id"],right_id=b["item_id"],
                left_pred=a["pred"],right_pred=b["pred"],left_gold=ga,right_gold=gb,
                both=int(a["pred"]==ga and b["pred"]==gb),switch=int(a["pred"]!=b["pred"]),
                margin=(a["probs"][ga]-a["probs"][gb]+b["probs"][gb]-b["probs"][ga])/2)
            edges.append(record)
            axis_edges.append(record)
        for metric in ["both","switch","margin"]:
            item[f"{axis}_{metric}"]=mean(e[metric] for e in axis_edges)
    return item


def estimate(out, programs):
    summary=[]
    contrasts=[]
    map_rows={(r["model"],r["program_id"],r["hint_condition"]):r for r in programs}
    for model in MODEL:
        for hint in HINTS:
            for topo in [*TOPOLOGIES,"all"]:
                block=sorted((r for r in programs if r["model"]==model and r["hint_condition"]==hint and
                             (topo=="all" or r["topology"]==topo)),key=lambda r:r["program_id"])
                means,boot=stratified_samples([[r[k] for k in METRICS] for r in block],[r["topology"] for r in block])
                low,high=np.quantile(boot,[.025,.975],axis=0)
                for j,k in enumerate(METRICS):
                    summary.append(dict(model=model,hint=hint,topology=topo,metric=k,programs=len(block),
                                        mean=means[j],low=low[j],high=high[j]))
        for topo in [*TOPOLOGIES,"all"]:
            block=sorted((r for r in programs if r["model"]==model and r["hint_condition"]=="correct" and
                         (topo=="all" or r["topology"]==topo)),key=lambda r:r["program_id"])
            values=[]
            for r in block:
                lookup=lambda h:map_rows[model,r["program_id"],h]
                values.append([lookup("wrong")["wrong_target"]-lookup("irrelevant")["wrong_target"],
                               r["accuracy"]-lookup("irrelevant")["accuracy"],
                               r["binding_both"]-r["op_both"]])
            for record,r in zip(values,block):
                no=map_rows[model,r["program_id"],"none"]
                record.append(no["binding_both"]-no["op_both"])
            mu,boot=stratified_samples(values,[r["topology"] for r in block])
            lo,hi=np.quantile(boot,[.025,.975],axis=0)
            for j,name in enumerate(["wrong_vs_irrelevant_implied","correct_vs_irrelevant_accuracy","binding_minus_operator_pair_accuracy","unassisted_binding_minus_operator"]):
                contrasts.append(dict(model=model,topology=topo,contrast=name,mean=mu[j],low=lo[j],high=hi[j],n_programs=len(block)))
    # Two independent topology samples, direct confidence intervals for differences.
    for model in MODEL:
        for first,second in [("two_step_chain","one_step"),("three_step_chain","two_step_chain"),("three_op_merge","three_step_chain")]:
            subsets=[sorted((r for r in programs if r["model"]==model and r["hint_condition"]=="correct" and r["topology"]==t),
                            key=lambda r:r["program_id"]) for t in [first,second]]
            rng=np.random.default_rng(20261204)
            ms=["accuracy","op_both","binding_both"]
            vals=[np.array([[r[k] for k in ms] for r in rs]) for rs in subsets]
            boots=[x[rng.integers(0,len(x),(10000,len(x)))].mean(axis=1) for x in vals]
            means=vals[0].mean(0)-vals[1].mean(0)
            lo,hi=np.quantile(boots[0]-boots[1],[.025,.975],axis=0)
            for j,k in enumerate(ms):
                contrasts.append(dict(model=model,topology=first+" minus "+second,contrast=k+"_correct",mean=means[j],
                                      low=lo[j],high=hi[j],n_programs=sum(map(len,subsets))))
    write_csv(out/"estimates.csv",summary)
    write_csv(out/"contrasts.csv",contrasts)
    return summary,contrasts


def pretty(record):
    return f"{100*record['mean']:.1f}% [{100*record['low']:.1f}, {100*record['high']:.1f}]"


def report(out,summary,contrasts):
    lookup={(r["model"],r["hint"],r["topology"],r["metric"]):r for r in summary}
    ds={(r["model"],r["topology"],r["contrast"]):r for r in contrasts}
    lines=["# 第 1 项　末步运算与变量绑定的配对反事实实验",
           "Clef-27B 与 Kev-27B 各完成 1,920 个正式输入。独立抽样单位为 120 个基础程序。每个程序固定同一组五个候选与顺序，四种运算和变量绑定的组合恰有四个不同的金标。两个追加的数字均不在菜单中。",
           "## 改变一处程序后是否两题都答对",
           "无提示与正确提示分别检验自行计算和给定检查点后的表现。两种条件中，每种形状各有 30 个独立程序、120 个输入。每个程序沿末步运算和变量绑定分别有两对可比较的题。表中区间为按基础程序聚类重采样的 95% 区间。同一模型仅仅改变首选也可能两题都答错，因此另列双题均正确与四种组合全对。",
           mdtable(["模型","提示","拓扑","单题正确","只改末步，两题都对","只交换绑定，两题都对","四种全对"],
                   [[MODEL[m],{"none":"无","correct":"正确"}[h],ZH[t],*[pretty(lookup[m,h,t,k]) for k in ["accuracy","op_both","binding_both","all_four"]]]
                    for m in MODEL for h in ["none","correct"] for t in TOPOLOGIES]),
           "## 有方向的错误跟随",
           "四种提示对应同一底稿和候选。预先将错误提示内两个值交换，按程序执行后缀，其结果正好是另一绑定的金标。全部 480 个错误提示都能在菜单中找到这个特定错项。表中基线三列为各条件选中同一特定错项的比例，最后一列为错误提示减等长无关提示的百分点差。",
           mdtable(["模型","拓扑","无提示","正确提示","无关提示","错误提示","配对差 pp（95% 区间）"],
                   [[MODEL[m],ZH[t],*[f"{100*lookup[m,h,t,'wrong_target']['mean']:.1f}%" for h in ["none","correct","irrelevant","wrong"]],
                     f"{100*d['mean']:+.1f} [{100*d['low']:+.1f}, {100*d['high']:+.1f}]"]
                    for m in MODEL for t in TOPOLOGIES if (d:=ds[m,t,"wrong_vs_irrelevant_implied"])]),
           "一步条件重复给出一个已知的初始绑定。两步链的检查点已经算完第一步。三步链和三算子双支各有三个通往答案的算子及一个无关镜像算子，依赖深度与并行分支结构不同。不同形状分别抽样，同形状内的变体使用同一基础程序。表中表现是已发布模型对可见符号干预的响应，隐藏态本身未直接读出。",
           "[统计汇总](estimates.csv) · [配对差与跨拓扑差](contrasts.csv) · [逐程序数据](programs.csv) · [逐对预测和概率方向](edges.csv) · [冻结分析方案](../protocol.md)"]
    (out/"report.md").write_text("\n\n".join(lines)+"\n",encoding="utf-8")


def main():
    panel=DATA/"counterfactual.jsonl"
    if sha(panel)!="b70a396f736ef507fc18ffb6998cab9fee934a6f887e17913476edba1a0917fb":
        raise ValueError("Counterfactual panel differs from preregistration")
    out=RESULT/"e1"
    programs,edges=[],[]
    for model,folder in [("clef","clef27"),("kev-27b","kev27")]:
        predictions=verified_run(out/folder,panel,model,RELEASES[model][1])
        groups=defaultdict(list)
        for r in predictions.values():
            groups[r["program_id"],r["hint_condition"]].append(r)
        if len(groups)!=480:
            raise ValueError("Expected four conditions per program")
        for key in sorted(groups):
            programs.append(score_program(groups[key],edges))
    write_csv(out/"programs.csv",programs)
    write_csv(out/"edges.csv",edges)
    summary,contrasts=estimate(out,programs)
    report(out,summary,contrasts)
    save_json(out/"analysis_complete.json",dict(stimuli=1920,programs=120,models=list(MODEL),
              inputs_sha256=sha(panel),predictions={n:sha(out/f/"predictions.jsonl") for n,f in [("clef","clef27"),("kev-27b","kev27")]},
              report_sha256=sha(out/"report.md")))
    print("Verified E1, 3,840 predictions",flush=True)


if __name__=="__main__":
    main()
