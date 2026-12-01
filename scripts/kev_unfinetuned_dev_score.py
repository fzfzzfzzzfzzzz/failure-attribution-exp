"""Paired development-set scoring for the frozen stock Kev experiments."""
from collections import defaultdict
import random

from kev_recursive_train_data import ROOT
from fa_exp.io import read_json, read_jsonl, sha256_file, write_json, write_jsonl

RUN = ROOT/"results/kev_unfinetuned_dev"
EVAL = RUN/"evaluation"
NAMES = {
    "initial":"初排 Top1", "local_dependency_always":"依赖 · 邻域原文 · 始终选终点",
    "local_temporal_always":"时间 · 邻域原文 · 始终选终点", "local_dependency_guard":"依赖 · 邻域原文 · 无移动保留初排",
    "local_temporal_guard":"时间 · 邻域原文 · 无移动保留初排", "local_dependency_restore_full":"依赖 · 固定局部路径 · 终判读全文",
    "local_temporal_restore_full":"时间 · 固定局部路径 · 终判读全文", "full_dependency_guard":"依赖 · 每轮全文 · 无移动保留初排",
    "full_temporal_guard":"时间 · 每轮全文 · 无移动保留初排", "full_dependency_always":"依赖 · 每轮全文 · 始终选终点",
    "full_temporal_always":"时间 · 每轮全文 · 始终选终点",
    "investigate":"依赖 · 选最值得查的步骤", "joint":"依赖 · 同时考虑追查价值与归责嫌疑",
    "plain":"初排和追查结论 · 全文二选一", "evidence":"初排和追查结论 · 核对采用与纠正",
    "confidence_half":"初排置信度低于 0.5 接受追查结果", "confidence_matched":"初排置信度 · 与证据法等量改判",
    "end_full":"初始 Top3＋终点 · 读全文", "end_path":"初始 Top3＋终点 · 读路径",
    "all_full":"所有到访节点 · 读全文", "all_path":"所有到访节点 · 读路径",
}


def paired(a, b, ids, groups, draws):
    delta = [int(b[i])-int(a[i]) for i in ids]
    gains = sum(d>0 for d in delta)
    harms = sum(d<0 for d in delta)
    grouped = defaultdict(list)
    for d,tid in zip(delta,ids):
        grouped[groups[tid]].append(d)
    counts = [(sum(data),len(data)) for _,data in sorted(grouped.items())]
    samples = []
    for ix in draws:
        tot = sum(counts[j][0] for j in ix)
        n = sum(counts[j][1] for j in ix)
        samples.append(tot/n)
    samples.sort()
    return dict(gains=gains,harms=harms,net=sum(delta),delta_percentage_points=100*sum(delta)/len(ids),
                group_bootstrap_95_pp=[100*samples[len(samples)*25//1000],100*samples[len(samples)*975//1000]])


def main():
    pub = {r["trace_id"]:r for r in read_jsonl(RUN/"public_inputs.jsonl")}
    rows = {r["trace_id"]:r for r in read_jsonl(RUN/"walks/results.jsonl")}
    labs = {r["trace_id"]:r for r in read_jsonl(EVAL/"dev_labels.jsonl")}
    diag = read_json(RUN/"walks/diagnostics.json")
    assert len(rows)==140 and pub.keys()==rows.keys()==labs.keys()
    ids = sorted(pub)
    groups = {i:pub[i]["group_id"] for i in ids}
    ngroups = len(set(groups.values()))
    rng = random.Random(42)
    draws = [rng.choices(range(ngroups),k=ngroups) for _ in range(3000)]
    indiv = []
    for i in ids:
        row = rows[i]
        p = pub[i]
        pred = dict(initial=row["baseline"],**row["predictions"])
        assert set(pred)==set(NAMES) and row["top3"] == p["baseline_ranked"][:3]
        pools = {"initial_top3":row["top3"]}
        for g,arm in (("local","dependency"),("local","temporal"),("full","dependency"),("full","temporal"),
                      ("investigation","investigate"),("investigation","joint")):
            branches = row[g]["branches"][arm]
            paths = [b["path"] for b in branches]
            visited = set().union(*paths)
            ends = {p[-1] for p in paths}
            assert set(row["top3"]) <= visited and len(paths)==len(row["top3"])
            pools[g+"_"+arm] = sorted(visited)
            pools[g+"_"+arm+"_ends"] = sorted(ends)
            if (g,arm)==("full","dependency"):
                pools["end_seed"] = sorted(ends | set(row["top3"]))
        indiv.append(dict(trace_id=i,group_id=groups[i],top3=row["top3"],predictions=pred,
                          gold_steps=labs[i]["gold_steps"],benchmark_gold_steps=labs[i]["benchmark_gold_steps"],pools=pools))
    write_jsonl(EVAL/"paired.jsonl",indiv)
    score = {}
    for field in ("gold_steps","benchmark_gold_steps"):
        judged = {key:{r["trace_id"]:r["predictions"][key] in r[field] for r in indiv} for key in NAMES}
        outside = [r["trace_id"] for r in indiv if not set(r["top3"]).intersection(r[field])]
        methods = {}
        gains_full = [i for i in ids if not judged["initial"][i] and judged["full_dependency_guard"][i]]
        harms_full = [i for i in ids if judged["initial"][i] and not judged["full_dependency_guard"][i]]
        for k in NAMES:
            pair = paired(judged["initial"],judged[k],ids,groups,draws)
            methods[k]=dict(correct=sum(judged[k].values()),rate=sum(judged[k].values())/len(ids),**pair,
                            outside_top3=sum(judged[k][i] for i in outside),
                            retained_original_gains=sum(judged[k][i] for i in gains_full),
                            blocked_original_harms=sum(judged[k][i] for i in harms_full))
        coverage = {key:sum(bool(set(r["pools"][key]).intersection(r[field])) for r in indiv)
                    for key in indiv[0]["pools"]}
        size_matched = {}
        for route in ("full_dependency","full_temporal","investigation_investigate","investigation_joint"):
            hits = defaultdict(int)
            for r in indiv:
                pathset = set(r["pools"][route])
                static = set(pub[r["trace_id"]]["baseline_ranked"][:len(pathset)])
                gold = set(r[field])
                path_ok,static_ok = bool(gold & pathset),bool(gold & static)
                hits["static_covered"] += static_ok
                hits["path_covered"] += path_ok
                hits["only_path"] += path_ok and not static_ok
                hits["only_static"] += static_ok and not path_ok
            size_matched[route] = dict(hits)
        comps = {}
        for a,b in (("end_full","all_full"),("end_path","all_path"),("end_full","end_path"),("all_full","all_path"),
                    ("full_dependency_guard","investigate"),("full_dependency_guard","joint"),
                    ("full_dependency_guard","evidence"),("confidence_matched","evidence"),
                    ("full_dependency_guard","full_temporal_guard")):
            comps[a+"__"+b]=paired(judged[a],judged[b],ids,groups,draws)
        score[field]=dict(outside=len(outside),methods=methods,coverage=coverage,comparisons=comps,
                          same_candidate_count=size_matched)
    length=lambda a: (len(a),sum(a)/len(a),max(a))
    summary=dict(traces=len(ids),groups=ngroups,model=read_json(RUN/"public_manifest.json")["model_revision"],
                 metrics=score,
                 different_pool=sum(r["pools"]["full_dependency"]!=r["pools"]["end_seed"] for r in indiv),
                 no_move=sum(all(len(b["path"])==1 for b in r["full"]["branches"]["dependency"]) for r in rows.values()),
                 visited_size_n_mean_max=length([len(r["pools"]["full_dependency"]) for r in indiv]),
                 labels_differ=sum(set(r["gold_steps"])!=set(r["benchmark_gold_steps"]) for r in indiv),
                 group_interval="3,000 bootstrap samples, 66 entire task groups resampled with replacement; trace-weighted delta; seed 42",
                 score_sources={str(f.relative_to(RUN)):sha256_file(f) for f in
                                (RUN/"public_inputs.jsonl",RUN/"walks/results.jsonl",EVAL/"dev_labels.jsonl",RUN/"walks/diagnostics.json")})
    tuned = read_json(EVAL/"matched_tuned_control.json")
    assert set(tuned["per_trace"]) == set(ids)
    interaction = {}
    for fld in ("gold_steps","benchmark_gold_steps"):
        interaction[fld] = {}
        for arm in ("dependency","temporal"):
            z,ft = {},{}
            for r in indiv:
                i=r["trace_id"]; t=tuned["per_trace"][i]; target=set(r[fld])
                z[i]=int(r["predictions"]["full_"+arm+"_guard"] in target)-int(r["predictions"]["initial"] in target)
                ft[i]=int(t["final"][arm] in target)-int(t["baseline"] in target)
            delta=paired(ft,z,ids,groups,draws)
            interaction[fld][arm] = dict(stock_net=sum(z.values()),tuned_net=sum(ft.values()),
                                         difference_pp=delta["delta_percentage_points"],ci95_pp=delta["group_bootstrap_95_pp"])
    summary["interaction"] = interaction
    write_json(EVAL/"summary.json",summary)
    lines=["# 原版 Kev 在开发集上的多轮失败归因实验","",
           "固定正式开发集的 140 条轨迹和 66 个任务组。模型使用公开发布的 Kev-4B 权重、适配器和原生选择头（zs_unmerged，BF16）。每条轨迹的初始排名、三支路径、局部比较、证据指针和终判均来自该模型。初排使用项目冻结的原始输入，全文追查提供任务与完整公开步骤。","",
           "下表的严格口径要求步骤与执行者同时匹配，与之前训练实验的接受规则一致。基准口径接受原数据集列出的任何责任步骤。63 条开发轨迹在两种口径下的可接受步骤集合有差异。错→对和对→错均相对同一个原版 Kev 初排第一名。","",
           "| 方法 | 严格正确 / 140 | 错→对 | 对→错 | 严格 Top3 外追回 / 39 | 基准步骤正确 / 140 | 基准错→对 | 基准对→错 |",
           "|---|---:|---:|---:|---:|---:|---:|---:|"]
    s,b = score["gold_steps"],score["benchmark_gold_steps"]
    for k,n in NAMES.items():
        a,z=s["methods"][k],b["methods"][k]
        lines.append(f"| {n} | {a['correct']} | {a['gains']} | {a['harms']} | {a['outside_top3']} | {z['correct']} | {z['gains']} | {z['harms']} |")
    lines += ["","## 初排前三以外的责任步骤","",
              "下面每列按轨迹去重。同一条轨迹可以依次进入选项、被实际走到、留在终点，最终被判对。","",
              "| 每轮读全文的路由 | Top3 已覆盖 | 初排 Top3 外 | 进入选项 | 走到 | 留在终点 | 最终追回 |",
              "|---|---:|---:|---:|---:|---:|---:|"]
    for arm,label in (("full_dependency","依赖 · 原嫌疑度"),("full_temporal","时间相邻 · 原嫌疑度"),
                      ("investigation_investigate","依赖 · 值得查"),("investigation_joint","依赖 · 值得查且可疑")):
        d=diag["funnels"]["gold_steps"][arm]
        lines.append(f"| {label} | {s['coverage']['initial_top3']} | {d['outside']} | {d['offered']} | {d['visited']} | {d['endpoint']} | {d['final_correct']} |")
    lines += ["","为区分扩大候选数量与沿路径挑选候选的作用，用同一份初排做数量匹配检查。每条路径并集有 K 个不同步骤时，直接取该轨迹初排前 K 个，再比较可覆盖的严格标注。K 来自已经完成的路径，这个对照只比较同样大小的候选集合。","",
              "| 路由 | 初排 TopK 覆盖 | 路径覆盖 | 仅路径覆盖 | 仅初排 TopK 覆盖 |","|---|---:|---:|---:|---:|"]
    for arm,label in (("full_dependency","依赖 · 原嫌疑度"),("full_temporal","时间相邻 · 原嫌疑度"),
                      ("investigation_investigate","依赖 · 值得查"),("investigation_joint","依赖 · 值得查且可疑")):
        h=s["same_candidate_count"][arm]
        lines.append(f"| {label} | {h['static_covered']} | {h['path_covered']} | {h['only_path']} | {h['only_static']} |")
    lines+=["","## 关键配对差值","",
            "以每条轨迹为计分单位。95% 区间按整个任务组有放回抽样 3,000 次，衡量同任务多条轨迹相关时的波动。各区间均为探索性开发集估计。","",
            "| 严格口径 | 净增条数 | 净增百分点 | 任务组自助法 95% 区间（百分点） |","|---|---:|---:|---:|"]
    for k in ("full_dependency_guard","full_temporal_guard","investigate","joint","evidence","all_full","all_path"):
        r=s["methods"][k];lo,hi=r["group_bootstrap_95_pp"]
        lines.append(f"| {NAMES[k]} 对初排 | {r['net']:+d} | {r['delta_percentage_points']:+.1f} | [{lo:+.1f}, {hi:+.1f}] |")
    for key in ("end_full__all_full","end_path__all_path","end_full__end_path","all_full__all_path"):
        l,h=key.split("__")
        r=s["comparisons"][key];lo,hi=r["group_bootstrap_95_pp"]
        lines.append(f"| {NAMES[l]} → {NAMES[h]} | {r['net']:+d} | {r['delta_percentage_points']:+.1f} | [{lo:+.1f}, {hi:+.1f}] |")
    lines += ["","每次比较采用相同任务、候选顺序、原生返回和停止规则。路径大小随数据变化，路径覆盖率反映允许最终在访问候选中理想挑选时的上限。开发集含既往用于提示词选择的样本。","",
              "[逐例输出](paired.jsonl) · [机器可读汇总](summary.json) · [路径与证据分解](../walks/diagnostics.json) · [推断重放核验](../walks/audit.json)",""]
    (EVAL/"walk_results.md").write_text("\n".join(lines),encoding="utf-8")


if __name__=="__main__":
    main()
