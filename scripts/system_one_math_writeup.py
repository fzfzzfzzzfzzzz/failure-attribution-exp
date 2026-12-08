"""Render the Chinese benchmark report after validated predictions have been aggregated."""
import csv
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean, median

import numpy as np

from system_one_math_overview import DATA, ROOT, label

OUT=Path("reports/SYSTEM_ONE_MATH_BENCHMARK_20261203.md")
REL="../results/system_one_math_20261203"
def csvs(path):
    return list(csv.DictReader(path.open(encoding="utf-8-sig"))) if path.is_file() else []
def read(path):
    return [json.loads(line) for line in path.read_bytes().splitlines() if line.strip()]
def pct(x):
    return f"{100*float(x):.1f}%"
def pp(x):
    return f"{100*float(x):+.1f}"
def ci(r):
    return f"{pp(r['ci_low'])} 至 {pp(r['ci_high'])}"
def table(header, body):
    return "\n".join(["| "+" | ".join(header)+" |","|"+"|".join("---" for _ in header)+"|"]+["| "+" | ".join(map(str,r))+" |" for r in body])
def leader(rank,panel):
    return sorted([r for r in rank if r["panel"]==panel and r["condition"]=="official" and r["family"]=="decision"],key=lambda r:-float(r["macro_accuracy"]))
def win(r):
    return f"{sum(x['gold']==x['pred'] for x in r)}/{len(r)}"
def main():
    rank=csvs(ROOT/"rankings/rankings.csv")
    comp=csvs(ROOT/"rankings/paired_rankings.csv")
    controls=csvs(ROOT/"rankings/backbone_pairs.csv")
    domains=csvs(ROOT/"rankings/domains.csv")
    data=json.loads((ROOT/"analysis/runs.json").read_bytes())
    modelrows={}
    for row in data["selected"]["main"]:
        model,mode,loop=row["arm"]
        modelrows[model,mode]=read(Path(row["analysis_file"]))
    core=[r for r in leader(rank,"core") if not r["model"].startswith("lev-")]
    small=[r for r in leader(rank,"compact") if not r["model"].startswith("lev-")]
    if len(core)<2:raise ValueError("Incomplete core ranking")
    top,runner=core[:2]
    pair=next(r for r in comp if r["panel"]=="core" and r["family"]=="decision" and r["condition"]=="official" and
              {r["left"].split("/")[0],r["right"].split("/")[0]}=={top["model"],runner["model"]})
    sign=1 if pair["right"].split("/")[0]==top["model"] else -1
    bounds=sorted([sign*float(pair[k]) for k in ("ci_low","ci_high")])
    obs=(f"在十个原生数学选择题基准的 {top['n']} 道共同题上，**{label(top['model'])} 的宏平均准确率最高，为 {pct(top['macro_accuracy'])}**"
         f"（{top['correct']}/{top['n']}）。{label(runner['model'])} 为 {pct(runner['macro_accuracy'])}。同题相差 {abs(100*float(pair['macro_delta'])):.1f} 个百分点，"
         f"按基准分层的配对 95% 区间为 [{pp(bounds[0])}, {pp(bounds[1])}] 个百分点。")
    if bounds[0]<=0<=bounds[1]:obs+=" 这批题尚不能可靠区分前两名。"
    lines=["# 开源 System One 模型的数学推理能力","2026 年 12 月 3 日 · 官方公开权重 · 零样本探索性评测",obs,
           "在全部 320 道原生数学题上，Kev 从 4B 的 178 题升至 9B 的 207 题，27B 答对 209 题。SanSi-2.6B 的同一组权重从第 1 轮的 122 题升至第 6 轮的 196 题，第 8 轮降至 185 题。对中间推理状态，SanSi 提供逐轮观测，Kev 的受控任务则能测出给定正确中间值后还能完成几步。",
           "## 1　原生数学排行榜与模型规模",
           "核心面板在十个基准各抽取 32 道原生数学选择题，共 320 题。一道 MMLU-Pro 题超出 Laya 的原生输入限制，所以跨模型统一排名使用 319 题，再对十个基准等权平均。本节的配对差也基于这 319 题。第 5 节的底座对照使用每对模型共同完成的题。机会校正准确率考虑每道题的选项数。NLL、Brier、ECE 数值越低，分别表示对正确项赋予的概率越高、整体概率预测越准、分箱校准误差越小。",
           table(["发布模型","共同题答对数","宏平均","机会校正准确率","NLL","Brier","ECE"],[
               [label(r["model"]),f"{r['correct']}/{r['n']}",pct(r["macro_accuracy"]),pct(r["chance_adjusted"]),f"{float(r['nll']):.3f}",f"{float(r['brier']):.3f}",f"{float(r['ece']):.3f}"] for r in core])]
    if {r["model"] for r in small}!={r["model"] for r in core}:
        lines+=["覆盖较广的小面板每科固定 4 题。其与上表分别排序，一次答错即可改变 2.5 个百分点。",
                table(["模型","小面板答对数","宏平均"],[[label(r["model"]),f"{r['correct']}/{r['n']}",pct(r["macro_accuracy"])] for r in small])]
    for a,b in [("kev-0.8b","kev-4b"),("kev-4b","kev-9b"),("kev-9b","kev-27b"),("clef-flash","clef"),("kev-9b","clef-flash"),("kev-27b","clef"),("kev-4b","jeva-4b")]:
        vv=[r for r in comp if r["panel"]=="core" and r["condition"]=="official" and r["family"]=="decision" and
            {r["left"].split("/")[0],r["right"].split("/")[0]}=={a,b}]
        if not vv:continue
        r=vv[0];sgn=1 if r["right"].split("/")[0]==b else -1
        lo,hi=sorted(sgn*float(r[k]) for k in ("ci_low","ci_high"))
        lines.append(f"- {label(a)} → {label(b)} 的宏平均变化为 {pp(sgn*float(r['macro_delta']))} 个百分点，配对 95% 区间 [{pp(lo)}, {pp(hi)}]。")
    lines+=["统计单位是题目。区间为单项比较的百分位配对 bootstrap，种子 20261203，10,000 次；未作多重比较校正。参数量、骨干代际、数据、读出头和训练方法同时变化。Kev-27B 使用发布的 v1 适配器和 Qwen3.8-27B 指令底座，较小 Kev 使用对应 Qwen3.5-Base。"
            f" [各档配对差]( {REL}/rankings/paired_rankings.csv) · [模型、精确版本、实现与训练数据调查](SYSTEM_ONE_MATH_MODELS.md)".replace("]( ","]("),
            "## 2　子领域、开放题改选与非数学对照",
            f"![各基准共同题准确率]({REL}/analysis/native_domains.png)",
            "原生数学包括 MathQA、AQuA-RAT、MMLU 的小学、高中、大学数学、抽象代数及高中统计、MMLU-Pro 数学、SAT Math 和 TAL 英文竞赛题。TAL 等提供原生难度标签的题按标签分层。图中同列各模型的题目与答案顺序相同。"]
    per=sorted([r for r in domains if r["panel"]=="core" and r["family"]=="decision" and r["model"]==top["model"]],key=lambda r:float(r["accuracy"]))
    if per:lines.append(f"{label(top['model'])} 在 {per[-1]['benchmark']} 答对 {per[-1]['correct']}/{per[-1]['n']}，在 {per[0]['benchmark']} 答对 {per[0]['correct']}/{per[0]['n']}。每科约 32 题，分科次序对个别题较敏感。")
    matched={m:{r["benchmark"]:r for r in domains if r["panel"]=="core" and r["family"]=="decision" and r["model"]==m}
             for m in ("clef-flash","kev-9b")}
    left,right=matched["clef-flash"],matched["kev-9b"]
    if left.keys()==right.keys() and left:
        compare=sorted(left,key=lambda d:int(left[d]["correct"])-int(right[d]["correct"]))
        low,high=compare[0],compare[-1]
        lines.append(f"同为约 9B 的发布模型，Clef-Flash 和 Kev-9B 在 {high} 分别答对 {left[high]['correct']}/{left[high]['n']} 与 {right[high]['correct']}/{right[high]['n']}；在 {low} 分别为 {left[low]['correct']}/{left[low]['n']} 与 {right[low]['correct']}/{right[low]['n']}。这两个基准是按两模型观察到的答对数差选出的两端，供定位题型差异。")
    difficulty=[]
    for model in ["kev-0.8b","kev-4b","kev-9b","kev-27b","clef-flash","clef"]:
        original=[r for r in modelrows.get((model,"decision"),[]) if r["variant"]=="original"]
        tal=[r for r in original if r["benchmark"]=="TAL-SCQ5K-EN"]
        pro=[r for r in original if r["benchmark"]=="MMLU-Pro-Math"]
        if len(tal)==len(pro)==32:
            levels=[[r for r in tal if str(r.get("difficulty"))==v] for v in ("0","1","2","4")]
            difficulty.append([label(model),win(pro)]+[win(cell) for cell in levels])
    if difficulty:
        lines+=["规模系列另按 MMLU-Pro 数学和竞赛原生难度拆开。下表使用这几档模型均完成的原始 32 题。TAL 的难度 2、4 在冻结样本中各只有两题，难度 3 没有入样。",
                table(["模型","MMLU-Pro 数学","TAL 难度 0","难度 1","难度 2","难度 4"],difficulty)]
    groups=defaultdict(dict)
    for (m,mode),rs in modelrows.items():
        if mode!="decision":continue
        for name in ("GSM8K-MC","CommonsenseQA","Who&When-Pro"):
            block=[x for x in rs if x["benchmark"]==name and x["variant"]=="original"]
            groups[m][name]=win(block) if block else "—"
    lines+=["补充面板给出答对数及实际覆盖量。GSM8K-MC 是固定候选的辨别任务，干扰项取自前序值、末步运算或操作数；其成绩只能用于相同菜单的比较。Who&When-Pro 使用单一可接受步骤的既有开发轨迹。",
            table(["模型","GSM8K-MC","CommonsenseQA","Who&When-Pro"],[[label(m),g["GSM8K-MC"],g["CommonsenseQA"],g["Who&When-Pro"]] for m,g in sorted(groups.items())]),
            f"[完整分领域与难度结果]({REL}/analysis/main/strata.csv) · [题集来源、筛选与候选构造](SYSTEM_ONE_MATH_DATA_20261203.md)",
            "## 3　依赖深度与 Oracle 中间状态",
            "复用 D1–D3 的寄存器程序，以及 D46 的链与多分支 DAG。深度指影响所问寄存器的最长依赖路径。按程序独立重算终值，只向模型提供冻结题面。下表是本轮 D46 原题在无干预时的答对数；各格给出实测分母，便于核对小面板和核心面板的覆盖差异。"]
    depth_cells=[("chain",1),("chain",2),("chain",4),("chain",8),("dag",2),("dag",4)]
    depth_table=[]
    for (m,mode),rs in sorted(modelrows.items()):
        if mode!="decision":
            continue
        originals=[r for r in rs if r["benchmark"]=="RegisterMod10-D46" and r["variant"]=="original"]
        if originals:
            cells=[[r for r in originals if (r["shape"],r["depth"])==cell] for cell in depth_cells]
            depth_table.append([label(m)]+[win(cell) if cell else "—" for cell in cells])
    lines+=[table(["模型","链深1","链深2","链深4","链深8","DAG 深2","DAG 深4"],depth_table),
            "例如 Kev-4B 在链深 1 答对 12/12，链深 8 仅 2/12。同为深度 2，链式答对 5/12，各分支合并后为 0/12。深度没有完全刻画所需运算数和状态维护的负担。",
            f"![D46 链的依赖深度、准确率、平均预测置信度与相对时延]({REL}/analysis/controlled_depth.png)",
            "图中每个深度使用同一批 12 道无干预链题。右图把各模型的单题 P50 除以该模型深度 1 的 P50，以便观察同一协议内的变化。只有批时延的模型在右图中留空。",
            "在下表的 Oracle 对照中，每格依次列出正确中间状态和等长无关状态的答对数，两者使用完全相同的题。"]
    arm27={m:{r["item_id"]:r for r in modelrows.get((m,"decision"),[]) if r["group"]=="controlled" and r["variant"]=="original"}
           for m in ["clef","kev-27b"]}
    ids=sorted(arm27["clef"].keys() & arm27["kev-27b"].keys())
    if len(ids)==120:
        block=defaultdict(list)
        outcomes=[]
        for i,q in enumerate(ids):
            c,k=arm27["clef"][q],arm27["kev-27b"][q]
            block[c["benchmark"],c["shape"],c["depth"]].append(i)
            outcomes.append(dict(item_id=q,clef=c["pred"],kev=k["pred"],gold=c["gold"]))
        delta=np.array([int(r["clef"]==r["gold"])-int(r["kev"]==r["gold"]) for r in outcomes])
        rng=np.random.default_rng(20261203)
        low,high=np.quantile(np.mean([delta[rng.choice(ix,(10000,len(ix)))].mean(1) for ix in block.values()],axis=0),[.025,.975])
        counts=[sum(r[m]==r["gold"] for r in outcomes) for m in ("clef","kev")]
        (ROOT/"analysis/scale27_controlled_pair.json").write_text(json.dumps(dict(seed=20261203,draws=10000,
            strata=["benchmark","shape","depth"],delta=float(delta.mean()),ci95=[low,high],items=outcomes),indent=2),encoding="utf-8")
        lines.insert(-1,f"两种 27B 模型的次序随任务反转。在 120 道无提示的寄存器原题上，Clef-27B 答对 {counts[0]} 题，Kev-27B 答对 {counts[1]} 题。从 Kev 换为 Clef 改对 {sum(delta>0)} 题、改错 {sum(delta<0)} 题，相差 {pp(delta.mean())} 个百分点。按题源、形状和深度分层，同题 bootstrap 10,000 次的 95% 区间为 [{pp(low)}, {pp(high)}]。 [120 道逐题配对]({REL}/analysis/scale27_controlled_pair.json)")
    body=[]
    for (m,mode),rs in sorted(modelrows.items()):
        if mode!="decision":continue
        vals=[]
        for shape,rem in [("chain",1),("chain",2),("dag",1),("dag",2)]:
            ors=[r for r in rs if r["benchmark"]=="RegisterMod10-D46" and r["variant"]=="oracle" and r["shape"]==shape and r["remaining_steps"]==rem]
            irr={r["base_id"]:r for r in rs if r["benchmark"]=="RegisterMod10-D46" and r["variant"]=="irrelevant" and r["shape"]==shape and r["remaining_steps"]==rem}
            ors=[r for r in ors if r["base_id"] in irr]
            vals.append(f"{win(ors)} · {win([irr[r['base_id']] for r in ors])}" if ors else "—")
        if vals!=["—"]*4:body.append([label(m)]+vals)
    lines+=[table(["模型","链余1步","链余2步","DAG 余1层","DAG 余2层"],body),
            "本轮 Kev-27B 在剩一步的链上，正确状态、等长无关状态和等长错误状态分别得到 12/12、5/12、0/12；剩一层的 DAG 分别为 8/8、4/8、2/8。即便给出正确状态，剩两步链也只答对 4/8，剩两层 DAG 为 0/4。可直接观察到它既会使用给定状态，又受剩余计算长度与结构限制。",
            "Clef-27B 在剩一步链的三种提示下分别答对 11/12、3/12、2/12，在剩一层 DAG 上分别为 8/8、1/8、1/8。给正确状态后，剩两步链为 4/8，剩两层 DAG 为 0/4。",
            f"事后按程序重新执行错误中间状态，可以算出沿该状态继续计算会得到的特定错误答案。44 个干预切面中，有 19 个把这个数字列为候选，涉及 12 道基础题。其中只剩一步的 9 个切面，Kev-27B 在错误提示下 9/9 选择这个数字，无关提示下为 5/9，无提示为 4/9，正确提示下为 0/9。结论限于候选项中确有该值的这些切面。 [各模型、切面分母和定向错答次数]({REL}/analysis/main/oracle_counterfactual.csv)",
            "历史同题复算中，给出正确状态后剩两步的 40 道链题，Kev-4B、9B、27B 各答对 6、8、24 道。剩一步则各答对 34、40、40 道。27B 能继续完成部分两步链；深度 4 的分支 DAG 剩两层时，27B 在正确、错误、无关提示下均为 6/20。这里同时改变了剩余运算数量及分支结构。",
            f"[无干预的深度—准确率、置信度与延迟曲线]({REL}/analysis/main/report.md) · [正确、错误、无关及无干预的配对区间]({REL}/analysis/main/oracle_pairs.csv) · [各模型实际 token 等长核对]({REL}/analysis/main/oracle_lengths.csv) · [历史分层对照](SYSTEM_ONE_D4_D6_20261203.md)",
            "## 4　SanSi 循环次数与原始 Ouro",
            "同一组权重的前向可读取第 1 至 8 轮概率。下表按原生数学原题计数。小面板和核心面板分别完整时才列入；两者嵌套。"]
    loop_rows=[]
    loop_notes=[]
    for (m,mode),rs in sorted(modelrows.items()):
        if not rs or not rs[0].get("loop_probabilities"):continue
        idx={r["item_id"]:r for r in rs}
        for basename in ["compact","core"]:
            ids=[r["item_id"] for r in read(DATA/(basename+".jsonl")) if r["group"]=="native_math" and r["variant"]=="original"]
            if not set(ids)<=idx.keys():continue
            steps=len(idx[ids[0]]["loop_probabilities"])
            nums=[sum(int(np.argmax(idx[q]["loop_probabilities"][i])==idx[q]["gold"]) for q in ids) for i in range(steps)]
            loop_rows.append([label(m),len(ids)]+nums+["—"]*(8-steps))
            if basename=="core" and m.startswith("sansi-"):
                delta=np.array([int(np.argmax(idx[q]["loop_probabilities"][-1])==idx[q]["gold"])-
                                int(np.argmax(idx[q]["loop_probabilities"][0])==idx[q]["gold"]) for q in ids])
                strata=defaultdict(list)
                for i,q in enumerate(ids):strata[idx[q]["benchmark"]].append(i)
                rng=np.random.default_rng(20261203)
                lo,hi=np.quantile(np.mean([delta[rng.choice(g,(10000,len(g)))].mean(1) for g in strata.values()],axis=0),[.025,.975])
                best="、".join(str(i+1) for i,x in enumerate(nums) if x==max(nums))
                loop_notes.append(f"{label(m)} 在 {len(ids)} 题上从 L1 到 L8 改对 {(delta>0).sum()} 题、改错 {(delta<0).sum()} 题，净变化 {pp(delta.mean())} 个百分点，配对 95% 区间 [{pp(lo)}, {pp(hi)}]。本组观测最高在第 {best} 轮。")
    lines+=[table(["模型","题数"]+[f"L{i}" for i in range(1,9)],loop_rows),
            *loop_notes,
            f"![循环预算与数学准确率]({REL}/analysis/loop_accuracy.png)",
            "在同一台 RTX 3070 Laptop 上，以相同的 16 道原题逐预算独立调用，SanSi-1.4B 的 P50 延迟从 L1 的 190 ms 升至 L8 的 1,485 ms；2.6B 从 371 ms 升至 2,880 ms。逐预算的读出与同题完整八轮轨迹中的对应轮一致。多跑一轮会同时产生改对和改错，预算增加的收益应与算力开销分别判断。",
            "2.6B 的本机 3070 与服务器 3090 复跑在 139 个相同输入中有 8 个终轮首选不同。40 道原生数学中，本机为 21/40、服务器为 22/40。两档 SanSi 与相应 Ouro 的本机同题 L8 分别为 19 对 12、21 对 15。主表按各模型覆盖最广的完整运行取值，逐题保留协议，以便区分条件变化与模型变化。",
            "在同一张 3090、同一 Torch 版本和同一批 320 道原生数学题上，L8 的 1.4B 与 2.6B 分别答对 165、185 题。放大规模改对 56 题、改错 36 题，净增 6.25 个百分点，配对 95% 区间 [+0.6, +12.2]。采用主面板两台机器的分数时差值是 6.875 个百分点。 [完整 SanSi、Ouro 与跨硬件复核](SYSTEM_ONE_MATH_SANSI_20261203.md)",
            f"[1.4B 逐轮正确项概率、改对改错及区间]({REL}/new/sansi14/loops.csv) · [2.6B 逐轮数据]({REL}/new/sansi26/loops.csv) · [1.4B 各预算实测延迟]({REL}/new/sansi14_budget/budget_latency.csv) · [2.6B 各预算实测延迟]({REL}/new/sansi26_budget/budget_latency.csv)",
            "## 5　原始 LLM 的单次前向、直接生成与 CoT",
            "在同一题、同一候选顺序下，以正确项命中率比较。单次前向只读选项字母的条件概率。Base 使用原始补全格式，请求只答一个字母；支持原生 Thinking 的指令模型使用官方聊天模板切换思考开关。直接生成预算为 Base 16、指令模型 32 个 token，CoT 主实验上限为 1,024，固定贪心解码。Base-4B 的 40 次直接作答中，35 次在未闭合的思考标记中耗尽预算，这一格反映了短预算下的交付能力。未解析计错。表中差值为对照减去同名发布骨干对应的决策模型；同名底座本身也可能存在后训练及版本差异。"]
    rows=[]
    for r in controls:
        if r["panel"]!="compact":continue
        rows.append([label(r["decision"]),r["control"],r["mode"],r["decision_correct"]+"/"+r["n"],r["control_correct"]+"/"+r["n"],r["no_letter"],pp(r["delta"]),ci(r)])
    lines+=[table(["决策模型","对照底座","读出","决策答对","对照答对","未解析","差值 pp","配对 95% 区间 pp"],rows),
            "在同一张 RTX 3090 上，Kev-4B 在固定的 40 题中答对 22 题，P50 为 0.143 秒；对应的 Qwen3.5-4B-Base 显式 CoT 答对 31 题，P50 为 28.15 秒，约是前者的 197 倍。另一项覆盖 320 题的单次前向比较中，Kev-4B 答对 178 题、原始 Base 字母读出答对 158 题。生成质量、推理预算和返回结果所需时间是三个独立的比较维度。",
            "在完整的 320 题上，Clef-Flash 答对 223 题，匹配的 Qwen3.5-9B 指令模型单步字母读出答对 161 题。Clef-Flash 的净增幅为 19.4 个百分点，配对 95% 区间为 [+13.8, +25.3]。这是发布的整套决策模型与原始底座的差异，读出头、权重训练和输入序列化同时不同。",
            "40 题小面板中，Kev-4B 和 Base-4B CoT 在 MathQA、高中统计和 TAL 各自均答对 3/4，在 MMLU-Pro 数学均为 2/4。小学数学、高中数学与 SAT Math 均为 2/4 对 4/4。每科只有四题，这些同分项只描述本次样本。",
            "自由生成逐题保存原始文本、末答解析规则、输出 token 和截断标记。它没有给出统一候选上的归一化概率，因此该模式的 NLL、Brier 和 ECE 留空。配对区间包含格式失败和超出预算的影响。同一批历史 AQuA 48 题上，Kev-4B 答对 23 题，匹配的原始 Base 单步字母读出答对 12 题，较长的 1,536-token 生成答对 40 题。该历史生成条件采用原归档提示，与本轮显式 CoT 分开。"
            f" [主实验配对计数]({REL}/rankings/backbone_pairs.csv) · [历史复算]({REL}/history/report.md)"]
    longfile=ROOT/"analysis/long_cot_pairs.json"
    cot27=next((r for r in controls if r["panel"]=="compact" and r["decision"]=="clef" and r["mode"]=="cot"),None)
    if cot27:
        lines.append(f"同样的 40 道原生数学题上，Clef-27B 答对 {cot27['decision_correct']} 题；Qwen3.8-27B 单步字母读出答对 26 题，32-token 直接生成答对 10 题，1,024-token Thinking 答对 {cot27['control_correct']} 题。Thinking 有 {cot27['no_letter']} 道未交付可解析末答，仍计错。它相对 Clef 的正确率差为 {pp(cot27['delta'])} 个百分点，配对 95% 区间 [{ci(cot27)}]。生成批耗时另列在效率表中。")
    if longfile.is_file():
        rs=json.loads(longfile.read_bytes())
        count=lambda k:sum(r[k]==r["gold"] for r in rs)
        lines+=["### 扩大 Thinking 预算的探索性复核",
                f"观察到 1,024-token 截断后，按题号哈希从十个基准各取一题，保持权重、模板和解析不变。Qwen3.5-4B 在 1,024 与 4,096 token 下分别答对 {count('short_pred')}/{len(rs)}、{count('long_pred')}/{len(rs)}，未给出可解析末答分别为 {sum(r['short_pred'] is None for r in rs)}、{sum(r['long_pred'] is None for r in rs)} 道。两次使用不同主机的同型号 3090，长回答在 {sum(r['same_prefix'] for r in rs)}/{len(rs)} 题上复现了短回答的完整文本前缀。此组为事后预算实验。 [逐题配对与生成前缀核对]({REL}/analysis/long_cot_pairs.json)"]
    lines+=["## 6　选项敏感性与数学错误",
            "D46 的逆序、随机重排、单删、多删和新增干扰项均保留正确答案。比较时按候选内容 ID 对齐。原生数学另选六题，逐题核实新增干扰项，再分别运行六种菜单。Jeva 原题答对 2/6，但在逆序和随机重排下都维持了 6/6 个原选择。Kev-4B 原题答对 4/6，随机换序后答对 2/6，删除两个错项后答对 5/6。六题不足以推断两种架构的一般排序。"
            f" [D46 的一致性、对改错、错改对]({REL}/analysis/main/sensitivity.csv) · [原生六题的逐模型结果](SYSTEM_ONE_MATH_NATIVE_OPTIONS_20261203.md)",
            "SAT/155 要求计算 8 小时的 15% 并换算成分钟，答案为 72。Kev-4B 选 72，Kev-9B 选 1.2，后者恰好是换算前的小时数；Jeff 与 Clef-Flash 均选 48。寄存器程序可自动确认错选项是否等于真实祖先值，在数字只取 0 至 9 时还需计算随机错选命中该值的机会。",
            "原始答案键也会制造高置信错误。MMLU 小学数学中的 365 + 56 和 8 × (−7) × (−1) 原键分别为 309、−63，正确值为 421、56。错误附录分列模型实际错误和有算式支持的上游错标，记录事后复核的选择途径。主排名保留发布标签。"
            f" [逐模型错误分母、失效格式、数值和示例](SYSTEM_ONE_MATH_ERRORS_20261203.md) · [独立盲审发现的两题及扩大剔除后的排名]({REL}/rankings/rankings.csv)",
            "## 7　效率与准确率—延迟前沿",
            "单题延迟计入编码、完整推理和回收 CPU 结果，生成计至 EOS 或 token 上限。直接生成可能在给出首个字母后继续写，因此延迟衡量完整请求。加载与 smoke 预热另记。串行吞吐按题数除以总热延迟。CUDA 的 peak_mib 是预热后直到该条记录的 PyTorch allocated 累计高水位，单次运行取最大值才是整批峰值，分科行无法独立归因显存用量。CPU、不同卡、分层卸载和批处理各按实测协议统计。批量耗时不能摊作逐题响应时间。共享实验室服务器的其他负载会变化。",
            f"![同机同题时延与准确率]({REL}/analysis/pareto_native40.png)",
            f"图中每个点均来自同一物理设备协议上的相同 40 题，实心圆表示未被其他点同时在准确率和时间上超过。设备协议为 `{(ROOT/'analysis/pareto_plot_protocol.txt').read_text().strip()}`。Option Logits 的耗时包含逐候选重编码、核对字母确为单一续写 token 的开销，模型只做一次前向。深度图的时延用于查看同一协议随深度的变化。随文表列出所有同机组的均值、P50、P95、吞吐和生成量。循环次数、输入及输出 token 是可核对的计算量记录。本轮没有统一算子级 FLOP 计数。 [原生 40 题前沿]({REL}/analysis/pareto_native40.csv) · [逐基准效率、显存和校准]({REL}/analysis/main/benchmark.csv)",
            "## 8　复现、证据边界与后续研究",
            f"共核验 {len(data['runs'])} 份已完成的本轮输出文件，含 {sum(r['rows'] for r in data['runs']):,} 条逐题记录。重复预算、复测或嵌套面板分别留档。汇总对每个题组优先使用覆盖该组最多的同版运行，若持平则取总覆盖较广者，再纳入其余独有题目。重复题上的首选差异和来源可逐批核查。另有 4,188 条历史单答案记录独立复算，未计入本轮排名。"
            f" [运行清单、哈希与重叠核对]({REL}/analysis/runs.json) · [新逐题预测]({REL}/new/) · [历史表]({REL}/history/report.md)",
            "对 320 道原生数学题逐题核对后，Kev 小中三档公开训练源的 40,772 个问题和 JevK5 最终配方的 47,460 条训练、2,359 条开发记录，均没有规范化题干精确命中。SanSi 已核验的 5,800 道训练题也无命中，其余训练题和各模型底座预训练的覆盖仍未知。Kev 的开发数据有两道实质重合：一题的四个选项及次序完全相同，另一题的四个选项全数出现在十选版本中；作者锁定测试另有一道重合。相关题均按证据等级做剔除复算。 [逐来源覆盖、题号、发布用途与证据边界](SYSTEM_ONE_MATH_TRAINING_OVERLAP_20261203.md)",
            "核心实验保持官方权重、模型计算结构及原生读出。MathQA 与 AQuA 的谱系、MMLU-Pro 的重题筛选和仅文本筛选都会影响绝对成绩。核心 800 个输入来自 548 道独立基础题。扩展面板的 4,420 行已冻结，未整套执行，本报告用到的实际覆盖见逐模型分母。",
            "P1/P2 按家族选取可运行的代表检查点。Perplexity 使用 Decider Flash v1.3，JevK5 使用 4B，AnyJev 研究线使用发布的 Tacit。模型目录另列其他规模和同类的 Lev。RELOAD 未确认可直接推理的作者权重，按照本阶段约束跳过训练重建。开放题补充选用可精确验算的 GSM8K 整数子集；AIME、MATH-500 等未进入本轮分母。受控链最大依赖深度为 8，可比的分支 DAG 最大为 4。",
            "SanSi 与原始 Ouro 提供同一共享层的多轮读出，适合研究中间状态是否随循环改善；Kev 的规模系列及 D46 分步提示适合研究正确状态之后还能走几步。选择基础模型时，可同时对照 Jeva 的选项稳定性和生成模型的预算敏感性。现阶段的证据支持这些具体实验入口。",
            "从项目根目录运行下列命令，可复核冻结数据并用现有预测重建表图和报告。逐模型重跑时向 runner 指定官方快照、设备、输入面板、smoke 文件与独立输出目录；生成模式另指定模板和上限。各次运行的 config 和 smoke 记录给出实际版本、环境、预算和协议。",
            "```bash\npython scripts/system_one_math_data.py\npython scripts/system_one_math_finalize.py\npython scripts/system_one_math_overview.py\npython scripts/system_one_math_pareto.py\npython scripts/system_one_math_batch_stats.py\npython scripts/system_one_math_errors.py\npython scripts/system_one_math_native_menu_score.py --all\npython scripts/system_one_math_writeup.py\n```",
            f"[统一推理、分片与续跑入口](../scripts/system_one_math_run.py) · [冻结源文件版本](../configs/system_one_math_sources_20261203.json) · [程序金标、Oracle 和菜单独立重放]({REL}/panel_audit.json) · [大模型分层运行入口](../scripts/system_one_math_27b.py)"]
    confidence_table=[]
    menus_file=ROOT/"errors/native_menu_summary.json"
    if menus_file.is_file():
        menus=json.loads(menus_file.read_bytes())
        if any(m["model"]=="sansi-2.6b" for m in menus):
            ix=next(i for i,s in enumerate(lines) if s.startswith("SAT/155"))
            lines.insert(ix,f"这组探索性菜单共有 {len(menus)} 个决策检查点完成全部 36 个输入。两档 SanSi 在六题逆序时各改变首选 3 次。2.6B 的原始与逆序正确数同为 4/6，因此只看总分会遗漏答案变化。 [逐模型、逐菜单的答案身份与配对变化]({REL}/errors/native_menu_summary.json)")
    for m in dict.fromkeys([top["model"],"clef-flash","kev-9b","kev-27b","sansi-2.6b","jeva-4b"]):
        rs=[r for r in modelrows.get((m,"decision"),[]) if r["group"]=="native_math" and
            r["variant"]=="original" and r.get("probs") and r["pred"] is not None]
        if not rs:
            continue
        high=[r for r in rs if r["probs"][r["pred"]]>=.9]
        hw=sum(r["pred"]!=r["gold"] for r in high)
        err=sum(r["pred"]!=r["gold"] for r in rs)
        confidence_table.append([label(m),len(rs),f"{hw}/{len(high)}" if high else "—",f"{hw}/{err}" if err else "—"])
    ix=lines.index("## 7　效率与准确率—延迟前沿")
    lines[ix:ix]=["以下按官方原始标签计算原生数学题上的高置信错误，阈值为所选项概率至少 0.90。两个分母分别回答“高度确信时多常出错”和“错题中有多少次高度确信”。",
                 table(["模型","原生数学题数","高置信错误 / 高置信作答","高置信错误 / 全部错题"],confidence_table)]
    batch_rows=csvs(ROOT/"analysis/batch_efficiency.csv")
    if batch_rows:
        index=lines.index("## 8　复现、证据边界与后续研究")
        lines[index:index]=["批推理按完整一批的墙钟时间统计。吞吐以实际题数除以各批总耗时。下表的秒数是批响应时间。多个 GPU 同时参与的协议记录各卡显存，普通单题与分层卸载的结果分别保留。",
            table(["运行","模型","模式","题数 / 批数","最大批量","批 P50 秒","批 P95 秒","题 / 秒"],[
                [r["run"],label(r["model"]),r["mode"],r["n"]+" / "+r["batches"],r["max_batch"],
                 f"{float(r['p50_batch_ms'])/1000:.2f}",f"{float(r['p95_batch_ms'])/1000:.2f}",f"{float(r['service_qps']):.2f}"] for r in batch_rows]),
            f"[批响应、吞吐与显存原表]({REL}/analysis/batch_efficiency.csv) · [模型加载耗时及预热记录入口]({REL}/analysis/load_and_smoke.csv)"]
    lev=next((r for r in leader(rank,"core") if r["model"]=="lev-1.4b"),None)
    if lev:
        lines.insert(lines.index("## 5　原始 LLM 的单次前向、直接生成与 CoT"),
                     f"探索性模型 Lev-1.4B 使用 Ouro-1.4B 骨干、作者原生输入和四轮读出。其默认终轮在排行榜同一批 {lev['n']} 题上答对 {lev['correct']} 题，宏平均 {pct(lev['macro_accuracy'])}。此模型在评测过程中补入，单列为同骨干参考。")
    sensitivity_summary=[]
    for condition,reason in [("exclude_development_exact_or_expanded","剔除两道与开发数据实质重合的题"),
                             ("exclude_development_plus_locked_test","再剔除一道作者锁定测试重题")]:
        filtered=sorted((r for r in rank if r["panel"]=="core" and r["family"]=="decision" and r["condition"]==condition),
                        key=lambda r:-float(r["macro_accuracy"]))
        if filtered:
            first=filtered[0]
            sensitivity_summary.append(f"{reason}后，{first['n']} 道共同题上的最高宏平均为 {label(first['model'])} 的 {pct(first['macro_accuracy'])}")
    if sensitivity_summary:
        lines.insert(lines.index("## 2　子领域、开放题改选与非数学对照"),"。".join(sensitivity_summary)+"。 [各模型的剔除复算]("+REL+"/rankings/rankings.csv)")
    for folder,display in [("kev27","Kev-27B"),("clef27","Clef-27B")]:
        p=ROOT/"new"/folder/"batch_parity.json"
        if p.is_file():
            parity=json.loads(p.read_bytes())
            peak=max(row["max_probability_difference"] for row in parity["comparisons"])
            lines.append(f"{display} 在 {parity['n']} 道原生数学题上分别做了单题与批处理复核。两种协议各答对 {parity['singleton_correct']}、{parity['batch_correct']} 题，有 {parity['changes']} 题改变首选，任一候选概率的最大绝对差为 {peak:.4f}。 [逐题复核]({REL}/new/{folder}/batch_parity.json)")
    if (ROOT/"diagnostics/qwen27_generation_weights.json").is_file():
        lines.append(f"运行 27B 底座生成对照的三卡服务器另行核验了 25 个发布文件，其中包括 18 个原始权重分片。批生成的原始文本、解析规则及各卡显存都随逐题输出保存。 [生成服务器权重内容校验]({REL}/diagnostics/qwen27_generation_weights.json) · [27B 生成复现入口](../scripts/system_one_math_chat27.py)")
    lines+=["例如，在装有官方 Kev 推理库的 CUDA 环境下，可用固定版本重新运行 Kev-4B 的 139 输入小面板。首次运行需要已缓存的依赖权重或可访问发布仓库。",
            "```bash\npython scripts/system_one_math_run.py --model kev-4b --revision 6cfce5c2fa4b4bd64026336ab649c5ca78857d52 --device cuda:0 --input data/processed/system_one_math_20261203/compact.jsonl --smoke data/processed/system_one_math_20261203/smoke.jsonl --out results/replay_kev4_compact --protocol replay-bf16-b1-warm-e2e\n```"]
    OUT.write_text("\n\n".join(lines)+"\n",encoding="utf-8")


if __name__=="__main__":
    main()
