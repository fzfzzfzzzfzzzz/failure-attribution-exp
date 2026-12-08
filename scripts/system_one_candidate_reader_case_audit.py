"""Post-score, bounded manual mathematics audit of all stable AQuA candidate/native transitions."""
import csv
from fractions import Fraction
from itertools import permutations
import json

from system_one_candidate_reader_score import BASE, SEEDS, as_json, flat_csv, frozen, resolve, rows, sha


def solutions():
    # These calculations depend only on the text; labels and predictions are joined afterwards.
    assert Fraction(2*7, 2*3+6) == Fraction(7,6)
    assert sum(1 for d in permutations((2,3,6,5),3) if d[-1] == 5) == 6
    assert 8000*Fraction(41,40)**2 == 8405
    assert Fraction(270,18)-Fraction(300,25) == 3
    assert Fraction(120,8)*Fraction(16,15)-Fraction(120,8) == 1
    assert len([v for v in range(100,401) if v%2 and "5" not in str(v)]) == 108
    assert 1980*Fraction(11,10)+1980*Fraction(9,10) == 3960
    return {
        "train:32732":("7∶6", (), False,
            "令 x=3t、y=7t。由 2×1.5×3t=7t+2 得 t=1。所求为 2y∶(2x+6)=14∶12=7∶6，五个选项均无此值。"),
        "train:35136":("6", ("B",), False,
            "个位必须取 5。百位从 2、3、6 中三选一，十位在剩下两个数字中二选一，共 3×2=6。"),
        "train:3540":("$8,405", ("D",), False,
            "年息 5%，每半年复利一次。一年后的本息为 8,000×(1+0.05/2)²=8,405 美元。"),
        "train:54336":("18 道/小时", ("C",), False,
            "A 做 270 道，B 做 300 道。设 A 的时速为 v，道数时速相差 7，B 比 A 早 3 小时完成。由 270/v−300/(v+7)=3 得 (v−18)(v+35)=0，正根为 18。"),
        "train:56800":("8 卢比/千克", ("B",), False,
            "设原价为 p，降幅为 25/4%=1/16，新价是 15p/16。120 卢比多买一千克意味着 120/(15p/16)−120/p=1，即 8/p=1，故 p=8。"),
        "train:76638":("20", ("E",), False,
            "按题面定义，(x+y)²−(x−y)²=4xy。代入 x=y=√5 得 4×5=20。"),
        "train:78574":("4", ("B",), False,
            "设 Kate 得 k 颗，则 Robert 为 k+2，Mary 为 k+4，Bill 为 k−2。四人合计 4k+4=20，故 k=4。"),
        "train:89134":("行驶均速解读为 6 小时 21 分钟；全程均速解读为 6 小时", ("D",), True,
            "题面写 average speed 并将距离单位写成 kn。若将其理解为每 75 千米停车、100 千米/小时为行驶均速，到达前停 7 次，共 6 小时 21 分钟（D）。若 100 千米/小时指包含停站的全程均速，600/100=6 小时，选项未列。"),
        "train:60261":("108", (), False,
            "400 是偶数。其余符合范围的奇数，百位可选 1、2、3，十位可选 0 到 9 中除 5 外的 9 个数字，个位可选 1、3、7、9，共 3×9×4=108。选项均无此值。"),
        "train:94450":("0%，盈亏相抵", (), False,
            "两件商品各以 1,980 卢比购入。第一件赚 198，第二件亏 198，总收益为 0；所给选项全为非零损失。")
    }


def main():
    folder = BASE/"analysis"
    stability = folder/"stability_by_question.csv"
    records = folder/"scored.jsonl"
    with stability.open(encoding="utf-8",newline="") as f:
        qualifying = [r for r in csv.DictReader(f) if (r["dataset"],r["left"],r["right"])==("AQuA-RAT","candidate","native")
                      and max(int(r["fix"]),int(r["harm"]))>=2]
    solved = solutions()
    assert len(qualifying)==len(solved) and set(solved)=={r["qid"] for r in qualifying}
    ids = {(r["panel"],r["qid"]) for r in qualifying}
    data = {(q["panel"],q["qid"]):q for q in rows(records) if (q["panel"],q["qid"]) in ids}
    output = []
    for r in qualifying:
        q = data[r["panel"],r["qid"]]
        value, candidates, ambiguous, reason = solved[r["qid"]]
        verdict = "ambiguous" if ambiguous else "agrees" if set(candidates)==set(q["gold"]) else "contradicts"
        output.append(dict(panel=q["panel"],qid=q["qid"],scored_transition="fix" if int(r["fix"])>=2 else "harm",
            transition_seeds=max(int(r["fix"]),int(r["harm"])),original_gold=as_json(q["gold"]),
            native=resolve(q,"native",SEEDS[0])["prediction"],
            candidate_101=resolve(q,"candidate",101)["prediction"],candidate_211=resolve(q,"candidate",211)["prediction"],
            candidate_307=resolve(q,"candidate",307)["prediction"],verdict=verdict,
            derived_result=value,supported_options=as_json(candidates),derivation_zh=reason,question=q["evidence"],
            menu=as_json(q["candidates"]),source=q["question_source"]))
    frozen(folder/"aqua_case_audit.csv",flat_csv(output))
    lines=["# 稳定变答的 AQuA 题面核算", "",
        "范围为候选读取相对原生读取至少两个种子按原键纠正或损害的全部 AQuA 开发题，共 10 道。表中“纠正”和“损害”沿用原数据键；审计只用于理解案例。种子次序为 101、211、307。", "",
        "独立推导与原键一致 6 道，字面结果与原键冲突 3 道，题面有两种解读 1 道。这组题按模型变答筛选，比例仅描述这 10 道。", "",
        "| 面板 | 题号 | 原键计分 | 金标 | 原生 | 候选三次 | 题面审计 | 独立结果 |",
        "|---|---|---|---|---|---|---|---|"]
    for r in output:
        lines.append("| "+" | ".join([r["panel"],r["qid"],("纠正 " if r["scored_transition"]=="fix" else "损害 ")+str(r["transition_seeds"])+"/3",
            ", ".join(json.loads(r["original_gold"])), r["native"], " / ".join(r["candidate_"+str(s)] for s in SEEDS),
            r["verdict"],r["derived_result"]])+" |")
    lines.extend(["","## 逐题推导",""])
    lines.extend(f"- **{r['qid']}**　{r['derivation_zh']}" for r in output)
    lines.extend(["","可复核的正、负例分别是半年复利题 train:3540（原生 B，候选 D/D/B，独立结果 D）与糖价题 train:56800（原生 B，候选 C/C/C，独立结果 B）。完整英文题面与菜单保存在同目录的 aqua_case_audit.csv。","",
                  f"输入逐题文件 SHA-256 为 `{sha(records)}`，转移表 SHA-256 为 `{sha(stability)}`。",""])
    frozen(folder/"aqua_case_audit.md","\n".join(lines).encode())


if __name__=="__main__":
    main()
