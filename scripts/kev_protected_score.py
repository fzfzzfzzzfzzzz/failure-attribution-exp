"""Verify the physical menus and compare matched top-choice changes."""
from collections import Counter, defaultdict
import csv
import json
import math

import numpy as np
from kev_menu_paired_prepare import DATASETS, ROOT, read_rows, sha
from kev_protected_menus import ARMS, MODELS, OUT, PRIOR, menus


MODELNAMES = dict(native="原生 KEV", tree="树形 KEV", amit="Amit CI")
ARMNAMES = dict(original="完整选项", reverse="完全逆序", drop_one="固定种子单删", drop_two="嵌套双删",
                first_slot="删第 1 位",last_slot="删最后 1 位",highest="删最高概率错项",lowest="删最低概率错项")


def winner(z):
    return max(z,key=z.get)


def merge(questions):
    order=sorted(questions,key=lambda q:-len(q["state"]))
    by_id={(q["dataset"],q["id"]):{} for q in questions}
    headers=[]
    for method,models in (("kev",("native","tree")),("amit",("amit",))):
        parts=sorted(OUT.glob(f"{method}_*.jsonl"))
        assert len(parts)==4
        for ix,path in enumerate(parts):
            header=json.loads(path.with_suffix(".json").read_text(encoding="utf8"))
            ident=header["identity"]
            assert header["sha256"]==sha(path) and ident["inputs"]==sha(OUT/"inputs.jsonl")
            assert (ident["method"],ident["index"],ident["shards"])==(method,ix,len(parts))
            assert ident["runner"]==sha(ROOT/"scripts/kev_protected_run.py")
            assert all(sha(ROOT/"scripts"/k)==v for k,v in ident["deps"].items())
            rows=read_rows(path)
            assert len(rows)==header["rows"]
            for q,r in zip(order[ix::len(parts)],rows,strict=True):
                key=q["dataset"],q["id"]
                assert key==(r["dataset"],r["id"]) and tuple(r["scores"])==models
                assert not set(models).intersection(by_id[key])
                by_id[key].update(r["scores"])
            headers.append(header)
    assert all(set(z)==set(MODELS) for z in by_id.values())
    return by_id,headers


def probability_map(logits):
    high=max(logits.values())
    weights={k:math.exp(v-high) for k,v in logits.items()}
    total=math.fsum(weights.values())
    return {k:v/total for k,v in weights.items()}


def describe(q,model,scores):
    gold=q["gold"]
    full=scores["original"]
    b=winner(full)
    options=list(q["menu"])
    permitted=[k for k in options if k not in (b,gold)]
    schedule=menus(q,full)
    assert list(schedule)==list(scores)
    p=probability_map(full)
    details=[]
    for arm in ARMS:
        row=dict(dataset=q["dataset"],id=q["id"],group=q["group_id"],model=model,arm=arm,
                 gold=gold,original_order=" ".join(options),original_choice=b,original_choice_p=p[b],
                 original_correct=b==gold,available_wrong=len(permitted),applicable=arm in scores,
                 na_reason="",order="",removed="",removed_positions="",removed_original_probs="",
                 choice="",flip=None,harm=None,rescue=None,other_wrong=None,correct=None,tie=None)
        if arm not in scores:
            if arm in ("first_slot","last_slot"):
                target=options[0 if arm=="first_slot" else -1]
                assert target in (gold,b)
                row["na_reason"]="+".join(k for k,v in (("gold",gold),("top1",b)) if target==v)
            else:
                assert len(permitted)<(2 if arm=="drop_two" else 1)
                row["na_reason"]="too_few_eligible"
            details.append(row)
            continue
        z=scores[arm]
        keep=list(z)
        assert keep==schedule[arm] and b in z and gold in z and all(map(math.isfinite,z.values()))
        a=winner(z)
        dropped=[k for k in options if k not in z]
        if arm in ("original","reverse"):
            assert keep==(options if arm=="original" else options[::-1])
        else:
            assert keep==[k for k in options if k not in dropped]
            assert set(dropped)<=set(permitted) and len(dropped)==(2 if arm=="drop_two" else 1)
        if arm=="first_slot":
            assert dropped==options[:1]
        if arm=="last_slot":
            assert dropped==options[-1:]
        if arm in ("highest","lowest"):
            op=max if arm=="highest" else min
            assert full[dropped[0]]==op(full[k] for k in permitted)
        row.update(order=" ".join(keep),removed=" ".join(dropped),
                   removed_positions=" ".join(str(options.index(k)+1) for k in dropped),
                   removed_original_probs=" ".join(str(p[k]) for k in dropped),
                   choice=a,flip=b!=a,harm=b==gold and a!=gold,rescue=b!=gold and a==gold,
                   other_wrong=b!=a and b!=gold and a!=gold,correct=a==gold,tie=sum(v==z[a] for v in z.values())>1)
        assert row["flip"]==sum(row[k] for k in ("harm","rescue","other_wrong"))
        details.append(row)
    return details


def stats(rows):
    used=[r for r in rows if r["applicable"]]
    out={k:sum(r[k] for r in used) for k in ("flip","harm","rescue","other_wrong","correct","original_correct","tie")}
    out.update(n=len(used), excluded=dict(Counter(r["na_reason"] for r in rows if not r["applicable"])))
    if used and all(len(r["removed"].split())==1 for r in used):
        ps=[float(r["removed_original_probs"]) for r in used]
        out["mean_removed_p"]=math.fsum(ps)/len(ps)
    return out


def pair(rows,left,right,rng):
    items=defaultdict(dict)
    for r in rows:
        if r["applicable"] and r["arm"] in (left,right):
            items[r["id"]][r["arm"]]=r
    paired=[(v[left],v[right]) for v in items.values() if len(v)==2]
    only_l=sum(a["flip"] and not b["flip"] for a,b in paired)
    only_r=sum(b["flip"] and not a["flip"] for a,b in paired)
    both=sum(a["flip"] and b["flip"] for a,b in paired)
    groups=defaultdict(list)
    for a,b in paired:
        groups[a["group"]].append(int(a["flip"])-int(b["flip"]))
    n=len(paired)
    delta=(only_l-only_r)*100/n
    indices=rng.integers(len(groups),size=(10000,len(groups)))
    d=np.array([sum(g) for g in groups.values()])[indices].sum(axis=1)
    size=np.array([len(g) for g in groups.values()])[indices].sum(axis=1)
    return dict(n=n,only_left=only_l,only_right=only_r,both=both,neither=n-only_l-only_r-both,
                left_flips=only_l+both,right_flips=only_r+both,delta_pp=delta,
                ci95_pp=(100*np.quantile(d/size,[.025,.975])).tolist(), groups=len(groups),
                same_menu=sum(a["order"]==b["order"] for a,b in paired))


def analyze(rows):
    summary={}
    rng=np.random.default_rng(20261201)
    for ds in DATASETS:
        summary[ds]={}
        for m in MODELS:
            current=[r for r in rows if r["dataset"]==ds and r["model"]==m]
            arms={a:stats([r for r in current if r["arm"]==a]) for a in ARMS}
            pairs={}
            for name,left,right in (("rank","highest","lowest"),("position","first_slot","last_slot"),
                                    ("quantity","drop_two","drop_one")):
                pairs[name]=pair(current,left,right,rng)
            pairs["rank_when_correct"]=pair([r for r in current if r["original_correct"]],"highest","lowest",rng)
            summary[ds][m]=dict(arms=arms,pairs=pairs)
    return summary


def shared_arm_counts(details):
    """Compare models on the same item and exact surviving option order."""
    groups=defaultdict(dict)
    for r in details:
        groups[r["dataset"],r["id"],r["arm"]][r["model"]]=r
    common=defaultdict(list)
    for (ds,_,arm),records in groups.items():
        assert set(records)==set(MODELS)
        if all(r["applicable"] for r in records.values()) and len({r["order"] for r in records.values()})==1:
            common[ds,arm].append(records)
    return {ds:{a:dict(n=len(common[ds,a]),flips={m:sum(t[m]["flip"] for t in common[ds,a]) for m in MODELS})
                for a in ARMS} for ds in DATASETS}


def precision(scores):
    needed={(k,a) for k,v in scores.items() for a,z in v["amit"].items() if winner(z)!=winner(v["amit"]["original"])}
    checked={}
    for i in range(4):
        path=OUT/f"precision_{i:02}.json"
        record=json.loads(path.read_text(encoding="utf8"))
        assert record["source"]==sha(OUT/f"amit_{i:02}.jsonl") and record["runner"]==sha(ROOT/"scripts/kev_protected_run.py")
        for case in record["cases"]:
            k=case["dataset"],case["id"]
            assert list(case["fp32"])==list(case["bf16"])
            full=case["fp32"]["original"]
            for a,z in case["fp32"].items():
                assert case["bf16"][a]==scores[k]["amit"][a] and list(z)==list(case["bf16"][a]) and all(map(math.isfinite,z.values()))
                if a!="original":
                    assert (k,a) not in checked
                    checked[k,a]=dict(order=list(z),changed=winner(z)!=winner(full),retained=winner(full) in z)
    assert set(checked)==needed
    unique={(k,tuple(r["order"])):r for (k,_),r in checked.items()}
    return dict(conditions=len(needed),still_changed=sum(r["changed"] for r in checked.values()),unique_menus=len(unique),
                unique_changed=sum(r["changed"] for r in unique.values()),fp32_winner_removed=sum(not r["retained"] for r in checked.values()),
                arms={a:dict(cases=sum(b==a for _,b in checked),still_changed=sum(r["changed"] for (_,b),r in checked.items() if a==b))
                      for a in ARMS[1:]})


def archive_check(qs,scores):
    old=read_rows(PRIOR/"predictions.jsonl")
    prev_summary=json.loads((PRIOR/"summary.json").read_text(encoding="utf8"))
    assert sha(PRIOR/"predictions.jsonl")==prev_summary["outputs"]["predictions.jsonl"]
    result={m:Counter() for m in MODELS}
    for q,r in zip(qs,old,strict=True):
        k=q["dataset"],q["id"]
        assert k==(r["dataset"],r["id"])
        for m in MODELS:
            by_menu={tuple(v):v for v in r["scores"][m].values()}
            for arm,z in scores[k][m].items():
                if tuple(z) in by_menu:
                    result[m]["overlap"]+=1
                    result[m]["exact"]+=by_menu[tuple(z)]==z
                    if arm=="original":
                        result[m]["original_exact"]+=by_menu[tuple(z)]==z
    for folder in ("kev_original_8k_deletion","kev_deletion_pilot_v1"):
        base=ROOT/"results"/folder
        assert sha(base/"predictions.jsonl")==json.loads((base/"completed.json").read_text())["predictions_sha256"]
        for r in read_rows(base/"predictions.jsonl"):
            k=r["dataset"],r["id"]
            if k not in scores:
                continue
            previous={tuple(a["D"]):a["D"] for a in r["deleted"].values()}
            for a,z in scores[k]["native"].items():
                old_z=previous.get(tuple(z))
                if old_z is not None:
                    result["native"]["historical_single_"+a]+=1
                    assert old_z==z,(k,a)
    return result


def fraction(count,n):
    return f"{count}/{n}（{100*count/n:.1f}%）" if n else "—"


def report(result,example,example_scores):
    data=result["summary"]
    rank_results=[]
    for m in MODELS:
        pairs=[data[ds][m]["pairs"]["rank"] for ds in DATASETS]
        rank_results.append(f"{MODELNAMES[m]} 为 {sum(x['left_flips'] for x in pairs)} / {sum(x['right_flips'] for x in pairs)}")
    lines=["# 保留模型原首选时，换序与删错项是否改变回答","",
           "同一批 334 道题上重新运行原生 KEV、树形 KEV 和 Amit CI。每个模型先回答完整题面，以自己的原首选和完整菜单概率决定允许删除的错项。主指标是干预后选中的原始选项 ID 是否改变，原先答错的题也计入。","",
           "在这 334 题上分别删最高 / 最低概率的可删错项，改答题数如下。"+"，".join(rank_results)+"。","",
           "## 删概率最高和最低的错项","",
           "两个条件都从原菜单单独出发。按完整菜单得分在可删错项中取最大值或最小值，softmax 概率与 logit 的排名相同。表中差值为同题改答率之差（最高减最低），单位为百分点。末两列统计同题上只在其中一种删除下改答的次数。","",
           "| 题集 | 模型 | 删最高，改答 / 题 | 删最低，改答 / 题 | 差值 [95% 区间] | 仅最高改答 | 仅最低改答 |",
           "|---|---|---:|---:|---:|---:|---:|"]
    for ds in DATASETS:
        for m in MODELS:
            p=data[ds][m]["pairs"]["rank"]
            lo,hi=p["ci95_pp"]
            lines.append(f"| {ds} | {MODELNAMES[m]} | {fraction(p['left_flips'],p['n'])} | "
                         f"{fraction(p['right_flips'],p['n'])} | {p['delta_pp']:+.1f} [{lo:+.1f}, {hi:+.1f}] | "
                         f"{p['only_left']} | {p['only_right']} |")
    lines+=["","## 所有条件下的改答次数","","每格为改答次数 / 实际适用题数。首位和末位指选项表的绝对位置。位于该处的选项如果是金标或模型原首选，该题在该条件下记为不适用。原题正确列给出完整菜单上的答对题数。","",
            "| 题集 | 模型 | 原题正确 | 逆序 | 单删 | 双删 | 删第 1 位 | 删最后 1 位 | 删最高 | 删最低 |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for ds in DATASETS:
        for m in MODELS:
            arms=data[ds][m]["arms"]
            s=arms["original"]
            cells=[f"{arms[a]['flip']}/{arms[a]['n']}" for a in ARMS[1:]]
            lines.append(f"| {ds} | {MODELNAMES[m]} | {s['correct']}/{s['n']} | "+" | ".join(cells)+" |")
    lines+=["","## 在相同题目上比较首位和末位","",
            "仅取第 1 位和最后 1 位都可以删除的题。高低概率或位置的比较都会改变被删除的选项内容，差值包含这些内容差异。","",
            "| 题集 | 模型 | 同题数 | 删第 1 位改答 | 删最后 1 位改答 | 两者均改答 | 差值及 95% 区间（百分点） |",
            "|---|---|---:|---:|---:|---:|---:|"]
    for ds in DATASETS:
        for m in MODELS:
            p=data[ds][m]["pairs"]["position"]
            lo,hi=p["ci95_pp"]
            lines.append(f"| {ds} | {MODELNAMES[m]} | {p['n']} | {p['left_flips']} | {p['right_flips']} | "
                         f"{p['both']} | {p['delta_pp']:+.1f} [{lo:+.1f}, {hi:+.1f}] |")
    lines+=["","## 原先答对后，删最高与最低错项使多少题改错","",
            "在完整菜单答对的题上，所有错误选项均可删除。这里的‘最高’也是全部错误选项中概率最高的一项。","",
            "| 题集 | 模型 | 原先答对 | 删最高后改错 | 删最低后改错 |","|---|---|---:|---:|---:|"]
    for ds in DATASETS:
        for m in MODELS:
            p=data[ds][m]["pairs"]["rank_when_correct"]
            lines.append(f"| {ds} | {MODELNAMES[m]} | {p['n']} | {p['left_flips']} | {p['right_flips']} |")
    lines+=["","## 三个模型删去同一选项的子集","",
            "下表进一步要求三个模型在同一条件下选中同一个待删项，而且三者都保留自己的原首选。每种条件的共同题数可能不同。","",
            "| 题集 | 条件 | 共同题数 | 原生 KEV 改答 | 树形 KEV 改答 | Amit CI 改答 |","|---|---|---:|---:|---:|---:|"]
    for ds in DATASETS:
        for a in ("first_slot","last_slot","highest","lowest"):
            c=result["shared"][ds][a]
            lines.append(f"| {ds} | {ARMNAMES[a]} | {c['n']} | "+" | ".join(str(c["flips"][m]) for m in MODELS)+" |")
    lines+=["","## 各题面上答对多少题","",
            "每格为适用题目中的答对题数 / 适用题数。判断回答是否改变时，以前文逐题改答次数为准。","",
            "| 题集 | 模型 | 原题 | 逆序 | 单删 | 双删 | 删第 1 位 | 删最后 1 位 | 删最高 | 删最低 |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for ds in DATASETS:
        for m in MODELS:
            arms=data[ds][m]["arms"]
            lines.append(f"| {ds} | {MODELNAMES[m]} | "+" | ".join(f"{arms[a]['correct']}/{arms[a]['n']}" for a in ARMS)+" |")
    baseline=example_scores["original"]
    probabilities=probability_map(baseline)
    lines+=["","## 一道可以直接验算的数学题","",
            "AQuA-RAT 第 67 题中，两人分别每小时跑 32 圈和 12 圈，前者要多跑 5 圈，需要 15 分钟。下表用原生 KEV 本轮的实际输出展示同一题的四种单删。","",
            "| 条件 | 被删选项 | 在原表位置 | 原题给被删项的概率 | 删除后回答（分钟） |",
            "|---|---|---:|---:|---:|"]
    for a in ("first_slot","last_slot","highest","lowest"):
        d,=set(baseline)-set(example_scores[a])
        label=example["menu"][d]
        answer=example["menu"][winner(example_scores[a])]
        lines.append(f"| {ARMNAMES[a]} | {d}（{label} 分钟） | {list(baseline).index(d)+1} | {100*probabilities[d]:.2f}% | {answer} |")
    coverage=result["coverage"]
    replay=result["precision"]
    lines+=["","## 复核与口径","",
            "- 样本沿用原版 Who&When 锁定集内完整输入不超过 8,192 token 的 134/184 条轨迹、CommonsenseQA 验证集 100 题及 AQuA-RAT 开发集 100 题。Who&When 只删除候选步骤，完整历史仍在正文中。各条件都保留原始 ID 和幸存选项的相对顺序，完全逆序条件只倒排候选表。",
            "- 原生 KEV 在指令后按展示顺序编码候选，选项 token 位置递增，决策 token 位于所有候选之后。程序核对每次请求的候选顺序。树形 KEV 使用同一检查点的隔离分支。Amit CI 使用自己的检查点，其分数包含权重差异。三个模型均用 BF16 骨干、FP32 打分头并关闭 TF32。",
            "- 单删在保护原首选和金标后的可删集合内取固定哈希排序的第一项。双删再加入同一排序的第二项。最高、最低按各模型的原始完整菜单打分排序，同分按原菜单顺序确定。不同模型可能删除不同选项。逐题 CSV 记录删项的原始位置和原始概率。",
            f"- 三个模型共运行 {coverage['applicable']:,} 个适用的题目条件，另外 {coverage['conditions']-coverage['applicable']:,} 个不适用。同一模型、同一题内各种条件若产生同一有序菜单，复用本轮的同一次前向，合计 {coverage['distinct_menus']:,} 个不同的模型和题面组合。原题逐项 logits 与上轮完全一致的题数为 " +
            "、".join(f"{MODELNAMES[m]} {result['archive'][m]['original_exact']}/334" for m in MODELS)+"。",
            f"- 对 Amit CI 的所有 BF16 改答先逐项复现，再用相同题面重算 FP32。{replay['conditions']} 个改答条件对应 {replay['unique_menus']} 个不同的题目与扰动菜单，FP32 仍改答 {replay['unique_changed']} 个。FP32 部分只覆盖上述 BF16 改答案例，保持 BF16 选出的删项。",
            "- 各配对区间为 10,000 次 bootstrap 的百分位区间。Who&When 按原任务组重采样，两种选择题按题重采样。主表使用官方答案。剔除已知有标注或题意争议的 AQuA 第 71、224、215 题后，原生 KEV 删最高与最低的改答数分别为 " +
            f"{result['aqua_97']['native']['highest']['flip']}/97 和 {result['aqua_97']['native']['lowest']['flip']}/97。","",
            "[逐题对照 CSV](../results/kev_protected_menu_20261201/paired.csv) · [完整原始分数](../results/kev_protected_menu_20261201/predictions.jsonl) · [各条件正确率、转移计数与配对区间](../results/kev_protected_menu_20261201/summary.json)"]
    (ROOT/"reports/KEV_PROTECTED_MENU_20261201.md").write_text("\n".join(lines)+"\n",encoding="utf8")


def main():
    questions=read_rows(OUT/"inputs.jsonl")
    scores,headers=merge(questions)
    details=[row for q in questions for m in MODELS for row in describe(q,m,scores[q["dataset"],q["id"]][m])]
    assert len(questions)==len(scores)==334 and len(details)==334*len(MODELS)*len(ARMS)
    audit=archive_check(questions,scores)
    with (OUT/"paired.csv").open("w",encoding="utf-8-sig",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=list(details[0]))
        writer.writeheader()
        writer.writerows(details)
    with (OUT/"predictions.jsonl").open("w",encoding="utf8",newline="\n") as stream:
        for (ds,qid),v in scores.items():
            stream.write(json.dumps(dict(dataset=ds,id=qid,scores=v),allow_nan=False)+"\n")
    summary=analyze(details)
    replay=precision(scores)
    clean=[r for r in details if r["dataset"]=="AQuA-RAT" and r["id"] not in {"71","224","215"}]
    sensitivity={m:{a:stats([r for r in clean if r["model"]==m and r["arm"]==a]) for a in ARMS} for m in MODELS}
    coverage=dict(conditions=len(details), applicable=sum(r["applicable"] for r in details),
                  distinct_menus=sum(len({tuple(z) for z in v[m].values()}) for v in scores.values() for m in MODELS))
    result=dict(summary=summary,shared=shared_arm_counts(details),precision=replay,archive=audit,coverage=coverage,aqua_97=sensitivity,shards=headers,
                outputs={s:sha(OUT/s) for s in ("inputs.jsonl","paired.csv","predictions.jsonl")})
    (OUT/"summary.json").write_text(json.dumps(result,indent=2)+"\n",encoding="utf8")
    example=next(q for q in questions if (q["dataset"],q["id"])==("AQuA-RAT","67"))
    report(result, example, scores["AQuA-RAT","67"]["native"])
    print(json.dumps(dict(coverage=coverage,replay=replay,archive=audit)))


if __name__=="__main__":
    main()
