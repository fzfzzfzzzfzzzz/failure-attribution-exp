"""Audit observable mathematical error signatures on fresh, hash-verified prediction runs."""
from collections import Counter
import json
from pathlib import Path

from system_one_math_data import ROOT, OUT as DATA, checksum, freeze, read_rows
from system_one_math_key_audit import CASES as REVIEWED_KEYS
from system_one_math_report import check


RUNS=ROOT/"results/system_one_math_20261203"
OUTPUT=RUNS/"errors"
DOC=ROOT/"reports/SYSTEM_ONE_MATH_ERRORS_20261203.md"
EXAMPLES={
    "D123/r10-df042cda905ed123/original":
        "链深 2。F=0，Z=(0−8) mod 10=2，R=(2×9) mod 10=8。应选 8，唯一的运算祖先值是 2。",
    "D46/d46-feeaf1e3304071d2/original":
        "合并深 4。V=2。左支 W=4、N=8、M=7，右支 R=5、U=3、L=9。终值 A=(7+9) mod 10=6。",
    "SAT-Math/155/original":
        "工作日 8 小时，其中 15% 用于开会。8×0.15=1.2 小时，换算为 1.2×60=72 分钟。原键 72 可验证，1.2 是单位换算前的小时数。",
}


def rendered(s):
    return str(s).replace("|","\\|")


def collect():
    validated={r["item_id"]:r for r in read_rows(DATA/"core.jsonl")}
    exploratory=checksum(DATA/"native_options_exploratory.jsonl")
    # Keep protocols separate. Full fresh runs and smaller generation runs have different denominators.
    result=[]
    # A merged parent already contains the accepted rows from its compact, extension
    # and batch-parity children. Only completed top-level published runs enter this audit.
    markers = [marker for folder in ("new", "large_control")
               for marker in sorted((RUNS/folder).glob("*/complete.json"))]
    for marker in markers:
        path=marker.with_name("predictions.jsonl")
        if not path.is_file():
            continue
        config_path=marker.with_name("config.json")
        cfg=json.loads(config_path.read_bytes()) if config_path.exists() else {}
        if cfg.get("input_sha256")==exploratory or "native_option" in str(marker.parent.name):
            continue
        done=json.loads(marker.read_bytes())
        if done.get("sha256") and checksum(path)!=done["sha256"]:
            raise ValueError(f"Completed prediction checksum changed: {path}")
        raw=read_rows(path)
        if "rows" in done and len(raw)!=done["rows"]:
            raise ValueError(f"Observation count mismatch: {path}")
        parts={}
        for r in raw:
            if r.get("variant")!="original" or r.get("group") not in ("native_math","controlled","converted_math"):
                continue
            key=r["item_id"]
            if key not in validated:
                continue
            frozen=validated[key]
            if any(r[f]!=frozen[f] for f in ["question","choices","option_ids","gold","base_id"]):
                raise ValueError(f"Frozen input differs for {key} in {path}")
            arm=(r["model"],r["mode"],r.get("loop"),r.get("protocol"))
            bucket=parts.setdefault(arm,{})
            if key in bucket:
                raise ValueError(f"Duplicate original {key} in {path}")
            bucket[key]=check(dict(r))
        run_dir=marker.parent
        name=run_dir.name if run_dir.parent.name=="new" else run_dir.relative_to(RUNS).as_posix()
        for arm,records in parts.items():
            # The same merged run may use singleton and batched protocols on disjoint
            # items. Give each an unambiguous label and retain its exact protocol string.
            batch_sizes={r.get("batch_size") or 1 for r in records.values()}
            suffix="/B"+"+".join(map(str,sorted(batch_sizes))) if len(parts)>1 else ""
            result.append((name,arm,records,suffix,cfg.get("cap")))
    return result


def summarize(name,arm,records,suffix):
    native=Counter();reg=Counter();gsm=Counter();out=[]
    examples={}
    hit_probabilities=[]
    for item,r in records.items():
        if item in EXAMPLES:
            examples[item]=dict(pred=r["choices"][r["pred"]] if r["pred"] is not None else None,
                                prob=max(r["probs"]) if r["probs"] else None)
        error=not r["ok"]; parsed=r["pred"] is not None
        probs=r.get("probs"); conf=None if probs is None or not parsed else probs[r["pred"]]
        cap=bool(r.get("hit_cap",False))
        case=dict(run=name,protocol=arm[3],model=arm[0],mode=arm[1],loop=arm[2],item_id=item,
                  group=r["group"],confidence=conf,pred=None if not parsed else r["choices"][r["pred"]],
                  gold=r["choices"][r["gold"]],unparsed=not parsed,hit_generation_cap=cap)
        if r["group"]=="native_math":
            native["n"]+=1; native["wrong"]+=error; native["unparsed"]+=not parsed
            native["hit_generation_cap"]+=cap
            native["unparsed_and_cap"]+=cap and not parsed
            native["wrong_with_prob"]+=error and conf is not None
            native["total_with_prob"]+=conf is not None
            native["confident"]+=conf is not None and conf>=.9
            native["high_conf_error"]+=conf is not None and conf>=.9 and error
            if item in REVIEWED_KEYS and error and parsed:
                _,correct,kind,_=REVIEWED_KEYS[item]
                case["adjudicated_choice"]=correct
                case["review_kind"]=kind
                if r["choices"][r["pred"]]==correct and conf is not None and conf>=.9:
                    native["high_conf_matches_review_"+kind]+=1
        elif r["group"]=="controlled":
            depth=r["depth"]; multi=depth>1
            reg["n"]+=1
            reg["unparsed"]+=not parsed
            reg["single_n"]+=not multi
            reg["single_wrong"]+=not multi and error
            reg["multi_n"]+=multi
            reg["multi_wrong"]+=multi and error
            if multi and error and parsed:
                reg["multi_wrong_parsed"]+=1
                vals=set(r["intermediate_values"])
                true=r["gold"]
                candidates=[j for j,v in enumerate(r["choices"]) if j!=true and int(v) in vals]
                hit=r["pred"] in candidates
                reg["exposed"]+=bool(candidates);reg["hit"]+=hit
                chance=len(candidates)/(len(r["choices"])-1)
                reg["expected_hits"]+=chance
                hit_probabilities.append(chance)
                case.update(ancestor_value_hit=hit,matching_wrong_options=len(candidates),
                            wrong_options=len(r["choices"])-1,depth=depth)
        else:
            gsm["n"]+=1
            if error:
                kind=r["distractor_origin"][r["pred"]] if parsed else "unparsed"
                gsm[kind]+=1
                case["designed_distractor_origin"]=kind
        if error:
            out.append(case)
    if hit_probabilities:
        # Exact Poisson-binomial reference distribution under independent uniform wrong choices.
        pmf=[1.0]
        for chance in hit_probabilities:
            next_pmf=[0.0]*(len(pmf)+1)
            for i,mass in enumerate(pmf):
                next_pmf[i]+=mass*(1-chance)
                next_pmf[i+1]+=mass*chance
            pmf=next_pmf
        cumulative=0
        interval=[]
        for i,probability in enumerate(pmf):
            cumulative+=probability
            for target in (.025,.975)[len(interval):]:
                if cumulative>=target:
                    interval.append(i)
        reg["chance_low"],reg["chance_high"]=interval
    return dict(run=name,model=arm[0],mode=arm[1],loop=arm[2],protocol=arm[3],protocol_suffix=suffix,
                native=native,register=reg,gsm=gsm,
                examples=examples),out


def count_pair(x,n):
    return f"{x}/{n}" if n else "—"


def main():
    summary=[];errors=[]
    for name,arm,records,suffix,budget in collect():
        block,items=summarize(name,arm,records,suffix)
        block["generation_budget"]=budget
        summary.append(block);errors.extend(items)
    freeze(OUTPUT/"summary.json",summary);freeze(OUTPUT/"wrong_items.jsonl",errors)
    lines=["# 新运行的数学错误分析","",
           "统计 new 与 large_control 下各个已完成运行的原题，后者以 large_control/模型 标明来源。合并运行依据每条预测的实际设备及批量协议分列，已被合并的 compact、extension、batch40 子档不再重复纳入。独立复测和嵌套面板按各自运行列出，同一模型跨行的题数不相加。","",
           "核心面板的原生数学、可控程序、GSM8K-MC 分别有 320、120、32 道独立原题，小面板分别为 40、20、4 道。各表分母是该行协议中可用的实际题数。未评或因输入截断预先排除的题不入分母，已经生成却未解析的题计错。末表列出每行的精确协议和覆盖量；主报告另给共同题比较。","",
           "## 原生数学题","",
           "高置信取最终所选项概率至少 0.90。“高置信错误 / 高置信预测”衡量可信预测中的错误率；相邻列给出高置信错误占带概率错误的比例。生成结果未提供候选分布时，概率指标留空。触及生成预算与解析失败分开计数。","",
           "| 运行 | 原键错误 / 题数 | 高置信错误 / 高置信预测 | 高置信错误 / 有概率错误 | 未解析 | 触及生成上限 | 两者皆是 |",
           "|---|---:|---:|---:|---:|---:|---:|"]
    def tag(s):
        return rendered(s["run"]+s["protocol_suffix"]+(f" L{s['loop']}" if s["loop"] is not None else ""))
    for s in summary:
        a=s["native"]
        if a["n"]:
            high=f"{a['high_conf_error']}/{a['confident']}" if a['total_with_prob'] else "—"
            lines.append(f"| {tag(s)} | {count_pair(a['wrong'],a['n'])} | {high} | {count_pair(a['high_conf_error'],a['wrong_with_prob'])} | {a['unparsed']} | {a['hit_generation_cap']} | {a['unparsed_and_cap']} |")
    lines+=["","Laya 的核心输入已在前向前逐题对照完整 token 序列，800 行中的 13 行会触发原生长度裁切，其中原生数学题 1 道、非数学对照 12 道。该部分计入覆盖缺口。生成达到 token 上限时仍可能已输出合法答案。各来源的已知疑似标签错误另列敏感性。[原始答案核查](SYSTEM_ONE_MATH_DATA_20261203.md)","",
            "## 高置信错例触发的事后原键复核","",
            "按多个模型共同出现的高置信原键错误回看题面，并逐项比对冻结版本的原始 Parquet 或 JSON 记录。以下复核由模型输出触发，与此前不看输出就找出的两道题分开。原始分数保留。","",
            "| 原题 | 官方键 | 数学复核 |","|---|---|---|",
            "| MMLU 小学数学 179 | −63 | 8 × (−7) × (−1) = 56，选项含 56。 |",
            "| MMLU 小学数学 372 | 309 | 365 + 56 = 421，选项含 421。 |",
            "| TAL-SCQ5K-EN 48e913… | 7、11 | 题面给 1、1、2、3、5。按通常的前两项之和规则，后两项为 8、13；有限序列本身未明示递推规律。 |","",
            "各模型在这些题上有多少次给出了与复核相符的答案，且被官方键记作高置信错误，见下表。未提供概率的生成模式省略。","",
            "| 运行 | 官方高置信错误总数 | 其中两题确定性算术 | 其中一题数列常规解 |","|---|---:|---:|---:|"]
    for s in summary:
        a=s["native"]
        if a["total_with_prob"]:
            lines.append(f"| {tag(s)} | {a['high_conf_error']} | {a['high_conf_matches_review_arithmetic']} | {a['high_conf_matches_review_usual recurrence']} |")
    lines+=["",
            "另将核心面板与 MMLU-Redux 2.0 的独立人工注释按题面、完整菜单与原键精确连接。五个数学科目有 102 道重合，5 道被外部标注为有问题，均在抽象代数。第 7 题可直接复核：环同态核为零等价于单射；有理数集在实数环中不是理想，因 1 属于有理数而 √2×1 不属于有理数。正确选项为“真、假”，原键为“假、真”。另三题的分歧涉及环或子环是否须有共同单位元的教材约定；第 70 题的星号可读作自定义运算或普通乘法。原键按普通乘法给出的 (2+a)×(−1) 和求得的逆元 −2−a 相同。未将这四个外部标注一概改键。形式逻辑对照另有 26 道重合，5 道被标注为多解。此交集不能估计整个核心面板的误标率。[MMLU-Redux 2.0 固定版本](https://huggingface.co/datasets/edinburgh-dawg/mmlu-redux-2.0/tree/372ea425445d51e1ba1188c56e5e893f8138621f) · [逐题复核与外部标注](../results/system_one_math_20261203/errors/posthoc_key_audit.json)","",
            "## 程序题与中间值","",
            "先独立执行寄存器程序，再只保留通往终点的运算祖先。表中“有机会”指多步、已解析的错误里有至少一个错误候选等于祖先值。参照列固定模型答错的每一道题，假设从该题的全部错误选项中独立均匀抽取，列出预期命中数与精确 Poisson-binomial 分布的双侧 95% 参考范围。数字仅有 0–9，分支或深图有多种可命中的中间值，同值命中本身不能证明模型提前停止。","",
            "| 运行 | 单步错误 / 题数 | 多步错误 / 题数 | 多步已解析错误 | 有机会 | 实际命中 | 随机错选预期命中 | 95% 参考范围 |",
            "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for s in summary:
        a=s["register"]
        if a["n"]:
            interval=f"{a['chance_low']}–{a['chance_high']}" if a['multi_wrong_parsed'] else "—"
            lines.append(f"| {tag(s)} | {count_pair(a['single_wrong'],a['single_n'])} | {count_pair(a['multi_wrong'],a['multi_n'])} | {a['multi_wrong_parsed']} | {a['exposed']} | {a['hit']} | {a['expected_hits']:.2f} | {interval} |")
    lines+=["","## 三道可复算的模型分歧","","前两道程序题按模型发生分歧且有错误选中祖先值这一条件挑选。第三道 SAT 题展示了原键经算术验证后仍存在的高置信错误以及单位换算前的中间答案。表中括号为模型给所选答案的概率。"]
    for item,explanation in EXAMPLES.items():
        lines+=["",f"**{item}**","",explanation,"","| 运行 | 所选数值 |","|---|---:|"]
        for s in summary:
            if item in s["examples"]:
                ex=s["examples"][item];p=ex["prob"]
                lines.append(f"| {tag(s)} | {ex['pred'] if ex['pred'] is not None else '未解析'}{f'（{p:.1%}）' if p is not None else ''} |")
    lines+=["","## GSM8K 转换题的干扰项来源","",
            "这些标签标出构造者怎样产生了入选的错误数值。同一数字可能由不同错误步骤产生，计算过程未知。","",
            "| 运行 | 题数 | 选中前序计算值 | 替换最后运算符 | 返回最后操作数 | 未解析 |",
            "|---|---:|---:|---:|---:|---:|"]
    for s in summary:
        a=s["gsm"]
        if a["n"]:
            lines.append(f"| {tag(s)} | {a['n']} | {a['stopped_at_intermediate']} | {a['wrong_final_operator']} | {a['returned_final_operand']} | {a['unparsed']} |")
    lines+=["","对自然题，单次错误选择不足以区分概念误解、算术笔误、变量追踪错误或选项干扰。程序统计给出可证的数值匹配，菜单扰动通过同一个题面、不同候选的实际选择直接衡量选项敏感性。","",
            "## 实际运行协议与可用原题","","| 运行 | 模型 | 推理模式 | 生成 token 上限 | 原生数学 | 可控程序 | GSM8K-MC | 逐题记录中的协议 |","|---|---|---|---:|---:|---:|---:|---|"]
    for s in summary:
        lines.append(f"| {tag(s)} | {rendered(s['model'])} | {s['mode']} | {s['generation_budget'] or '—'} | {s['native']['n']} | {s['register']['n']} | {s['gsm']['n']} | {rendered(s['protocol'] or '未记录')} |")
    lines+=["",
            "[逐题错误清单](../results/system_one_math_20261203/errors/wrong_items.jsonl) · [汇总与示例原始概率](../results/system_one_math_20261203/errors/summary.json)"]
    DOC.write_text("\n".join(lines)+"\n",encoding="utf8")
    print(f"{len(summary)} run/protocol cells; {len(errors)} wrong original observations across cells")


if __name__=="__main__":
    main()
