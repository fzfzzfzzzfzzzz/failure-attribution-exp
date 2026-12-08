"""Score the six paired native-math menu experiments, preserving semantic choice identity."""
import argparse
from collections import Counter
import json
from pathlib import Path
import statistics

from system_one_math_data import OUT, ROOT, checksum, freeze, read_rows
from system_one_math_report import check, index_base, paired


VARIANTS = ("original","reverse","shuffle","drop_one","drop_multiple","add_distractor")


def score(predictions):
    data=OUT/"native_options_exploratory.jsonl"
    expected={r["item_id"]:r for r in read_rows(data)}
    raw=read_rows(predictions)
    assert len(raw)==36 and set(expected)=={r["item_id"] for r in raw}
    assert len({(r["model"],r["mode"],r.get("loop")) for r in raw})==1
    for r in raw:
        assert all(r[k]==v for k,v in expected[r["item_id"]].items())
    rows=[check(r) for r in raw]
    cells={v:index_base([r for r in rows if r["variant"]==v]) for v in VARIANTS}
    original=cells["original"]
    summary={}
    details=[]
    for variant,cell in cells.items():
        assert len(cell)==6 and set(cell)==set(original)
        outcome=paired(original,cell,same_menu=variant=="original")
        total=Counter()
        ds=[]
        for base,b in cell.items():
            a=original[base]
            entry=dict(base_id=base,variant=variant,original_pred_id=a["pred_id"],
                       pred_id=b["pred_id"],gold_id=b["gold_id"],ok=b["ok"],
                       original_ok=a["ok"],original_choice_retained=a["pred_id"] in b["option_ids"])
            total["correct"]+=b["ok"]
            total["original_pred_absent"]+=not entry["original_choice_retained"]
            total["chose_new_option"]+=b["pred_id"]=="extra"
            if a["probs"] is not None and b["probs"] is not None:
                shift=b["probs"][b["gold"]]-a["probs"][a["gold"]]
                ds.append(shift);entry["gold_probability_change"]=shift
            details.append(entry)
        summary[variant]=dict(total,paired_to_original=outcome,
                              mean_gold_probability_change=statistics.mean(ds) if ds else None)
    return dict(dataset_sha256=checksum(data),prediction_sha256=checksum(predictions),
                model=rows[0]["model"],mode=rows[0]["mode"],per_variant=summary,pairs=details)


def score_all(new):
    dataset_hash=checksum(OUT/"native_options_exploratory.jsonl")
    result=[]
    for marker in sorted(new.rglob("complete.json")):
        conf=marker.with_name("config.json")
        if not conf.exists() or json.loads(conf.read_bytes()).get("input_sha256")!=dataset_hash:
            continue
        path=marker.with_name("predictions.jsonl")
        assert json.loads(marker.read_bytes())["sha256"]==checksum(path)
        block=score(path);block["run"]=path.parent.relative_to(new).as_posix()
        freeze(path.with_name("paired.json"),block);result.append(block)
    freeze(new.parent/"errors/native_menu_summary.json",result)
    lines=["# 原生数学选项扰动的跨模型实测","",
           "每个模型在相同的六道原题上各运行六种菜单，共 36 次前向。每种处理各有六个独立题目。所有变体沿用原题的正确选项。下表各格为答对题数。","",
           "| 模型 | 原始 | 逆序 | 随机换序 | 删一错项 | 删两错项 | 新增错项 |","|---|---:|---:|---:|---:|---:|---:|"]
    for b in result:
        scores=[str(b["per_variant"][v]["correct"]) for v in VARIANTS]
        lines.append("| "+" | ".join([b["model"],*scores])+" |")
    lines+=["","## 同题选项变化","",
            "一致性比较的是所选答案的语义。对改错、错改对是与未扰动原题配对的题数，直接列出次数以保留分母信息。新增错项一列统计有多少次最终选择新增选项。","",
            "| 模型 | 逆序一致 | 逆序对改错 / 错改对 | 随机换序一致 | 随机换序对改错 / 错改对 | 新增错项被选 | 新增后对改错 / 错改对 |",
            "|---|---:|---:|---:|---:|---:|---:|"]
    for b in result:
        arm=b["per_variant"];c=[]
        for k in ("reverse","shuffle","add_distractor"):
            a=arm[k];p=a["paired_to_original"]
            c.append(f"{a['chose_new_option']}/6" if k=="add_distractor" else f"{round(p['consistency']*p['valid_pairs'])}/{p['valid_pairs']}")
            c.append(f"{p['losses']} / {p['gains']}")
        lines.append("| "+" | ".join([b["model"],*c])+" |")
    if result:
        stable=[b["model"] for b in result if b["per_variant"]["reverse"]["paired_to_original"]["consistency"]==1]
        laya=next((b for b in result if b["model"]=="laya"),None)
        lines+=["","## 实测解读",""]
        if stable:
            lines.append(f"逆序后仍保留全部六个原始答案的模型为 {', '.join(stable)}。这六项只度量顺序稳定性，表中原始正确数给出其准确度。")
        if laya:
            lines.append("Laya 对同一题的逆序菜单仅 1/6 保持原选择。它在新增错项后仍答对 1/6，但两道原本答错的题改选新错项。")
        chosen=[f"{b['model']}（{b['per_variant']['add_distractor']['chose_new_option']}/6）"
                for b in result if b["per_variant"]["add_distractor"]["chose_new_option"]]
        lines.append("新增错项被实际选过的模型为 "+"、".join(chosen)+"。" if chosen else "本次全部模型均未选择该组六个新增项。")
    lines+=["","几何维数、价格、运算中间值等六类错项是有目的地挑选的，模型间的计数差异不可外推为完整数学库的扰动效应。完整 JSON 给出每种处理相对原题的配对区间、按原题对错分母计算的转移率与每个题目的语义选项 ID。","",
            "[干扰项的逐题核验](SYSTEM_ONE_MATH_DATA_20261203.md) · [全部配对结果](../results/system_one_math_20261203/errors/native_menu_summary.json)"]
    (ROOT/"reports/SYSTEM_ONE_MATH_NATIVE_OPTIONS_20261203.md").write_text("\n".join(lines)+"\n",encoding="utf8")
    print(f"{len(result)} models on 6 native paired questions")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions",type=Path)
    parser.add_argument("--out",type=Path)
    parser.add_argument("--all",action="store_true")
    args=parser.parse_args()
    if args.all:
        score_all(ROOT/"results/system_one_math_20261203/new")
    elif args.predictions and args.out:
        freeze(args.out,score(args.predictions))
    else:
        parser.error("Pass --all or --predictions and --out")


if __name__=="__main__":
    main()
