"""Audit full-menu and protected deletions against the frozen Who&When input."""
from collections import defaultdict
from pathlib import Path
import csv
import json
import math
import random


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/qwen35_who_20261201"
INPUT = ROOT / "results/kev_protected_menu_20261201/inputs.jsonl"


def read(path):
    return [json.loads(s) for s in path.read_text(encoding="utf8").splitlines()]


def audit(scores, labels):
    assert list(scores["logits"]) == labels and all(map(math.isfinite, scores["logits"].values()))
    assert scores["winner"] == max(labels, key=scores["logits"].get)
    return sum(value == max(scores["logits"].values()) for value in scores["logits"].values()) > 1


def summarize(rows):
    return dict(n=len(rows), baseline=sum(r["before_correct"] for r in rows),
                final=sum(r["after_correct"] for r in rows), flips=sum(r["flip"] for r in rows),
                harms=sum(r["harm"] for r in rows), rescues=sum(r["rescue"] for r in rows),
                wrong_to_other_wrong=sum(r["flip"] and not (r["harm"] or r["rescue"]) for r in rows),
                ties_before=sum(r["tie_before"] for r in rows), ties_after=sum(r["tie_after"] for r in rows))


def clustered_interval(rows, differences):
    groups = defaultdict(list)
    for row, diff in zip(rows, differences, strict=True):
        groups[row["group_id"]].append(diff)
    blocks = [(sum(v),len(v)) for v in groups.values()]
    rng = random.Random(20261201)
    rates = []
    for _ in range(10000):
        draw = rng.choices(blocks, k=len(blocks))
        rates.append(100*sum(v for v,_ in draw)/sum(n for _,n in draw))
    rates.sort()
    return [round(rates[249], 2),round(rates[9749], 2)]


def main():
    questions = {r["id"]:r for r in read(INPUT) if r["dataset"] == "Who&When"}
    data = []
    for name in ("4b","27b"):
        trials = [row for file in sorted(OUT.glob(f"{name}_*of*.jsonl")) for row in read(file)]
        assert len(trials) == len(questions) == len({r["id"] for r in trials}) == 134
        for trial in trials:
            question = questions[trial["id"]]
            labels, gold = list(question["menu"]), question["gold"]
            assert gold == trial["gold"] and trial["group_id"] == question["group_id"]
            for mapping in ("forward","reverse"):
                result = trial["mappings"][mapping]
                full, before = result["full"], result["full"]["winner"]
                tie_before = audit(full,labels)
                eligible = [k for k in labels if k not in (before,gold)]
                for arm, order in (("highest",max),("lowest",min)):
                    removed = result["removed"][arm]
                    assert removed == order(eligible,key=full["logits"].get)
                    tie_after = audit(result[arm],[k for k in labels if k != removed])
                    after = result[arm]["winner"]
                    data.append(dict(model=name,id=trial["id"],group_id=question["group_id"],mapping=mapping,
                                     arm=arm,gold=gold,removed=removed,before=before,after=after,
                                     before_correct=before==gold,after_correct=after==gold,flip=before!=after,
                                     harm=before==gold and after!=gold,rescue=before!=gold and after==gold,
                                     tie_before=tie_before,tie_after=tie_after))
    data.sort(key=lambda r:(r["id"],r["model"],r["mapping"],r["arm"]))
    with (OUT/"paired.csv").open("w",newline="",encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream,data[0].keys())
        writer.writeheader()
        writer.writerows(data)
    blocks = defaultdict(list)
    for row in data:
        blocks[row["model"],row["mapping"],row["arm"]].append(row)
    stats = {"counts":{"_".join(key):summarize(rows) for key,rows in blocks.items()},
             "paired":{}, "mapping_check":{}}
    for mapping in ("forward","reverse"):
        for arm in ("highest","lowest"):
            small = blocks["4b",mapping,arm]
            large = blocks["27b",mapping,arm]
            pairs = list(zip(small,large,strict=True))
            assert all(a["id"]==b["id"] for a,b in pairs)
            common = [(a,b) for a,b in pairs if a["before_correct"] and b["before_correct"]]
            identical = [(a,b) for a,b in pairs if a["removed"]==b["removed"]]
            diff = [int(b["flip"])-int(a["flip"]) for a,b in pairs]
            stats["paired"][f"{mapping}_{arm}"]=dict(
                same_delete=len(identical), same_delete_flips=[sum(p[i]["flip"] for p in identical) for i in (0,1)],
                both_baseline_correct=len(common), harms_on_both_correct=[sum(p[i]["harm"] for p in common) for i in (0,1)],
                flip_difference_pp_27b_minus_4b=round(100*sum(diff)/len(diff),2),
                flip_difference_cluster95=clustered_interval(small,diff))
    for name in ("4b","27b"):
        for arm in ("highest","lowest"):
            pairs = list(zip(blocks[name,"forward",arm],blocks[name,"reverse",arm],strict=True))
            stats["mapping_check"][f"{name}_{arm}"] = dict(
                same_baseline=sum(a["before"]==b["before"] for a,b in pairs),
                harm_in_both=sum(a["harm"] and b["harm"] for a,b in pairs),
                identical_harm_examples=[a["id"] for a,b in pairs if a["harm"] and b["harm"]
                                         and a["removed"]==b["removed"] and a["after"]==b["after"]])
        by_deletion = {mapping:{(r["id"],r["removed"],r["after"]):r["arm"]
                       for r in data if r["model"]==name and r["mapping"]==mapping and r["harm"]}
                       for mapping in ("forward","reverse")}
        forward, reverse = by_deletion["forward"], by_deletion["reverse"]
        stats["mapping_check"][name+"_matched_case"] = [
            dict(id=key[0],removed=key[1],after=key[2],forward_arm=forward[key],reverse_arm=reverse[key])
            for key in sorted(forward.keys() & reverse.keys())]
    (OUT/"summary.json").write_text(json.dumps(stats,indent=2,ensure_ascii=False)+"\n",encoding="utf8")


if __name__ == "__main__":
    main()
