"""Verify completed work, pick one frozen main panel per arm and regenerate analysis."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

from system_one_math_leaderboard import main as leaderboard
from system_one_math_report import check, records, write_report


def verify(path):
    raw = path.read_bytes()
    done = json.loads((path.parent/"complete.json").read_bytes())
    rows = [json.loads(s) for s in raw.splitlines() if s.strip()]
    if hashlib.sha256(raw).hexdigest()!=done["sha256"] or len(rows)!=done["rows"]:
        raise ValueError(f"Run did not match its completion record: {path}")
    keys = {(r["model"],r["mode"],r.get("loop"),r["revision"]) for r in rows}
    if len(keys)!=1 or len(rows)!=len({r["item_id"] for r in rows}):
        raise ValueError(f"Mixed arms or duplicate items: {path}")
    return next(iter(keys)),rows


def main(root, data):
    out = root/"analysis"
    out.mkdir(parents=True, exist_ok=True)
    core = {r["item_id"]:r for r in records(data/"core.jsonl")}
    extra = {r["item_id"]:r for r in records(data/"native_options_exploratory.jsonl")}
    runs = {"main":{}, "menus":{}}
    manifest = []
    files=sorted((root/"new").glob("*/predictions.jsonl"))+sorted((root/"large_control").glob("*/predictions.jsonl"))
    def run_name(file):
        return file.parent.name if file.parent.parent.name=="new" else file.parent.relative_to(root).as_posix()
    for file in files:
        if not (file.parent/"complete.json").is_file():
            continue
        arm,rows = verify(file)
        cfg = json.loads((file.parent/"config.json").read_bytes())
        if (cfg.get("cap") or 0) > 1024:
            manifest.append(dict(run=file.parent.name,model=arm[0],mode=arm[1],loop=arm[2],revision=arm[3],
                panel="exploratory_generation_budget",rows=len(rows),sha256=hashlib.sha256(file.read_bytes()).hexdigest()))
            continue
        # Distinguish the six-question option experiment by its complete menu of variants.
        group = "menus" if all(r["item_id"] in extra for r in rows) and any(r["variant"]!="original" for r in rows) else "main"
        source = extra if group=="menus" else core
        for r in rows:
            expected = source.get(r["item_id"])
            if expected is None or any(expected[k] != r[k] for k in ("question","choices","gold","option_ids")):
                raise ValueError(f"{file}: question, menu or label mismatched for {r['item_id']}")
        key=(arm[0],arm[1],arm[2])
        previous = runs[group].setdefault(key, [])
        if previous and previous[0][0][3] != arm[3]:
            raise ValueError(f"Multiple revisions of {arm[0]}")
        previous.append((arm,file,rows))
        manifest.append(dict(run=run_name(file),model=arm[0],mode=arm[1],loop=arm[2],revision=arm[3],
            panel=group,rows=len(rows),sha256=hashlib.sha256(file.read_bytes()).hexdigest()))
    combined = {}
    selection = {}
    for group, by_arm in runs.items():
        combined[group] = []
        selection[group] = []
        for k, batches in by_arm.items():
            batches.sort(key=lambda x: -len(x[2]))
            preferred, source_for, strength, added = {}, {}, {}, []
            for arm,file,rows in batches:
                coverage=Counter(r["group"] for r in rows)
                for r in rows:
                    q=r["item_id"]
                    score=(coverage[r["group"]],len(rows))
                    if q not in strength or score>strength[q]:
                        preferred[q],source_for[q],strength[q]=r,file,score
            counts=Counter(source_for.values())
            appearances=Counter(r["item_id"] for _,_,rows in batches for r in rows)
            for arm,file,rows in batches:
                overlap=sum(appearances[r["item_id"]]>1 for r in rows)
                disagreements=sum(r["pred"]!=preferred[r["item_id"]]["pred"] for r in rows)
                added.append(dict(run=run_name(file),added=counts[file],overlap=overlap,different_choices=disagreements))
            target = batches[0][1]
            if counts[target] != len(preferred):
                target = out/"joined"/(group+"_"+"_".join(str(x) for x in k)+".jsonl")
                target.parent.mkdir(exist_ok=True)
                with target.open("w",encoding="utf-8",newline="\n") as stream:
                    for r in preferred.values():
                        stream.write(json.dumps(r,ensure_ascii=False,allow_nan=False)+"\n")
            combined[group].append((batches[0][0],target,list(preferred.values())))
            selection[group].append(dict(arm=k,runs=added,analysis_file=target.as_posix()))
    primary = combined["main"]
    if not primary:
        raise ValueError("No completed main runs")
    leaderboard(data,[file for _,file,_ in primary],root/"rankings")
    for name, selected in combined.items():
        if not selected:
            continue
        body=[check(r) for _,_,rows in selected for r in rows]
        write_report(body, out/name, "本轮逐题统计" if name=="main" else "六道原生数学题的选项扰动")
    (out/"runs.json").write_text(json.dumps(dict(runs=manifest, selected=selection),indent=2,ensure_ascii=False)+"\n",encoding="utf-8")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,default=Path("results/system_one_math_20261203"))
    p.add_argument("--data",type=Path,default=Path("data/processed/system_one_math_20261203"))
    a=p.parse_args()
    main(a.root,a.data)
