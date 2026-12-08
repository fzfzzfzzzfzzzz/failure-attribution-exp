"""Calculate matched native-math rankings on the two prespecified nested panels."""
import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path

import numpy as np

from system_one_math_report import AUDITED_LABELS, ROUNDING_ITEM, check, metrics, records


def write_csv(path, rows):
    if not rows:
        return
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        w = csv.DictWriter(stream, fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        w.writeheader()
        w.writerows(rows)


def main(data, files, out):
    out.mkdir(parents=True, exist_ok=True)
    arms = defaultdict(dict)
    for f in files:
        for row in records(f):
            if row["group"] != "native_math" or row["variant"] != "original":
                continue
            arm = (row["model"], row["mode"], row.get("loop"))
            # A released recurrent model is represented by its final deployed budget.
            final_budget=4 if row["model"].startswith("lev-") else 8
            if row.get("loop") not in (None, final_budget):
                continue
            item = row["item_id"]
            r = check(row)
            if item in arms[arm]:
                raise ValueError(f"Overlapping input files in leaderboard: {arm} {item}")
            arms[arm][item] = r
    ranks, differences, domains, controls = [], [], [], []
    overlap_file = Path(__file__).resolve().parents[1] / "configs/system_one_math_training_overlap_20261203.json"
    overlap = json.loads(overlap_file.read_bytes())
    filters = {"official": set(), "omit_two": set(AUDITED_LABELS),
               "omit_three": set(AUDITED_LABELS) | {ROUNDING_ITEM},
               "exclude_development_exact_or_expanded": set(overlap["exclude_development_exact_or_expanded"]),
               "exclude_development_plus_locked_test": set(overlap["exclude_development_plus_locked_test"])}
    for panel in ("core", "compact"):
        source = {r["item_id"]:r for r in records(data/(panel+".jsonl"))
                  if r["group"]=="native_math" and r["variant"]=="original"}
        for family in ("decision","backbone"):
            eligible = {a:rs for a,rs in arms.items() if (a[1]=="decision")==(family=="decision")
                        and len(rs.keys() & source.keys()) >= .95*len(source)}
            if not eligible:
                continue
            shared = set(source).intersection(*(set(v) for v in eligible.values()))
            for tag, omit in filters.items():
                ids = sorted(shared - omit)
                groups = defaultdict(list)
                for i, q in enumerate(ids):
                    groups[source[q]["benchmark"]].append(i)
                candidates = {}
                for arm,rs in eligible.items():
                    values = []
                    for q in ids:
                        gold = source[q]
                        if any(rs[q][k] != gold[k] for k in ("question","choices","gold","option_ids")):
                            raise ValueError(f"Menu or scoring label mismatch on {q}")
                        values.append(rs[q])
                    scores = np.array([r["ok"] for r in values],dtype=float)
                    candidates[arm] = scores
                    macro = float(np.mean([scores[g].mean() for g in groups.values()]))
                    meta = dict(panel=panel,family=family,condition=tag,model=arm[0],mode=arm[1],
                                loop=arm[2],available=len(rs.keys() & source.keys()),target=len(source))
                    ranks.append(dict(**meta,macro_accuracy=macro,**metrics(values)))
                    if tag=="official":
                        for group, idx in groups.items():
                            domains.append(dict(**meta,benchmark=group,n=len(idx),correct=int(scores[idx].sum()),
                                                accuracy=scores[idx].mean()))
                # Resample intact questions independently within each benchmark, then weight benchmarks equally.
                seed = np.random.default_rng(20261203)
                boot = [seed.choice(g,(10000,len(g))) for g in groups.values()]
                for a,left in sorted(candidates.items(), key=str):
                    for b,right in sorted(candidates.items(), key=str):
                        if str(a) >= str(b):
                            continue
                        delta = right-left
                        mean_delta = float(np.mean([delta[g].mean() for g in groups.values()]))
                        distribution = np.mean([delta[s].mean(1) for s in boot],axis=0)
                        low, high = np.quantile(distribution,[.025,.975])
                        differences.append(dict(panel=panel,family=family,condition=tag,left=a[0]+"/"+a[1],
                            right=b[0]+"/"+b[1],n=len(ids),gains=int((delta>0).sum()),
                            losses=int((delta<0).sum()),macro_delta=mean_delta,ci_low=low,ci_high=high))
    matches={"kev-0.8b":"Qwen3.5-0.8B-Base","kev-4b":"Qwen3.5-4B-Base",
             "kev-9b":"Qwen3.5-9B-Base","jeff-4b":"Qwen3.5-4B","jeva-4b":"Qwen3.5-4B",
             "clef-flash":"Qwen3.5-9B","decider-flash":"Qwen3.5-4B","jevk5-4b":"Qwen3.5-4B",
             "kev-27b":"Qwen3.8-27B","clef":"Qwen3.8-27B",
             "sansi-1.4b":"ouro-1.4b","sansi-2.6b":"ouro-2.6b"}
    for (left,mode,loop),rs in arms.items():
        if mode!="decision" or left not in matches:
            continue
        for (right,readout,rightloop),other in arms.items():
            if right!=matches[left]:
                continue
            for panel in ("core","compact"):
                src={r["item_id"] for r in records(data/(panel+".jsonl"))
                     if r["variant"]=="original" and r["group"]=="native_math"}
                ids=sorted(src & rs.keys() & other.keys())
                if len(ids)<.95*len(src):
                    continue
                groups=defaultdict(list)
                for i,q in enumerate(ids):
                    if any(rs[q][k]!=other[q][k] for k in ("question","choices","gold")):
                        raise ValueError("Backbone comparison menu mismatch")
                    groups[rs[q]["benchmark"]].append(i)
                delta=np.array([int(other[q]["ok"])-int(rs[q]["ok"]) for q in ids])
                rng=np.random.default_rng(20261203)
                boot=np.mean([delta[rng.choice(ix,(10000,len(ix)))].mean(1) for ix in groups.values()],axis=0)
                lo,hi=np.quantile(boot,[.025,.975])
                controls.append(dict(panel=panel,decision=left,control=right,mode=readout,n=len(ids),
                    decision_correct=sum(rs[q]["ok"] for q in ids),control_correct=sum(other[q]["ok"] for q in ids),
                    no_letter=sum(other[q]["pred"] is None for q in ids),at_token_cap=sum(bool(other[q].get("hit_cap")) for q in ids),
                    delta=float(np.mean([delta[ix].mean() for ix in groups.values()])),ci_low=lo,ci_high=hi,
                    gains=int((delta>0).sum()),losses=int((delta<0).sum())))
    write_csv(out/"backbone_pairs.csv",controls)
    write_csv(out/"rankings.csv", ranks)
    write_csv(out/"paired_rankings.csv", differences)
    write_csv(out/"domains.csv", domains)


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=Path("data/processed/system_one_math_20261203"))
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("files", nargs="+", type=Path)
    a=p.parse_args()
    main(a.data,a.files,a.out)
