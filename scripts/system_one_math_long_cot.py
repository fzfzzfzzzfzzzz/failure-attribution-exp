"""Select one item per native benchmark by a fixed ID hash for the post-hoc budget check."""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path


def prepare(src, dst):
    groups=defaultdict(list)
    for line in src.read_bytes().splitlines():
        row=json.loads(line)
        key=hashlib.sha256(("system-one-long-cot-20261203/"+row["item_id"]).encode()).digest()
        groups[row["benchmark"]].append((key,line))
    dst.write_bytes(b"\n".join(min(group)[1] for _,group in sorted(groups.items()))+b"\n")


def compare(short,long,out):
    reference={r["item_id"]:r for r in map(json.loads,short.read_bytes().splitlines())}
    pairs=[]
    for b in map(json.loads,long.read_bytes().splitlines()):
        a=reference[b["item_id"]]
        if (a["question"],a["choices"],a["gold"],a["revision"],a["prompt_sha256"]) != (
            b["question"],b["choices"],b["gold"],b["revision"],b["prompt_sha256"]):
            raise ValueError("Budget comparison changed the prompt, label or revision")
        pairs.append({k:b[k] for k in ("item_id","benchmark","gold")} |
                     {"short_pred":a["pred"],"long_pred":b["pred"],"short_tokens":a["output_tokens"],
                      "long_tokens":b["output_tokens"],"short_cap":a["hit_cap"],"long_cap":b["hit_cap"],
                      "same_prefix":b["generated"].startswith(a["generated"])})
    if len(pairs)!=10:raise ValueError("Expected all ten benchmarks")
    out.write_text(json.dumps(pairs,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest="cmd",required=True)
    q=sub.add_parser("prepare");q.add_argument("src",type=Path);q.add_argument("dst",type=Path)
    q=sub.add_parser("compare");q.add_argument("short",type=Path);q.add_argument("long",type=Path);q.add_argument("out",type=Path)
    a=p.parse_args()
    if a.cmd=="prepare":prepare(a.src,a.dst)
    else:compare(a.short,a.long,a.out)
