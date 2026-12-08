"""Verify the structural pilot outputs and summarize development outcomes."""
import argparse
from collections import defaultdict
import hashlib
import json
import math
from pathlib import Path
from statistics import median


def rows(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def key(row):
    return row["dataset"],row["qid"]


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def report(root):
    all_rows = rows(root/"panel.jsonl")
    panel = {key(r):r for r in all_rows}
    dev = {k for k,r in panel.items() if r["split"]=="dev"}
    labels = {key(r):r["gold"] for r in rows(root/"panel_labels.jsonl") if key(r) in dev}
    if len(panel)!=56 or len(labels)!=28:
        raise ValueError("Wrong pilot cohort")
    methods = {}
    for folder in ("structure","trained_query","trained_embedding","short_tokens"):
        pred = root/folder/"predictions.jsonl"
        if json.loads((pred.parent/"complete.json").read_bytes())["sha256"]!=sha(pred):
            raise ValueError(f"Digest mismatch for {folder}")
        for r in rows(pred):
            k = key(r)
            opts = [c["id"] for c in panel[k]["candidates"]]
            name = r["method"]
            data = methods.setdefault(name,{})
            if (list(r["logits"])!=opts or list(r["probs"])!=opts or k in data or
                abs(sum(r["probs"].values())-1)>1e-5 or r["prediction"]!=max(r["logits"],key=r["logits"].get)):
                raise ValueError(f"Broken logits, confidence or row alignment at {k}/{name}")
            data[k]=r
    if len(methods)!=15 or not all(x.keys()==panel.keys() for x in methods.values()):
        raise ValueError("Incomplete structural grid")
    e0 = {key(r):r for r in rows(root/"native/predictions.jsonl") if r["method"]=="E0"}
    if e0.keys()!=panel.keys():
        raise ValueError("Native predictions incomplete")
    gaps={k:max(abs(v-e0[k]["logits"][j]) for j,v in r["logits"].items()) for k,r in methods["struct_native"].items()}
    equal=sum(e0[k]["prediction"]==r["prediction"] for k,r in methods["struct_native"].items())
    all_stats=[]
    for name,rs in methods.items():
        tt = [r["seconds"] for k,r in rs.items() if k in dev and r["seconds"] is not None]
        outcomes = defaultdict(int)
        for k in dev:
            a=e0[k]["prediction"] in labels[k]
            b=rs[k]["prediction"] in labels[k]
            outcomes["correct"]+=b
            outcomes["w2c"]+=(b and not a)
            outcomes["c2w"]+=(a and not b)
        all_stats.append(dict(method=name,**outcomes, n=len(dev), latency_ms=median(tt)*1000 if tt else None))
    checks={}
    for name in ("structure_audit_fp32","structure"):
        a=json.loads((root/name/"parity.json").read_bytes())
        assert len(a)==4 and all(r["pass"] for r in a)
        checks[name]=dict(
            unchanged_early_max=max(r["unchanged_branch_hidden_delta_after_isolation"] for r in a),
            fused_delta_range=[min(r["unchanged_branch_hidden_delta_after_fusion"] for r in a),
                               max(r["unchanged_branch_hidden_delta_after_fusion"] for r in a)],
            hidden_cache_maxlogit=max(r["recurrent_cached_vs_full"]["max_abs"] for r in a),
            filler_cache_maxlogit=max(r["filler_cached_vs_full"]["max_abs"] for r in a),
            all_causal_vs_native=max(r["all_causal_vs_native"]["max_abs"] for r in a))
    embed={k:json.loads((root/"trained_embedding"/(k+"_fit.json")).read_bytes()) for k in ("scratch","decision")}
    info = dict(panel_rows=56, development_rows=len(dev), methods=len(methods), predictions=sum(len(r) for r in methods.values()),
                baseline_parity=dict(same_prediction=equal,n=len(e0),max_logit_delta=max(gaps.values()),median_logit_delta=median(gaps.values())),
                checks=checks, dev_metrics=all_stats, train={k:dict(seconds=v["train_seconds"],peak_mib=v["peak_allocated_mib"],
                nonzero_updates=sum(i["grad_norm"]>0 for i in v["history"]),final_offset_norm=v["history"][-1]["delta_norm"]) for k,v in embed.items()})
    with (root/"structure_dev_summary.json").open("x",encoding="utf-8") as out:
        json.dump(info,out,ensure_ascii=False,indent=2)
    print(json.dumps(info,indent=2))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,required=True)
    report(p.parse_args().root)
