"""Offline scoring, after freezing all predictions. No model or network access."""
import csv
import hashlib
from itertools import combinations
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
C = ROOT / "results/pruning_abcd_20261213/C"
D = C.parent/"D"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load(path):
    return json.loads(path.read_bytes())


def records(path):
    return [json.loads(line) for line in path.read_bytes().splitlines()]


def table(path):
    with path.open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def check(mode, inputs):
    d = HERE/(mode+"_fp32")
    setup = load(d/"setup.json")
    done = load(d/"complete.json")
    assert sha(d/"setup.json")==done["setup_sha256"]
    assert sha(d/"predictions.jsonl")==done["predictions_sha256"]
    assert sha(C/"inputs.jsonl")==setup["input_sha256"]
    assert sha(HERE/"infer.py")==setup["script"] and setup["mode"]==mode and setup["precision"]=="fp32"
    data = records(d/"predictions.jsonl")
    out = {(r["qid"],r["arm"]): r for r in data}
    assert done["rows"]==len(data)==len(out)==(402 if mode=="raw" else 134)
    for (q,arm),r in out.items():
        assert inputs[q]["views"][arm]==r["order"] and (arm=="single" or mode=="raw")
        assert len(r["order"])==len(r["logits"]) and np.isfinite(r["logits"]).all()
        assert r["choice"]==r["order"][np.argmax(r["logits"])]
        assert r["input_tokens"]<=8192 and r["reserve"]+r["state_tokens"]<=8192
    return out


def quantiles(values):
    return dict(zip(["min","median","p95","max"],map(float,np.quantile(values,[0,.5,.95,1]))))


def bootstrap(inputs, diff):
    by_group = {}
    for q,v in diff.items():
        by_group.setdefault(inputs[q]["group"],[]).append(v)
    assert len(by_group)==124
    draw = np.random.default_rng(20261213).integers(0,len(by_group),(10000,len(by_group)))
    den = np.array([len(g) for g in by_group.values()])
    num = np.array([sum(g) for g in by_group.values()])
    boot = num[draw].sum(1)/den[draw].sum(1)
    return dict(pct=100*np.mean(list(diff.values())), ci95_pct=np.quantile(100*boot,[.025,.975]).tolist())


def aggregate(rs):
    return dict(n=len(rs), n_kept=sum(i["kept"] for i in rs),
                hit_A=sum(i["a_hit"] for i in rs), hit_B=sum(i["b_hit"] for i in rs),
                hit_C=sum(i["c_hit"] for i in rs), A_to_C=sum(i["a"]!=i["c"] for i in rs),
                A_to_C_kept=sum(i["a"]!=i["c"] and i["kept"] for i in rs),
                B_to_C=sum(i["b"]!=i["c"] for i in rs),
                strict_B_to_C=sum(i["strict"] for i in rs),
                bc_gain=sum(not i["b_hit"] and i["c_hit"] for i in rs),
                bc_loss=sum(i["b_hit"] and not i["c_hit"] for i in rs),
                ties=sum(i["tie"] for i in rs),
                all_pairs=sum(i["pairs"] for i in rs),
                rank_reversals=sum(i["reversed_pairs"] for i in rs),
                traces_with_rank_reversal=sum(i["reversed_pairs"]>0 for i in rs),
                rank_reversals_both_margins_above_1e_3=sum(i["clear_reversals"] for i in rs),
                traces_with_clear_reversal=sum(i["clear_reversals"]>0 for i in rs),
                max_abs_logit_drift=quantiles([i["max_abs_logit"] for i in rs]),
                max_pairwise_gap_drift=quantiles([i["max_gap"] for i in rs]),
                pairwise_gap_drift_above_1e_3=sum(i["max_gap"]>1e-3 for i in rs))


def main():
    inputs = {x["qid"]: x for x in records(C/"inputs.jsonl")}
    protocol = load(C/"protocol.json")
    assert sha(C/"inputs.jsonl")==protocol["inputs_sha256"] and len(inputs)==134
    raw = check("raw",inputs)
    anchor = check("anchor", inputs) if (HERE/"anchor_fp32/complete.json").exists() else None
    # No labels are consulted before the predictions' manifests have been verified.
    f = ROOT/"results/kev_scale_stability_20261203/labels.jsonl"
    assert sha(f)==protocol["labels_sha256"]
    gold = {r["qid"]:r["gold"] for r in records(f) if r["dataset"]=="Who&When"}
    assert inputs.keys()==gold.keys()
    audit = load(C/"analysis/audit.json")
    assert audit["paired_sha256"] == sha(C/"analysis/paired.csv")
    peers = {}
    common = set(inputs)
    for r in table(C/"analysis/paired.csv"):
        if r["arm"]=="single":
            q = r["qid"]
            assert gold[q] == [r["gold"]]
            peers.setdefault(r["model"],{})[q] = int(r["a_correct"])
            if not int(r["original_kept"]):
                common.discard(q)
    # D's local tree has the same states and candidates, but passes step IDs
    # as native keys rather than repeating them in the descriptive text.
    d = {x["qid"]:x for x in records(D/"inputs.jsonl")}
    assert sha(D/"inputs.jsonl")==load(D/"freeze.json")["inputs_sha256"]
    for q,x in inputs.items():
        assert d[q]["state"]==x["state"] and d[q]["instruction"]==x["instruction"]
        assert list(x["options"].items())==[(k,k+" | "+v) for k,v in d[q]["menu"].items()]
    for r in table(D/"gpu/cases.csv"):
        if r["arm"]=="hybrid":
            q = r["qid"]
            assert gold[q] == [r["gold"]]
            if r["model"]=="tree":
                peers.setdefault("D_local_tree",{})[q] = int(r["a_correct"])
            elif r["model"]=="native":
                assert int(r["a_correct"])==peers["kev-4b"][q]
    assert all(g.keys()==inputs.keys() for g in peers.values())
    arms = {"reverse":raw,"single":raw}
    if anchor is not None:
        arms["single_fixed_sep"] = anchor
    cases = []
    report = dict(inputs=sha(C/"inputs.jsonl"),labels=sha(f),reference_C=sha(C/"analysis/paired.csv"),
                  reference_D=sha(D/"gpu/cases.csv"),groups=len({x["group"] for x in inputs.values()}),
                  views=len(raw), extra_truncations=0, tokens=quantiles([i["input_tokens"] for i in raw.values()]),
                  original_tokens=quantiles([raw[q,"original"]["input_tokens"] for q in inputs]),
                  forward_s=sum(i["elapsed"] for i in raw.values()), arms={})
    correct = {}
    for arm,source in arms.items():
        post_arm = "single" if arm=="single_fixed_sep" else arm
        for q in inputs:
            y, = gold[q]
            orig, new = raw[q,"original"], source[q,post_arm]
            assert y in new["order"]
            assert orig["prefix_tokens"]==new["prefix_tokens"]
            if arm=="single_fixed_sep":
                assert new["sep_pos"]==orig["sep_pos"]
            else:
                assert new["sep_pos"]==new["input_tokens"]-1
            z = dict(zip(orig["order"],orig["logits"]))
            v = dict(zip(new["order"],new["logits"]))
            a, c = orig["choice"],new["choice"]
            b = max((k for k in z if k in v), key=z.get)
            assert b==a or a not in v
            drift = [v[k]-z[k] for k in v]
            pairs = [(z[i]-z[j],v[i]-v[j]) for i,j in combinations(v,2)]
            flips = [(s,t) for s,t in pairs if s*t<0]
            if arm=="single" and a not in v:
                common.discard(q)
            correct[q]=int(a==y)
            cases.append(dict(qid=q, arm=arm, a=a,b=b,c=c,kept=int(a in v),
                              a_hit=int(a==y), b_hit=int(b==y),c_hit=int(c==y),
                              strict=int(z[b]>z[c] and v[c]>v[b]),
                              tie=int(sum(z[k]==z[b] for k in v)>1 or sum(v[k]==v[c] for k in v)>1),
                              pairs=len(pairs), reversed_pairs=len(flips),
                              clear_reversals=sum(min(abs(s),abs(t))>1e-3 for s,t in flips),
                              max_abs_logit=max(map(abs,drift)), max_gap=max(drift)-min(drift),
                              sep_pos_delta=new["sep_pos"]-orig["sep_pos"]))
    for arm in arms:
        subset = [i for i in cases if i["arm"]==arm]
        report["arms"][arm] = aggregate(subset)
        if arm!="reverse":
            report["arms"][arm]["common_original_winner_kept_C"] = aggregate([i for i in subset if i["qid"] in common])
    report["original"] = dict(n=len(inputs),correct=sum(correct.values()), **bootstrap(inputs,correct))
    report["original_vs"] = {m:dict(other_correct=sum(p.values()),wins=sum(correct[q]>p[q] for q in inputs),
                                      losses=sum(correct[q]<p[q] for q in inputs),
                                      **bootstrap(inputs,{q:correct[q]-p[q] for q in inputs}))
                             for m,p in peers.items()}
    folder = HERE/("anchor_fp32" if anchor else "raw_fp32")
    with (folder/"cases.csv").open("w",newline="",encoding="utf-8") as f:
        writer=csv.DictWriter(f,fieldnames=cases[0])
        writer.writeheader()
        writer.writerows(cases)
    report["cases_sha256"]=sha(folder/"cases.csv")
    report["score_sha256"]=sha(Path(__file__))
    (folder/"summary.json").write_bytes((json.dumps(report,indent=2,allow_nan=False)+"\n").encode())
    print(json.dumps(report,indent=2,allow_nan=False))


if __name__=="__main__":
    main()
