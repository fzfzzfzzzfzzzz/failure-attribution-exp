"""Swap only the chosen middle-layer slot, with every other state held at the anchor."""
from collections import defaultdict
import json

import numpy as np
import torch

from system_one_candidate_reader_model import load_deployment
from system_one_fact_following_freeze import ROOT, digest, lines, serialize, write
from system_one_fact_following_memory import vector, as_prediction
from system_one_fact_following_score import SEEDS, SLOTS, csv_bytes, pair_score, draw_questions
from system_one_fact_positions_inputs import RUN


def single_swap(anchor_bank, other_bank, slot):
    count = len(anchor_bank) // 2
    assert anchor_bank.shape == other_bank.shape and count == 8 and 0 <= slot < count
    result = anchor_bank.clone()
    selected = [slot, count+slot]
    result[selected] = other_bank[selected]
    other = [i for i in range(2*count) if i not in selected]
    assert torch.equal(result[other], anchor_bank[other])
    return result


def take_bank(features, positions):
    index = torch.tensor(positions, dtype=torch.long) - 1
    assert len(index)==8 and len(set(positions))==8 and index.min()>=0
    return torch.cat((features["stem16"][index],features["stem24"][index]), dim=0)


def summarize(records):
    results = []
    data = {(r["qid"],r["strategy"],r["method"],r["seed"],r["anchor"]):r for r in records}
    scopes = {
        "primary": {r["qid"] for r in records if r["panel"]=="primary"},
        "primary_same_length": {r["qid"] for r in records if r["panel"]=="primary" and r["same_token_length"]},
        "archive": {r["qid"] for r in records if r["panel"]=="archive"}}
    for scope, ids in scopes.items():
        keys = sorted(ids)
        draws = draw_questions([(scope,"AQuA-RAT",k) for k in keys])
        tables = {}
        for strategy in ("equal","fact","near"):
            for method in ("native","decision","candidate"):
                seeds = [None] if method=="native" else SEEDS
                for criterion in ("joint_logp","joint_logit","correct_switch"):
                    hit = np.array([[all(data[k,strategy,method,seed,a][criterion] for a in ("original","edited"))
                                     for seed in seeds] for k in keys])
                    tables[strategy,method,criterion]=hit.mean(axis=1)
                    results.append(dict(scope=scope,stat="both_anchors",strategy=strategy,method=method,
                                        metric=criterion,n=len(keys),n_all_seeds=int(hit.all(axis=1).sum()),
                                        mean=float(hit.mean()),ci_low=None,ci_high=None))
        for criterion in ("joint_logp","correct_switch"):
            contrasts = [("fact", "candidate", "fact", "decision"),
                         ("fact", "candidate", "equal", "candidate"),("fact","candidate","near","candidate")]
            for s1,m1,s2,m2 in contrasts:
                diff=tables[s1,m1,criterion]-tables[s2,m2,criterion]
                lo,hi=np.quantile(diff[draws].mean(axis=1),[.025,.975])
                results.append(dict(scope=scope,stat="paired_difference",strategy=f"{s1}-{s2}",
                                    method=f"{m1}-{m2}",metric=criterion,n=len(keys),n_all_seeds=None,
                                    mean=float(diff.mean()),ci_low=float(lo),ci_high=float(hi)))
    return results


@torch.inference_mode()
def run():
    torch.set_num_threads(2)
    feats_path=RUN/"online/features.pt"
    feats=torch.load(feats_path,map_location="cpu",weights_only=True)
    positions={r["opaque_id"]:r for r in lines(RUN/"design/positions.jsonl")}
    pairs=lines(RUN/"design/pairs.jsonl")
    assert len(pairs)==15 and len(positions)==len(feats)==30
    prior=ROOT/"results/system_one_candidate_reader_20261203"
    hashes=json.loads((prior/"online/settings.json").read_bytes())["checkpoints"]
    heads={("native",None):None}
    for method,seed in SLOTS[1:]:
        tag=("shared" if method=="decision" else method)+f"_s{seed}"
        path=prior/f"fit/checkpoints/{tag}.pt"
        assert digest(path)==hashes[tag]
        heads[method,seed]=load_deployment(path,"cpu")
    out=[]
    for p in pairs:
        ids=[p["original_id"],p["edited_id"]]
        pos=[positions[i] for i in ids]
        # The design row identifies an ordinal shared by the two endpoints.
        slot=pos[0]["slot_index"]
        assert slot==pos[1]["slot_index"]
        order=[c["id"] for c in p["candidates"]]
        equal_length=len(feats[ids[0]]["stem16"])==len(feats[ids[1]]["stem16"])
        for strategy in ("equal","fact","near"):
            banks=[take_bank(feats[i],row["positions"][strategy]) for i,row in zip(ids,pos,strict=True)]
            for j,anchor in enumerate(("original","edited")):
                own=banks[j]
                swapped=single_swap(own,banks[1-j],slot)
                before,after=(own,swapped) if j==0 else (swapped,own)
                for (method,seed),head in heads.items():
                    old,new=(as_prediction(vector(head,feats[ids[j]],bank),order) for bank in (before,after))
                    row=pair_score(p,old,new)
                    if method=="native":
                        assert old==new and not row["joint_logp"]
                    out.append(dict(qid=p["qid"],panel=p["panel"],original_id=ids[0],edited_id=ids[1],
                                    strategy=strategy,method=method,seed=seed,anchor=anchor,slot_index=slot,
                                    same_token_length=equal_length,gold_original=p["gold_original"],
                                    gold_edited=p["gold_edited"],**row))
    assert len(out)==15*3*2*7 and sum(r["same_token_length"] for r in out if r["panel"]=="primary")==8*3*2*7
    dest=RUN/"single_slot"
    write(dest/"scored.jsonl", serialize(out))
    write(dest/"summary.csv", csv_bytes(summarize(out)))
    provenance=dict(questions=len(pairs),rows=len(out),options=sum(len(r["candidates"]) for r in out),
                    position_sha256=digest(RUN/"design/positions.jsonl"),feature_sha256=digest(feats_path),
                    score_sha256=digest(dest/"scored.jsonl"),summary_sha256=digest(dest/"summary.csv"))
    write(dest/"verification.json",json.dumps(provenance,indent=2).encode())
    print(provenance)


if __name__=="__main__":
    run()
