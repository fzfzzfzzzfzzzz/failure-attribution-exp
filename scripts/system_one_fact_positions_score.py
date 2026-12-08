"""Score paired equal, fact and nearby memory sampling at two fixed anchors and both natural endpoints."""
from collections import defaultdict
from dataclasses import dataclass
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from system_one_candidate_reader_model import load_deployment
from system_one_fact_following_memory import ANCHORS, as_prediction, vector
from system_one_fact_following_score import (
    ROOT, ARMS, SEEDS, SLOTS, csv_bytes, draw_questions, frozen, interval, json_bytes, pair_score, rows, sha,
)


BASE = ROOT / "results/system_one_fact_positions_20261203"
PREV = ROOT / "results/system_one_fact_following_20261203"
READER = ROOT / "results/system_one_candidate_reader_20261203"
STRATEGIES = {"equal": "uniform_positions", "fact": "fact_positions", "near": "nearby_positions"}
BINARY = ("joint_logp", "joint_logit", "margin_rises", "correct_switch", "answer_changed",
          "new_logp_rises", "old_logp_falls", "original_correct", "edited_correct")
CONTINUOUS = ("margin_change", "new_logp_change", "old_logp_change", "new_logit_change", "old_logit_change")


def positions_bank(features, positions):
    index = torch.tensor(positions, dtype=torch.int64)-1
    n = features["stem16"].shape[0]
    assert len(positions) == len(set(positions)) == 8 and min(positions) >= 1 and max(positions) <= n
    return torch.cat([features[layer].index_select(0,index) for layer in ("stem16","stem24")],dim=0)


@dataclass
class Inputs:
    pairs: list
    positions: dict
    features: dict
    heads: dict
    previous_equal: dict
    sources: dict


def load_inputs(pair_hash, positions_hash, features_hash):
    pairfile = BASE/"design/pairs.jsonl"
    posfile = BASE/"design/positions.jsonl"
    featfile = BASE/"online/features.pt"
    previous_pairs = PREV/"design/pairs.jsonl"
    previous_features = PREV/"online/features.pt"
    previous_equal = PREV/"memory/scored.jsonl"
    previous_receipt = json.loads((PREV/"online/complete.json").read_bytes())
    previous_design = json.loads((PREV/"design/freeze.json").read_bytes())
    previous_memory = json.loads((PREV/"memory/verification.json").read_bytes())
    annotations=BASE/"design/position_pairs.jsonl"
    pos_manifest=json.loads((BASE/"design/position_manifest.json").read_bytes())
    assert sha(pairfile) == pair_hash and sha(posfile) == positions_hash and sha(featfile) == features_hash
    assert sha(annotations)==pos_manifest["results_sha256"][annotations.name]
    assert positions_hash==pos_manifest["results_sha256"][posfile.name]
    assert sha(previous_features) == previous_receipt["features_sha256"]
    assert sha(previous_equal) == previous_memory["scored_sha256"]
    assert sha(previous_pairs) == previous_design["sha256"][previous_pairs.relative_to(ROOT).as_posix()]
    old = {p["qid"]:p for p in rows(previous_pairs) if p["family"]=="explicit_intermediate"}
    pairs = []
    annotated={r["qid"]:r for r in rows(annotations)}
    for p in rows(pairfile):
        ref = old.pop(p["qid"])
        info=annotated.pop(p["qid"])
        assert p==ref and all(info[k]==ref[k] for k in ("panel","original_id","edited_id"))
        assert isinstance(info["same_token_length"],bool)
        pairs.append({**ref, "same_token_length":info["same_token_length"], "slot_index":info["slot_index"]})
    assert len(pairs)==15 and not old and not annotated
    unique={(p["panel"],p["dataset"],p["base_id"]) for p in pairs}
    assert len(unique)==len(pairs)
    ids={p[f"{a}_id"] for p in pairs for a in ANCHORS}
    positions = {r["opaque_id"]:r for r in rows(posfile)}
    features = torch.load(featfile,map_location="cpu",weights_only=True)
    old_features = torch.load(previous_features,map_location="cpu",weights_only=True)
    assert ids==set(positions)==set(features) and len(ids)==2*len(pairs)
    for opaque in ids:
        f=features[opaque]
        ref=old_features[opaque]
        assert f["stem16"].shape == f["stem24"].shape and f["stem16"].shape[1]==2560
        assert f["stem16"].dtype==f["stem24"].dtype==torch.bfloat16
        for k in ("decision","candidates","native_logits"):
            assert f[k].dtype==ref[k].dtype and torch.equal(f[k],ref[k]),(opaque,k)
        bank = positions_bank(f,positions[opaque]["uniform_positions"])
        assert bank.dtype==ref["memory"].dtype and torch.equal(bank,ref["memory"]),opaque
    del old_features
    scores={}
    for r in rows(previous_equal):
        if r["family"]=="explicit_intermediate":
            k=r["qid"],r["method"],r["seed"],r["anchor"]
            assert k not in scores
            scores[k]=r
    heads = {("native",None):None}
    digests={}
    for m,s in SLOTS[1:]:
        tag=f"{'shared' if m=='decision' else m}_s{s}"
        path=READER/f"fit/checkpoints/{tag}.pt"
        digests[tag]=sha(path)
        heads[m,s]=load_deployment(path,"cpu")
    assert digests==previous_receipt["checkpoint_sha256"]
    assert len(scores)==len(pairs)*len(SLOTS)*len(ANCHORS)
    return Inputs(pairs,positions,features,heads,scores,
                  dict(design_pairs=pair_hash,positions=positions_hash,pair_annotations=sha(annotations),features=features_hash,
                       previous_memory=sha(previous_equal),previous_features=sha(previous_features),
                       previous_pairs=sha(previous_pairs),checkpoints=digests))


@torch.inference_mode()
def score(inputs):
    output=[]
    matched_candidates=0
    for p in inputs.pairs:
        order=[opt["id"] for opt in p["candidates"]]
        fixed=[inputs.features[p[f"{a}_id"]] for a in ANCHORS]
        loc=[inputs.positions[p[f"{a}_id"]] for a in ANCHORS]
        meta={k:p[k] for k in ("panel","dataset","base_id","qid","original_id","edited_id","gold_original",
                                "gold_edited","expected_up","expected_down","original_fact","replacement_fact",
                                "same_token_length","slot_index")}
        for strategy,position_key in STRATEGIES.items():
            banks=[positions_bank(f,l[position_key]) for f,l in zip(fixed,loc,strict=True)]
            for method,seed in SLOTS:
                head=inputs.heads[method,seed]
                pred=[[as_prediction(vector(head,f,b),order) for b in banks] for f in fixed]
                if method=="native":
                    assert all(r[0]==r[1] for r in pred)
                directions=(("original",pred[0]),("edited",pred[1]),("natural",[pred[0][0],pred[1][1]]))
                for anchor,ends in directions:
                    item=pair_score(p,*ends)
                    if strategy=="equal" and anchor in ANCHORS:
                        prior=inputs.previous_equal[p["qid"],method,seed,anchor]
                        for field,value in item.items():
                            if field=="candidates":
                                for c,old in zip(value,prior[field],strict=True):
                                    assert all(v==old[k] for k,v in c.items()),(p["qid"],method,seed,anchor,c["id"])
                                    matched_candidates+=1
                            else:
                                assert value==prior[field],(p["qid"],method,seed,anchor,field)
                    output.append(dict(**meta,strategy=strategy,method=method,seed=seed,anchor=anchor,**item))
    return output,matched_candidates


def metric_values(data,keys,strategy,method,anchor,field):
    seeds=(None,) if method=="native" else SEEDS
    result=[]
    for _,_,qid in keys:
        values=[]
        for seed in seeds:
            if anchor=="both":
                value=all(data[qid,strategy,method,seed,a][field] for a in ANCHORS)
            elif anchor=="mean_anchors":
                value=np.mean([data[qid,strategy,method,seed,a][field] for a in ANCHORS])
            else:
                value=data[qid,strategy,method,seed,anchor][field]
            values.append(value)
        result.append(values)
    return np.asarray(result,dtype=np.float64)


def contrasts(matrix):
    for s in STRATEGIES:
        for right in ("decision","native"):
            yield f"candidate_{s}-minus-{right}_{s}",matrix[s,"candidate"]-matrix[s,right]
    for m in ("candidate","decision","native"):
        for ref in ("equal","near"):
            yield f"{m}_fact-minus-{m}_{ref}",matrix["fact",m]-matrix[ref,m]
    for ref in ("equal","near"):
        d = (matrix["fact","candidate"]-matrix[ref,"candidate"]) - (matrix["fact","decision"]-matrix[ref,"decision"])
        yield f"candidate-minus-decision_by_fact-minus-{ref}",d


def summarize(records):
    groups={"primary":[r for r in records if r["panel"]=="primary"],
            "archive":[r for r in records if r["panel"]=="archive"],
            "primary_equal_length":[r for r in records if r["panel"]=="primary" and r["same_token_length"]]}
    summary,paired,stability,per_seed,consistent,paired_stable=[],[],[],[],[],[]
    for (scope,group),expected in zip(groups.items(),(12,3,8),strict=True):
        keys=sorted({(r["panel"],r["dataset"],r["base_id"]) for r in group})
        data={(r["base_id"],r["strategy"],r["method"],r["seed"],r["anchor"]):r for r in group}
        assert len(keys)==expected and len(data)==len(group)
        indices=draw_questions(keys)
        for anchor in (*ANCHORS,"natural","both","mean_anchors"):
            fields=BINARY if anchor=="both" else CONTINUOUS if anchor=="mean_anchors" else (*BINARY,*CONTINUOUS)
            for field in fields:
                meta=dict(scope=scope,n_questions=len(keys),anchor=anchor,metric=field)
                means,strict={},{ }
                for s in STRATEGIES:
                    for m in ARMS:
                        val=metric_values(data,keys,s,m,anchor,field)
                        v=val.mean(axis=1)
                        means[s,m]=v
                        lo,hi=interval(v[indices].mean(axis=1))
                        summary.append(dict(**meta,strategy=s,method=m,mean=float(v.mean()),ci_low=lo,ci_high=hi,
                                            mean_count=float(v.sum()) if field in BINARY else None))
                        for col,seed in enumerate((None,) if m=="native" else SEEDS):
                            per_seed.append(dict(**meta,strategy=s,method=m,seed=seed,mean=float(val[:,col].mean())))
                        if field in BINARY:
                            strict[s,m]=(val==1).all(axis=1).astype(float)
                            if anchor=="both":
                                for i,k in enumerate(keys):
                                    consistent.append(dict(**meta,base_id=k[2],strategy=s,method=m,
                                                           successes=int(val[i].sum()),seeds=val.shape[1],all_seeds=bool(strict[s,m][i])))
                            stability.append(dict(**meta,strategy=s,method=m,total_seeds=val.shape[1],
                                                  all_seeds=int((val==1).all(axis=1).sum()),
                                                  majority=int((val.sum(axis=1)>val.shape[1]/2).sum()),
                                                  no_seeds=int((val==0).all(axis=1).sum())))
                for label,d in contrasts(means):
                    lo,hi=interval(d[indices].mean(axis=1))
                    paired.append(dict(**meta,contrast=label,mean_delta=float(d.mean()),ci_low=lo,ci_high=hi,
                                       positive_questions=int((d>0).sum()),negative_questions=int((d<0).sum()),
                                       tied_questions=int((d==0).sum())))
                if anchor=="both":
                    for label,d in contrasts(strict):
                        lo,hi=interval(d[indices].mean(axis=1))
                        paired_stable.append(dict(**meta,contrast=label,mean_delta=float(d.mean()),ci_low=lo,ci_high=hi,
                                                  positive_questions=int((d>0).sum()),negative_questions=int((d<0).sum())))
    return dict(metrics=summary,paired=paired,stability=stability,per_seed=per_seed,
                all_seeds_by_question=consistent,paired_all_seeds=paired_stable)


def case_table(records):
    index=defaultdict(dict)
    for r in records:
        key=r["qid"],r["strategy"],r["method"],r["seed"]
        index[key][r["anchor"]]=r
    cases=[]
    for by_anchor in index.values():
        row=by_anchor["natural"]
        new={k:row[k] for k in ("qid","panel","same_token_length","original_fact","replacement_fact","gold_original",
                                 "gold_edited","strategy","method","seed")}
        for a in (*ANCHORS,"natural"):
            source=by_anchor[a]
            for f in ("prediction_original","prediction_edited","joint_logp","joint_logit","margin_change","correct_switch"):
                new[a+"_"+f]=source[f]
        for f in BINARY:
            new["both_"+f]=all(by_anchor[a][f] for a in ANCHORS)
        cases.append(new)
    return cases


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("pairs","positions","features"):
        parser.add_argument("--"+name+"-sha256",required=True)
    args=parser.parse_args()
    torch.set_num_threads(2)
    inputs=load_inputs(args.pairs_sha256,args.positions_sha256,args.features_sha256)
    data,verified=score(inputs)
    assert len(data)==len(inputs.pairs)*len(STRATEGIES)*len(SLOTS)*3
    assert verified==sum(len(p["candidates"]) for p in inputs.pairs)*len(SLOTS)*2
    (BASE/"scores").mkdir(parents=True,exist_ok=True)
    (BASE/"analysis").mkdir(parents=True,exist_ok=True)
    detail=BASE/"scores/scored.jsonl"
    frozen(detail,b"".join(map(json_bytes,data)))
    tables=summarize(data)
    tables["cases"]=case_table(data)
    digest={"scores/scored.jsonl":sha(detail)}
    for name,table in tables.items():
        path=BASE/f"analysis/{name}.csv"
        frozen(path,csv_bytes(table))
        digest[f"analysis/{name}.csv"]=sha(path)
    receipt=dict(scorer=sha(Path(__file__)),source=inputs.sources,sha256=digest,anchored_and_natural_rows=len(data),
                 candidate_rows=sum(len(r["candidates"]) for r in data),
                 check_equal_reproduced_previous_option_records=verified,
                 equal_all_anchors_metrics_and_logits_exact=True,uniform_memory_equals_old_tensor=True,
                 decision_candidate_native_anchor_tensors_equal_previous=True,bootstrap_resamples=10000,
                 bootstrap_unit="paired base question within panel and task; average three fixed seeds within question",
                 natural="Read the diagonal endpoints; both queries and memory change.",
                 both="Binary metric must pass on each fixed anchor for the same question, seed and strategy.",
                 mean_anchors="Continuous per-anchor quantities averaged within question and seed.",
                 torch_version=str(torch.__version__))
    frozen(BASE/"analysis/verification.json",json_bytes(receipt))
    print(json.dumps({k:receipt[k] for k in ("anchored_and_natural_rows","candidate_rows","check_equal_reproduced_previous_option_records")}))


if __name__=="__main__":
    main()
