"""Repeat a short/long pair or observed sensitive Amit menus using native full forwards."""
import argparse
import fcntl
import hashlib
import json
import os
import sys

from who_dev_menu_amit import CHECKPOINT, OUT, ROOT, SOURCE, Scorer, digest, metadata, read


def pick_pairs(results):
    ops = read(OUT/"operations.jsonl")
    menus = {r["base_id"]:r for r in read(OUT/"menus.jsonl")}
    changed = {"permutation":[], "deletion":[]}
    repeats = {}
    for op in ops:
        left, right = op["base_id"], op["request_id"]
        role = op["op"]
        if role == "original":
            continue
        a, b = results[left]["amit"], results[right]["amit"]
        # A drop that removes the full winner necessarily changes top choice.
        if a["choice"] != b["choice"] and a["choice"] in b["logits"]:
            changed[role].append((left,right))
    for left,right in changed["deletion"]:
        repeats[f"deletion_{len(repeats):03}"] = (left,right)
    if changed["permutation"]:
        repeats["permutation"] = min(changed["permutation"],
                                     key=lambda x:(not menus[x[0]]["primary"],results[x[0]]["tokens"],x))
        overlapping = [p for p in changed["permutation"] if p[0] in {q[0] for q in changed["deletion"]}]
        if overlapping:
            repeats["reorder_with_deletion"] = max(overlapping,key=lambda p:(results[p[0]]["tokens"],p))
    if not repeats:
        sorted_bases = sorted(menus,key=lambda k:results[k]["tokens"])
        for label,base in (("short",sorted_bases[0]),("long",sorted_bases[-1])):
            op = next(o for o in ops if o["base_id"] == base and o["op"]=="permutation")
            repeats[label] = (base,op["request_id"])
    return repeats,{name:len(pairs) for name,pairs in changed.items()}


def visible_branch_digests(scorer, row):
    """Compare the identical IDs and logical positions visible to the query and each retained option."""
    labels = list(row["menu"])
    record = dict(id=row["sample_id"], state=row["state"], question=row["instruction"],
                  options=[dict(id=k,text=f"{k}: {v}") for k,v in row["menu"].items()], target=[0.0]*len(labels))
    b = scorer.collator([record])
    ids = b["input_ids"][0].tolist()
    blocks = b["block_ids"][0].tolist()
    positions = b["position_ids"][0].tolist()
    P = blocks.index(0)
    def h(values):
        return hashlib.sha256(json.dumps(values,separators=(",",":")).encode()).hexdigest()
    assert positions[:P] == list(range(P))
    spans = {}
    for j,k in enumerate(labels):
        lo = blocks.index(j)
        hi = b["candidate_positions"][0,j].item()+1
        assert blocks[lo:hi] == [j]*(hi-lo) and positions[lo:hi] == list(range(P,P+hi-lo))
        spans[k] = h([ids[lo:hi], positions[lo:hi]])
    return dict(shared=h([ids[:P],positions[:P],b["decision_positions"].tolist()]),branches=spans)


def main(gpu):
    os.environ.update(CUDA_VISIBLE_DEVICES=str(gpu), OMP_NUM_THREADS="2", TRANSFORMERS_OFFLINE="1", HF_HUB_OFFLINE="1")
    sys.path.insert(0,str(SOURCE))
    import torch
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    raw = OUT/"amit_predictions.jsonl"
    results = {r["sample_id"]:r for r in read(raw)}
    reqs = {r["sample_id"]:r for r in read(OUT/"requests.jsonl")}
    selected, n = pick_pairs(results)
    trials = {k:dict(row=reqs[k], published=results[k]["amit"]) for p in selected.values() for k in p}
    with (ROOT/f".cache/p2_gpu{gpu}.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        scorer=Scorer()
        for k,case in trials.items():
            repeat=scorer.score(case["row"])["amit"]
            assert repeat["logits"]==case["published"]["logits"]
            case["bf16_repeat"]=repeat
            case["visible_inputs"]=visible_branch_digests(scorer,case["row"])
        if any(n.values()):
            scorer.model.backbone.to(dtype=torch.float32)
            torch.cuda.empty_cache()
            for k,case in trials.items():
                print("fp32",k,results[k]["tokens"],flush=True)
                case["fp32"]=scorer.score(case["row"])["amit"]
    for case in trials.values():
        del case["row"]
    deltas = {}
    for label,(left,right) in selected.items():
        a,b = trials[left],trials[right]
        assert a["visible_inputs"]["shared"]==b["visible_inputs"]["shared"]
        common = b["published"]["logits"].keys()
        assert all(a["visible_inputs"]["branches"][k]==b["visible_inputs"]["branches"][k] for k in common)
        deltas[label] = {precision:dict(original=a[precision]["choice"],changed=b[precision]["choice"],
                           max_survivor_logit_delta=max(abs(a[precision]["logits"][k]-b[precision]["logits"][k]) for k in common))
                         for precision in ("bf16_repeat","fp32") if precision in a}
    metadata(OUT/"amit_replay.json",dict(source_sha256=digest(raw), repeats=selected,
             survivor_winner_changes=n, comparisons=deltas,cases=trials, backbone_weights_sha256=digest(CHECKPOINT/"backbone/model.safetensors"),
             head_sha256=digest(CHECKPOINT/"decision_head.pt"), tokenizer_sha256=digest(CHECKPOINT/"tokenizer/tokenizer.json")))


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu",type=int,default=5)
    main(parser.parse_args().gpu)
