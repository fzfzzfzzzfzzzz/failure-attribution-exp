"""Gold-blind CPU replay of centered ten-digit interventions directly from checkpoint tensors."""
from collections import Counter
import hashlib
import json
import math
import os
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""
import torch
from torch.nn import functional as F


ROOT = Path(__file__).resolve().parents[1]
STUDY = ROOT / "results/system_one_parent_20261203"
RUN = Path("/data/fangc/outputs/system_one_parent_20261203/run")
CACHE = Path("/data/fangc/outputs/system_one_d123_20261202/cache/dev")
SEED = "parent-channel-cpu-replay-v1"
# Separate tolerances for FP32 SDPA/matmul ordering across device types.
LOGIT_ATOL = 0.0002
PROB_ATOL = 0.00002


def read(path):
    return [json.loads(line) for line in path.read_text(encoding="utf8").splitlines()]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def raw_encoder(weights, spec, memory, options, decision, native, parent_idx):
    """Independent CPU equations, dense softmax attention, no training or intervention helper."""
    def linear(x, prefix):
        return F.linear(x, weights[prefix+".weight"], weights[prefix+".bias"])

    def norm(x, prefix):
        return F.layer_norm(x, (x.size(-1),), weights[prefix+".weight"], weights[prefix+".bias"])

    def heads(x):
        return x.reshape(x.shape[0], x.shape[1], spec["heads"], -1).transpose(1, 2)

    def attention(q, k, v):
        weights_ = (heads(q) @ heads(k).transpose(-1, -2)) * (q.size(-1)//spec["heads"])**-0.5
        out = weights_.softmax(dim=-1) @ heads(v)
        return out.transpose(1, 2).contiguous().reshape(q.shape)

    mem = linear(memory, "project")
    phase = torch.arange(mem.size(1)).float()[:,None] * weights["inv_frequency"]
    offsets = torch.stack([torch.sin(phase), torch.cos(phase)], dim=-1).reshape_as(mem[0])
    mem = mem + offsets*0.1
    dec = linear(decision, "project")
    state = mem + dec[:, None, :]
    q,k,v = linear(norm(state,"update.norm1"),"update.self_qkv").chunk(3,-1)
    state = state + linear(attention(q,k,v),"update.self_out")
    q = linear(norm(state,"update.norm2"),"update.memory_q")
    k,v = linear(mem,"mem_kv").chunk(2,-1)
    state = state + linear(attention(q,k,v),"update.cross_out")
    state = state + linear(F.gelu(linear(norm(state,"update.norm3"),"update.ff.0")),"update.ff.2")
    digits = linear(norm(state,"state_norm"),"state_decoder").softmax(-1)
    p = digits[torch.arange(len(digits)),parent_idx]
    opts = norm(linear(options,"project"),"option_norm")
    context = norm(state.mean(1)+dec,"context_norm")
    direct = native + (linear(opts,"direct_option") *
                       linear(context,"direct_query")[:,None,:]).sum(-1)/math.sqrt(spec["width"])
    direct = direct + linear(opts,"direct_bias").squeeze(-1)
    tail = norm(state[:,-1]+dec,"context_norm")
    coeff = linear(torch.tanh(linear(opts,"channel_option")+linear(tail,"channel_context")[:,None,:]),
                   "digit_compatibility")
    return direct, coeff, p, digits


def delta(a,b):
    return (a - torch.as_tensor(b,dtype=a.dtype)).abs().max().item()


def freeze(p,raw):
    if p.exists():
        assert p.read_bytes() == raw
    else:
        with p.open("xb") as f: f.write(raw)


def main():
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("highest")
    out = STUDY/"replay"
    out.mkdir(parents=True,exist_ok=True)
    meta = {r["qid"]:r for r in read(STUDY/"metadata/dev.jsonl")}
    anchor = []
    for depth in (1,2,4,8):
        ids = [k for k,q in meta.items() if q["depth"] == depth]
        anchor += sorted(ids,key=lambda q:hashlib.sha256(f"{SEED}|{depth}|{q}".encode()).digest())[:2]
    # Evaluate both the predetermined anchors and their donors. Load donors-of-donors for a full five-way replay.
    selected = sorted(set(anchor) | {meta[k]["donor_qid"] for k in anchor})
    expanded = sorted(set(selected) | {meta[k]["donor_qid"] for k in selected})
    selection = dict(seed=SEED,method="first two SHA256(seed|depth|qid) ascending per depth, then donor closure",
                     anchors=anchor,scored=selected,encoded=expanded,logit_atol=LOGIT_ATOL,prob_atol=PROB_ATOL)
    freeze(out/"selection.json",(json.dumps(selection,indent=2)+"\n").encode())
    features = {}
    cache_meta=json.loads((CACHE/"complete.json").read_text())
    for record in cache_meta["chunks"]:
        f=CACHE/record["name"]
        assert sha(f)==record["sha256"]
        for r in torch.load(f,map_location="cpu",weights_only=True):
            if r["qid"] in expanded:
                assert r["qid"] not in features and r["split"]=="dev"
                assert r["memory"].shape==(5,9,2560) and len(r["order"])==5
                features[r["qid"]]=r
    assert features.keys()==set(expanded)
    ix={q:i for i,q in enumerate(expanded)}
    def stack(key):
        return torch.stack([features[q][key][-1] for q in expanded]).float()
    inputs=dict(memory=stack("memory"),options=stack("candidates"),decision=stack("decision"),
                native=torch.stack([features[q]["native_logits"] for q in expanded]),
                parent_idx=torch.tensor([meta[q]["parent_index"] for q in expanded]))
    snapshots={k:v.clone() for k,v in inputs.items()}
    preds=RUN/"predictions/dev"
    products=json.loads((preds/"complete.json").read_text())
    checkpoints=json.loads((RUN/"training_complete.json").read_text())
    assert products["metadata_sha256"]==sha(STUDY/"metadata/dev.jsonl")
    assert products["features_complete_sha256"]==sha(CACHE/"complete.json")
    details=[]
    maxerr=Counter()
    checkpoints_seen={}
    conds=("own","identity","mask","same_depth_donor","self_argmax_shift")
    with torch.inference_mode():
        for seed in (101,211,307):
            for branch in ("answer","fixed","parent"):
                name=f"{branch}_s{seed}"
                ck=RUN/"checkpoints"/f"{name}.pt"
                path=preds/f"{name}.jsonl"
                assert sha(ck)==checkpoints["checkpoints"][ck.name] and sha(path)==products["files"][path.name]
                blob=torch.load(ck,map_location="cpu",weights_only=True)
                assert blob["seed"]==seed and blob["branch"]==branch and blob["spec"]["digits"]==10
                checkpoints_seen[name]=sha(ck)
                orig={r["qid"]:r for r in read(path)}
                direct,compat,p,all_p=raw_encoder(blob["weights"],blob["spec"],**inputs)
                frozen_direct=direct.clone()
                frozen_compat=compat.clone()
                frozen_p=p.clone()
                for uid in selected:
                    i=ix[uid];r=orig[uid]
                    order=features[uid]["order"]
                    donor=meta[uid]["donor_qid"]
                    assert r["qid"]==uid and r["donor_qid"]==donor and r["order"]==order
                    assert r["checkpoint_sha256"]==checkpoints_seen[name]
                    assert torch.equal(inputs["native"][i],torch.tensor(r["native_logits"]))
                    dz=delta(direct[i],r["direct_logits"]); dw=delta(compat[i],r["channel_coefficients"])
                    dl=delta(all_p[i],r["line_probabilities"])
                    assert max(dz,dw)<LOGIT_ATOL and dl<PROB_ATOL
                    maxerr["direct_logits"]=max(maxerr["direct_logits"],dz)
                    maxerr["compatibility"]=max(maxerr["compatibility"],dw)
                    maxerr["all_line_probabilities"]=max(maxerr["all_line_probabilities"],dl)
                    shift=p[i].index_select(0,torch.tensor([9,0,1,2,3,4,5,6,7,8]))
                    variants=(p[i],p[i].clone(),torch.full((10,),0.1),p[ix[donor]],shift)
                    own_logit=None
                    for cond,prob in zip(conds,variants,strict=True):
                        assert prob.shape==(10,) and (prob>=0).all() and abs(prob.sum().item()-1)<1e-6
                        residual=torch.mv(compat[i],prob-prob.new_full((10,),.1))
                        logits=direct[i]+residual
                        if cond=="own":
                            own_logit=logits.clone()
                        if cond=="mask":
                            assert torch.equal(residual,torch.zeros_like(residual)) and torch.equal(logits,direct[i])
                        if cond=="identity":
                            assert torch.equal(own_logit,logits) and torch.equal(prob,p[i])
                        observed=r["conditions"][cond]
                        logit_err=delta(logits,observed["logits"])
                        prob_err=delta(prob,observed["channel_probability"])
                        assert logit_err<LOGIT_ATOL and prob_err<PROB_ATOL
                        arg=order[logits.argmax().item()]
                        assert arg==observed["prediction"]
                        maxerr["condition_logits"]=max(maxerr["condition_logits"],logit_err)
                        maxerr["condition_probabilities"]=max(maxerr["condition_probabilities"],prob_err)
                        details.append(dict(qid=uid,depth=meta[uid]["depth"],anchor=uid in anchor,donor_qid=donor,
                            branch=branch,seed=seed,condition=cond,replayed_prediction=arg,
                            stored_prediction=observed["prediction"],logits=logits.tolist(),
                            parent_channel=prob.tolist(),direct_logits=direct[i].tolist(),residual_logits=residual.tolist(),
                            max_abs_logit_error=logit_err,max_abs_probability_error=prob_err))
                    assert torch.equal(direct,frozen_direct) and torch.equal(compat,frozen_compat) and torch.equal(p,frozen_p)
                assert all(torch.equal(v,snapshots[k]) for k,v in inputs.items())
    freeze(out/"conditions.jsonl","".join(json.dumps(r,separators=(",",":"),allow_nan=False)+"\n" for r in details).encode())
    summary=dict(anchor_n=len(anchor),scored_n=len(selected),including_required_donors_n=len(expanded),
        checkpoints=len(checkpoints_seen),conditions_per_model_per_question=5,replayed=len(details),
        prediction_agreements=sum(r["replayed_prediction"]==r["stored_prediction"] for r in details),
        uniform_residuals_exactly_zero=sum(r["condition"]=="mask" and max(map(abs,r["residual_logits"]))==0 for r in details),
        own_identity_exact=sum(r["condition"]=="identity" for r in details),direct_and_coeff_immutable=True,
        all_input_features_immutable=True,max_abs_errors=dict(maxerr),logit_atol=LOGIT_ATOL,prob_atol=PROB_ATOL,
        references="Independent CPU FP32 dense attention + checkpoint affine/normalization layers, compared to "
                   "archived GPU SDPA FP32. No label files and no native training or intervention runner imported.",
        torch=str(torch.__version__),device="CPU",sources=dict(code=sha(Path(__file__)),
            metadata=sha(STUDY/"metadata/dev.jsonl"),cache=sha(CACHE/"complete.json"),predictions=sha(preds/"complete.json"),
            checkpoints=checkpoints_seen,selection=sha(out/"selection.json"),conditions=sha(out/"conditions.jsonl")))
    freeze(out/"summary.json",(json.dumps(summary,indent=2,allow_nan=False)+"\n").encode())
    print(json.dumps({k:v for k,v in summary.items() if k!="sources"}))


if __name__=="__main__":
    main()
