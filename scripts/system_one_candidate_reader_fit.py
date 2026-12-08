"""Fit the two frozen-encoder readers on the 144-row whitelist."""
import argparse
from collections import Counter
from dataclasses import asdict
import hashlib
import json
import os
from pathlib import Path
import sys
import time

from system_one_d123_train import Corpus, atomic_save, digest, key, read_jsonl, save
from system_one_parent_run import init_hash
from system_one_recovery_native import gpu_free


BASE = Path("results/system_one_candidate_reader_20261203")
PROTOCOL = Path("configs/system_one_candidate_reader_20261203.json")
SOURCE = Path("/data/fangc/outputs/system_one_d123_20261202/cache/real_train")
SEEDS = (101, 211, 307)
BRANCHES = ("shared", "candidate")


def corpus():
    import torch

    data = BASE/"data"
    meta = json.loads((data/"manifest.json").read_bytes())["parts"]["train"]
    public = data/"train.jsonl"
    label_file = data/"labels/train.jsonl"
    assert meta["public_sha"] == digest(public) and meta["labels_sha"] == digest(label_file)
    rows = read_jsonl(public)
    labels = read_jsonl(label_file)
    allowed = {key(r) for r in rows}
    assert len(allowed) == len(rows) == len(labels) == meta["n"] == 144
    assert Counter(r["dataset"] for r in rows) == {"CommonsenseQA": 72, "AQuA-RAT": 72}
    assert all(r["split"] == "train" and not set(r)&{"gold","answerKey","answer","rationale"} for r in rows)
    assert all(set(l) == {"dataset","qid","gold"} and len(l["gold"]) == 1 for l in labels)
    gold = {key(l): l["gold"][0] for l in labels}
    assert set(gold) == allowed
    features = {}
    source = json.loads((SOURCE/"complete.json").read_bytes())
    assert source["split"] == "real_train" and source["n_rows"] == 192
    for chunk in source["chunks"]:
        path = SOURCE/chunk["name"]
        assert digest(path) == chunk["sha256"]
        for row in torch.load(path, map_location="cpu", weights_only=True):
            k = key(row)
            if k not in allowed:
                continue
            assert k not in features and row["layers"] == [0,8,16,24,32]
            assert not set(row)&{"gold","answerKey","answer","rationale"}
            s = len(row["memory_positions"])
            assert 1 <= s <= 8 and row["memory"].shape == (5,s,2560)
            assert row["memory_positions"] == [b for a,b in row["memory_spans"]]
            assert max(row["memory_positions"]) < min(row["candidate_positions"])
            features[k] = dict(decision=row["decision"][-1].clone(), options=row["candidates"][-1].clone(),
                memory=torch.cat((row["memory"][2],row["memory"][3]),0), native=row["native_logits"].clone(),
                order=row["order"], dataset=k[0], qid=k[1])
    assert set(features) == allowed
    ordered = [features[key(r)] for r in rows]
    ys = []
    for r, f in zip(rows, ordered, strict=True):
        order = [c["id"] for c in r["candidates"]]
        assert order == f["order"] and len(order) == len(set(order)) == len(f["native"])
        assert f["options"].shape == (len(order),2560) and f["decision"].shape == (2560,)
        assert f["memory"].dtype == f["decision"].dtype == f["options"].dtype == torch.bfloat16
        ys.append(order.index(gold[key(r)]))
    ds = Corpus(ordered, "cuda")
    ds.values["candidates"] = ds.values.pop("options")
    ds.values["candidate_mask"] = ds.values.pop("option_mask")
    assert all(not t.requires_grad for t in ds.values.values())
    return ds, torch.tensor(ys, device="cuda"), meta, source


def checks(model, batch):
    import torch

    with torch.no_grad():
        z = model(**batch)
        dec, opts, mem = (batch[n] for n in ("decision","candidates","memory"))
        cm, mm, native = (batch[n] for n in ("candidate_mask","memory_mask","native_logits"))
        ctx, w = model.contexts(dec, opts, mem, mm)
        assert torch.equal(model(**batch, enabled=False), native)
        assert torch.equal(model.read(opts, cm, native, ctx.clone()), z)
        assert torch.equal(model.read(opts, cm, native, torch.zeros_like(ctx)), native)
        assert torch.equal(model(**dict(batch, memory=torch.zeros_like(mem))), native)
        assert torch.allclose(w.sum(-1), torch.ones_like(w[...,0]), atol=3e-7)
        assert torch.count_nonzero(w.masked_select(~mm[:,None,None])) == 0
        cycle = model.read(opts, cm, native, ctx, allocation="cycle")
        mean = model.read(opts, cm, native, ctx, allocation="mean")
        if model.branch == "shared":
            assert ctx.shape[1] == 1 and torch.equal(cycle,z) and torch.equal(mean,z)
        else:
            assert ctx.shape[1] == opts.shape[1]
            assert any(torch.any((z-other)[cm].abs() > 0) for other in (cycle,mean))
        return dict(disabled_bit_equal=True,own_reinjection_bit_equal=True,empty_context_bit_equal=True,
            zero_memory_bit_equal=True,attention_queries=ctx.size(1), valid_memory_mask=True,
            max_cycle_logit_difference=float((z-cycle)[cm].abs().max()),
            max_mean_logit_difference=float((z-mean)[cm].abs().max()))


def measure(model, ds, y):
    import torch
    from torch.nn import functional as F

    with torch.no_grad():
        z = torch.cat([model(**ds.batch(torch.arange(off,off+24,device="cuda"))) for off in range(0,len(y),24)])
        return {"answer_ce": F.cross_entropy(z,y).item(), "correct": int((z.argmax(-1)==y).sum()), "n": len(y)}


def fit(args):
    import fcntl
    import torch
    from torch.nn import functional as F
    from system_one_candidate_reader_model import CandidateReader, ReaderSpec, load_deployment

    out = BASE/"fit"
    config = json.loads(PROTOCOL.read_bytes())
    schedule = config["train"]
    assert config["model"]["width"] == 64 and config["model"]["heads"] == 4
    assert (schedule["seeds"],schedule["epochs"],schedule["batch"],schedule["updates"]) == (list(SEEDS),16,24,96)
    assert (schedule["optimizer"],schedule["lr"],schedule["weight_decay"],schedule["grad_clip"]) == ("AdamW",.001,.01,1)
    lock = Path(f".cache/p2_gpu{args.gpu}.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    identity = gpu_free(args.gpu)
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    ds, y, meta, source = corpus()
    out.mkdir(parents=True, exist_ok=False)
    (out/"checkpoints").mkdir()
    (out/"logs").mkdir()
    n = len(y)
    batch_size = schedule["batch"]
    example = ds.batch(torch.arange(batch_size,device="cuda"))
    source_paths = [Path(__file__), Path(sys.modules[CandidateReader.__module__].__file__),
                    Path(sys.modules[Corpus.__module__].__file__),Path(sys.modules[init_hash.__module__].__file__)]
    spec = ReaderSpec()
    save(out/"settings.json", dict(protocol_sha=digest(PROTOCOL),train_meta=meta,cache_sha=digest(SOURCE/"complete.json"),
        chunks=source["chunks"],code={p.name:digest(p) for p in source_paths},spec=asdict(spec),torch=str(torch.__version__),
        cuda=torch.version.cuda,device=identity,gpu=args.gpu,argv=sys.argv,precision="BF16 frozen features, FP32 head and AdamW, TF32 off",
        architecture="Bias-free 2560-to-64 maps for Q, K, V and candidate compatibility. RMS normalization without parameters on all inputs. Four 16-dimensional heads. Dot product of candidate projection and concatenated contexts divided by sqrt(64) forms the only scalar residual. Added to untouched native pointer logits.",
        frozen_native_train_correct=int((ds.values["native_logits"].argmax(-1)==y).sum()),n=n,
        input_features=sorted(ds.values),loss_labels=str(BASE/"data/labels/train.jsonl")))
    reports = {}
    for seed in SEEDS:
        matched = []
        for branch in BRANCHES:
            name = f"{branch}_s{seed}"
            torch.manual_seed(seed)
            model = CandidateReader(branch, spec).to("cuda")
            initial = init_hash(model)
            start_params = {k:v.detach().clone() for k,v in model.named_parameters()}
            before = checks(model, example)
            initial_metrics = measure(model, ds, y)
            optim = torch.optim.AdamW(model.parameters(),lr=schedule["lr"],weight_decay=schedule["weight_decay"])
            grads = {}
            epoch_logs = []
            order_sha = hashlib.sha256()
            t0 = time.perf_counter()
            for epoch in range(schedule["epochs"]):
                generator = torch.Generator().manual_seed(seed+1009*epoch)
                perm = torch.randperm(n,generator=generator)
                batch_hashes = []
                loss_sum = grad_sum = 0.
                correct = 0
                for start in range(0,n,batch_size):
                    indices = perm[start:start+batch_size]
                    identities = [key(ds.rows[i]) for i in indices.tolist()]
                    target_hash = hashlib.sha256(json.dumps(identities,separators=(",",":")).encode()).hexdigest()
                    batch_hashes.append(target_hash)
                    order_sha.update(bytes.fromhex(target_hash))
                    ix = indices.to("cuda")
                    z = model(**ds.batch(ix))
                    loss = F.cross_entropy(z,y[ix])
                    optim.zero_grad(set_to_none=True)
                    loss.backward()
                    if epoch == start == 0:
                        grads = {k:float(v.grad.norm()) for k,v in model.named_parameters()}
                        assert min(grads.values())>0
                    norm = torch.nn.utils.clip_grad_norm_(model.parameters(),schedule["grad_clip"],error_if_nonfinite=True)
                    optim.step()
                    loss_sum += loss.item()*len(ix)
                    grad_sum += norm.item()
                    correct += int((z.argmax(-1)==y[ix]).sum())
                epoch_logs.append(dict(epoch=epoch+1,ce=loss_sum/n,correct=correct,n=n,
                    mean_gradient_norm=grad_sum/len(batch_hashes),realized_batch_sha256=batch_hashes))
            torch.cuda.synchronize()
            elapsed = time.perf_counter()-t0
            updates = {k:float((v-start_params[k]).detach().norm()) for k,v in model.named_parameters()}
            assert min(updates.values()) > 0
            final_metrics = measure(model, ds, y)
            after = checks(model, example)
            ck = out/"checkpoints"/(name+".pt")
            atomic_save(ck,dict(branch=branch,spec=asdict(spec),seed=seed,protocol_sha=digest(PROTOCOL),
                                weights={k:v.detach().cpu() for k,v in model.state_dict().items()}))
            restored = load_deployment(ck, "cuda")
            with torch.no_grad():
                assert torch.equal(model(**example),restored(**example))
            row = dict(seed=seed,branch=branch,updates=len(epoch_logs)*(n//batch_size),parameter_count=sum(v.numel() for v in model.parameters()),
                initial_sha=initial,final_sha=init_hash(model),batch_order_sha=order_sha.hexdigest(),first_gradient_l2=grads,
                parameter_change_l2=updates,pre_training=initial_metrics,final_training=final_metrics,epochs=epoch_logs,
                pre_checks=before,post_checks=after,reloaded_logits_bit_equal=True,train_seconds=elapsed,checkpoint_sha=digest(ck))
            save(out/"logs"/(name+".json"),row)
            matched.append((initial,order_sha.hexdigest(),row["parameter_count"]))
            reports[name] = {"checkpoint_sha":row["checkpoint_sha"],"final_training":final_metrics,
                "parameter_count":row["parameter_count"],"batch_order_sha":row["batch_order_sha"],"initial_sha":initial}
            print(name, row["parameter_count"], final_metrics, round(elapsed,3),flush=True)
        assert len(set(matched)) == 1
    save(out/"complete.json", dict(protocol_sha=digest(PROTOCOL),settings_sha=digest(out/"settings.json"),models=reports,
         actual_initialization_and_batch_order_equal_within_all_seeds=True,trained_parameters="reader only",trained_examples=n))
    lock.close()


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--gpu", type=int, default=3)
    args = cli.parse_args()
    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    fit(args)
