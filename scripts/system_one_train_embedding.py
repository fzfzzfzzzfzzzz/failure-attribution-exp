"""Train one extra scratchpad embedding vs an equally trainable native decision marker."""
import argparse
import json
import os
from pathlib import Path
import sys
import time

from choice_response_models import open_model, sha
from system_one_structure import encode_item, read_items, readout, save


def key(r):
    return r["dataset"], r["qid"]


def forward(trunk, model, enc, kind, delta, filler_id):
    import torch

    ids = torch.tensor([enc["ids"]], device=delta.device)
    h = trunk.embed_tokens(ids)
    decision = h[:, -1:]
    if kind == "scratch":
        filler = trunk.embed_tokens(torch.full_like(ids[:, :1], filler_id))
        shifted = (filler.float() + delta).to(h.dtype)
        embeds = torch.cat((h[:, :-1], shifted, decision), dim=1)
    else:
        shifted = (decision.float() + delta).to(h.dtype)
        embeds = torch.cat((h[:, :-1], shifted), dim=1)
    out = trunk(inputs_embeds=embeds, use_cache=False).last_hidden_state
    z, _ = readout(model, out[0, -1], out[0, enc["opt_idx"][0]])
    return z


def run(args):
    import torch

    train = read_items(args.train)
    panel = read_items(args.panel)
    targets = {key(r):r["gold"] for r in map(json.loads,args.train_labels.read_text().splitlines())}
    if (set(map(key, train)) & set(map(key, panel)) or len(train) != 96 or set(map(key, train)) != set(targets)
        or not all(r["split"] == "train" for r in train)):
        raise ValueError("Train data mismatch")
    args.out.mkdir(parents=True, exist_ok=False)
    with open_model("tree", root=args.root, gpu=args.gpu, dtype="bf16") as worker:
        model, tok = worker.tree.model, worker.tok
        model.requires_grad_(False)
        trunk = model.lm.get_base_model()
        trainable_n = trunk.config.hidden_size
        filler_ids = tok.encode(".",add_special_tokens=False)
        if len(filler_ids) != 1 or model.training or any(p.requires_grad for p in model.parameters()):
            raise ValueError("Expected frozen native model and single filler")
        meta = dict(model=worker.metadata, train_sha256=sha(args.train), train_labels_sha256=sha(args.train_labels),
                    eval_sha256=sha(args.panel), code_sha256=sha(__file__), command=sys.argv, parameters=trainable_n,
                    updates=12, epochs=1, examples=96, batch_size=8, lr=.001, optimizer="Adam", clip_norm=1,
                    initial="zero fp32 offset added to frozen embedding before bf16 cast", filler_id=filler_ids[0],
                    train_order="manifest order, identical for both arms", model_mode="eval, dropout disabled",
                    context="native packed, no padding, fully differentiated trunk, no prefix cache")
        save(args.out/"config.json", meta)
        deltas = {}
        for kind in ("decision","scratch"):
            delta = torch.zeros(trainable_n, device="cuda", dtype=torch.float32, requires_grad=True)
            optimizer = torch.optim.Adam([delta], lr=.001)
            history = []
            torch.cuda.synchronize()
            start = time.perf_counter()
            torch.cuda.reset_peak_memory_stats()
            for offset in range(0, len(train), 8):
                optimizer.zero_grad()
                losses = []
                for item in train[offset:offset+8]:
                    enc, labels = encode_item(tok, model, item)
                    z = forward(trunk, model, enc, kind, delta, filler_ids[0])
                    selected = [labels.index(c) for c in targets[key(item)]]
                    loss = z.logsumexp(0)-z[selected].logsumexp(0)
                    (loss/8).backward()
                    losses.append(loss.detach().item())
                norm = float(torch.nn.utils.clip_grad_norm_([delta], 1., error_if_nonfinite=True))
                if not norm:
                    raise ValueError("Zero gradient embedding update")
                optimizer.step()
                history.append(dict(start=offset, loss=sum(losses)/8, grad_norm=norm, delta_norm=delta.norm().item()))
                print(kind,len(history),history[-1],flush=True)
            deltas[kind] = delta.detach()
            torch.cuda.synchronize()
            save(args.out/(kind+"_fit.json"), dict(delta=deltas[kind].tolist(), history=history,
                 train_seconds=time.perf_counter()-start, peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20))
        # Both parameter vectors have been frozen and saved before scoring any panel row.
        with torch.inference_mode(), (args.out/"predictions.jsonl").open("x",encoding="utf-8") as f:
            # Run an unmeasured warmup per arm at each input format.
            warm = set()
            for i in panel:
                if i["dataset"] in warm:
                    continue
                enc, _ = encode_item(tok, model, i)
                for arm in deltas:
                    forward(trunk, model, enc, arm, deltas[arm], filler_ids[0])
                warm.add(i["dataset"])
            for split in ("dev","evaluation"):
                for item in panel:
                    if item["split"] != split:
                        continue
                    for arm in deltas:
                        for trained in (False,True):
                            delta = deltas[arm] if trained else torch.zeros_like(deltas[arm])
                            torch.cuda.synchronize()
                            torch.cuda.reset_peak_memory_stats()
                            start = time.perf_counter()
                            enc, labels = encode_item(tok, model, item)
                            z = forward(trunk, model, enc, arm, delta, filler_ids[0])
                            vals, probs = z.tolist(), z.softmax(0).tolist()
                            torch.cuda.synchronize()
                            secs = time.perf_counter()-start
                            name = "B1_"+arm+("_trained" if trained else "_init")
                            row = dict(dataset=item["dataset"], qid=item["qid"], split=split, method=name, labels=labels,
                                       logits=dict(zip(labels,vals)), probs=dict(zip(labels,probs)),
                                       prediction=labels[vals.index(max(vals))], input_tokens=len(enc["ids"]),
                                       processed_tokens=len(enc["ids"])+int(arm=="scratch"), added_positions=int(arm=="scratch"),
                                       output_tokens=0, forwards=1, serial_steps=1, seconds=secs,
                                       peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20)
                            f.write(json.dumps(row,ensure_ascii=False,allow_nan=False)+"\n")
                    f.flush()
        save(args.out/"complete.json", dict(rows=len(panel)*4, sha256=sha(args.out/"predictions.jsonl")))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for n in ("train","train-labels","panel","out"):
        p.add_argument("--"+n,type=Path,required=True)
    p.add_argument("--root",type=Path,default=Path.cwd())
    p.add_argument("--gpu",type=int,required=True)
    args = p.parse_args()
    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    run(args)
