"""Fit matched residual query-head calibrations on train-only frozen model features."""
import argparse
import json
from pathlib import Path
import sys
import time

import torch

from choice_response_models import sha
from system_one_structure import read_items, save


def key(row):
    return row["dataset"], row["qid"]


def train_head(rows, targets):
    if len(rows) != 96 or len({key(r) for r in rows}) != len(rows):
        raise ValueError("Expected all 96 distinct training items")
    delta = torch.zeros(256, requires_grad=True)
    optim = torch.optim.Adam([delta], lr=.01)
    curve = []
    for _ in range(40):
        losses = []
        for row in rows:
            idx = [row["labels"].index(g) for g in targets[key(row)]]
            z = row["feature"] @ (1+delta)
            losses.append(z.logsumexp(0)-z[idx].logsumexp(0))
        nll = torch.stack(losses).mean()
        loss = nll + .1 * delta.square().mean() / 2
        optim.zero_grad()
        loss.backward()
        optim.step()
        curve.append(float(nll.detach()))
    return delta.detach(), curve


def main(args):
    torch.set_num_threads(1)
    train_inputs = read_items(args.train_manifest)
    panel = {key(i): i for i in read_items(args.panel)}
    with args.train_labels.open(encoding="utf-8") as src:
        labels = [json.loads(x) for x in src if x.strip()]
    targets = {key(r): r["gold"] for r in labels}
    if (not all(r["split"] == "train" for r in train_inputs) or set(targets) != set(map(key, train_inputs))
        or set(targets) & set(panel) or len(targets) != len(labels)):
        raise ValueError("Train overlap or label mismatch")
    for dirname, expected in ((args.train, args.train_manifest), (args.frozen, args.panel)):
        manifest = json.loads((dirname/"manifest.json").read_text())
        if manifest["inputs_sha256"] != sha(expected):
            raise ValueError("Unexpected feature-source data")
    if json.loads((args.train/"config.json").read_text())["B2_cache"] != json.loads((args.frozen/"config.json").read_text())["B2_cache"]:
        raise ValueError("Training and evaluation B2 schedules differ")
    ft_train = torch.load(args.train/"readout_features.pt", map_location="cpu", weights_only=True)
    ft_eval = torch.load(args.frozen/"readout_features.pt", map_location="cpu", weights_only=True)
    frozen = {(r["method"], key(r)):r for r in map(json.loads,(args.frozen/"predictions.jsonl").read_text().splitlines())}
    args.out.mkdir(exist_ok=False, parents=True)
    fit = {}
    for name in ("struct_native","B2_h1"):
        data = [r for r in ft_train if r["method"] == name]
        if set(map(key, data)) != set(targets):
            raise ValueError("Missing fitted item")
        delta, curve = train_head(data, targets)
        fit[name] = delta
        save(args.out/(name+".json"), dict(delta=delta.tolist(), nll_history=curve))
    summary = dict(train_inputs=sha(args.train_manifest), train_labels=sha(args.train_labels), eval_inputs=sha(args.panel),
                   train_features=sha(args.train/"readout_features.pt"), eval_features=sha(args.frozen/"readout_features.pt"),
                   script_sha=sha(__file__), command=sys.argv, updates=40, examples=96, batch_size=96,
                   optimizer="Adam", lr=.01, l2_mean_square=.1, parameters=256,
                   initialization="diagonal=1; logits=(K@(diag(1+delta) q))*native_scale; all base weights frozen",
                   latency="feature readout is offline; no new end-to-end latency measurement")
    save(args.out/"fit.json", summary)
    with (args.out/"predictions.jsonl").open("x", encoding="utf-8") as out:
        for split in ("dev","evaluation"):
            for r in ft_eval:
                item = panel[key(r)]
                if item["split"] != split:
                    continue
                ref = frozen[r["method"], key(r)]
                z_ref = torch.tensor([ref["logits"][c] for c in r["labels"]])
                if not torch.allclose(r["feature"].sum(-1), z_ref, atol=1e-4, rtol=1e-5):
                    raise ValueError("Diagonal identity does not reproduce frozen logits")
                start = time.perf_counter()
                z = r["feature"] @ (1+fit[r["method"]])
                probs = z.softmax(-1)
                seconds = time.perf_counter()-start
                d = {k:ref[k] for k in ("dataset","qid","labels","input_tokens","output_tokens","forwards","processed_tokens","serial_steps","added_positions")}
                d.update(method=r["method"]+"_trained_query", logits=dict(zip(r["labels"],z.tolist())),
                         probs=dict(zip(r["labels"],probs.tolist())), prediction=r["labels"][int(z.argmax())],
                         seconds=None, frozen_encoder_reference_seconds=ref["seconds"], offline_readout_seconds=seconds,
                         split=split, dtype="bf16 backbone/fp32 head")
                out.write(json.dumps(d, ensure_ascii=False, allow_nan=False)+"\n")
            out.flush()
    save(args.out/"complete.json", dict(rows=len(ft_eval), sha256=sha(args.out/"predictions.jsonl")))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for n in ("train","frozen","train-labels","train-manifest","panel","out"):
        p.add_argument("--"+n, type=Path, required=True)
    main(p.parse_args())
