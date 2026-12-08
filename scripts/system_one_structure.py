"""Frozen KEV-4B layer-wise branch isolation and recurrent embedding readouts.

All public inputs are answer-blind. Each run directory is exclusive. The A3
schedule uses ordinary physical positions across all layers and arms. B2
inserts feedback immediately before the original decision token.
"""
import argparse
import contextlib
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time

from choice_response_models import open_model, sha


def save(path, obj):
    with path.open("x", encoding="utf-8") as out:
        json.dump(obj, out, indent=2, ensure_ascii=False, allow_nan=False)


def read_items(path):
    items = [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x]
    keys = {(x["dataset"], x["qid"]) for x in items}
    if not items or len(keys) != len(items) or any(
        {"gold", "answerKey", "label", "rationale"} & x.keys() for x in items
    ):
        raise ValueError("Expected distinct answer-blind items")
    return items


def encode_item(tok, model, item):
    from kev.api import SystemOneRequest, to_record
    from kev.model import admit

    menu = {c["id"]: c["text"] for c in item["candidates"]}
    question = dict(type="choice", instructions=item["instruction"], criteria=menu)
    request = SystemOneRequest(model="kev-4b", state=item["evidence"], questions={item["question_id"]: question})
    record, meta = to_record(request)
    enc = admit(model, tok, record, truncate=False)
    n = len(enc["ids"])
    if (list(menu) != meta[0]["keys"] or enc["state_truncated"] or enc["pos"] != list(range(n))
            or enc["decide_idx"] != [n - 1]):
        raise ValueError("Native single-question serialization mismatch")
    return enc, list(menu)


def readout(model, decision, options):
    keys, query = model.head.k(options.float()), model.head.q(decision.float())
    features = keys * query * model.head.scale
    z = keys @ query * model.head.scale
    return z, features


def a3(trunk, model, enc, isolate_layers, *, perturb=None, trace=False):
    """Apply a hybrid tree to the first L layers and ordinary causal flow after L."""
    import torch

    device = next(trunk.parameters()).device
    ids = torch.tensor([enc["ids"]], device=device)
    ends = enc["opt_idx"][0]
    n = ids.shape[1]
    start = enc["opt"].index(0)
    prefix = list(range(start))
    branches = [list(range(s, e + 1)) for s, e in zip([start] + [e + 1 for e in ends[:-1]], ends, strict=True)]
    if perturb is not None:
        # Replace only a content token. Endpoints, option identity, padding and positions are fixed.
        ids[0, branches[0][-2]] = perturb
    h = trunk.embed_tokens(ids)
    positions = torch.arange(n, device=device).unsqueeze(0)
    rope = trunk.rotary_emb(h, positions[None].expand(3, -1, -1))
    branch_mask = None
    if isolate_layers:
        allowed = torch.ones(n, n, device=device, dtype=torch.bool).tril()
        for b in branches:
            allowed[b[0]:b[-1]+1, start:b[0]] = False
        branch_mask = torch.zeros_like(allowed, dtype=h.dtype).masked_fill_(~allowed, float("-inf"))[None, None]
        paths = [prefix + b + [n-1] for b in branches]
        width = max(map(len, paths))
        path_ids = torch.tensor([p + [0] * (width-len(p)) for p in paths], device=device)
        live = torch.tensor([[1] * len(p) + [0] * (width-len(p)) for p in paths], device=device)
    history, mixer_rows = {}, 0
    for index, layer in enumerate(trunk.layers):
        isolated = index < isolate_layers
        if isolated and layer.block_type == "linear_attention":
            projected = layer.input_layernorm(h)
            gathered = projected[0, path_ids]
            y = layer.linear_attn(hidden_states=gathered, attention_mask=live, cache_params=None)
            mixed = torch.empty_like(h)
            mixed[0, :start] = y[0, :start]
            for j, b in enumerate(branches):
                mixed[0, b] = y[j, start:start+len(b)]
            mixed[0, -1] = torch.stack([y[j, len(p)-1] for j, p in enumerate(paths)]).mean(0)
            h = h + mixed
            h = h + layer.mlp(layer.post_attention_layernorm(h))
            mixer_rows += len(paths) * width
        else:
            mask = branch_mask if isolated else None
            h = layer(h, position_embeddings=rope, attention_mask=mask, position_ids=positions, use_cache=False)
            mixer_rows += n
        if trace and index + 1 in (isolate_layers, len(trunk.layers)):
            history[index + 1] = h[0, branches[-1]].float().clone()
    h = trunk.norm(h)
    z, feat = readout(model, h[0, -1], h[0, ends])
    return z, feat, history, dict(forwards=1, serial_steps=1, processed_tokens=n,
                                 mixer_token_layers=mixer_rows, added_positions=0, isolated_layers=isolate_layers)


def recurrent(trunk, model, tok, enc, rounds, kind="hidden", cached=True):
    import torch

    ids = torch.tensor([enc["ids"]], device=next(trunk.parameters()).device)
    n = ids.shape[1]
    embeddings = trunk.embed_tokens(ids)
    decide = embeddings[:, -1:]
    if not rounds:
        out = trunk(inputs_embeds=embeddings, use_cache=False).last_hidden_state
        z, feat = readout(model, out[0, -1], out[0, enc["opt_idx"][0]])
        return z, feat, dict(forwards=1, serial_steps=1, processed_tokens=n, added_positions=0)
    # Fix the filler and feedback scale before seeing any labels. Feedback is the
    # final normed state rescaled to match the RMS of the exact same filler vector.
    filler_ids = tok.encode(".", add_special_tokens=False)
    if len(filler_ids) != 1:
        raise ValueError("Expected one period token")
    filler = trunk.embed_tokens(torch.tensor([filler_ids], device=ids.device))
    scale = filler.float().square().mean().sqrt()
    seq = embeddings[:, :-1]
    out = trunk(inputs_embeds=seq, use_cache=cached)
    opts = out.last_hidden_state[0, enc["opt_idx"][0]].float().clone()
    consumed = n-1
    for step in range(rounds):
        prev = out.last_hidden_state[:, -1:].float()
        insert = (prev * (scale / prev.square().mean().sqrt().clamp_min(1e-12))).to(filler.dtype) if kind == "hidden" else filler
        if cached:
            out = trunk(inputs_embeds=insert, past_key_values=out.past_key_values, use_cache=True)
            consumed += 1
        else:
            seq = torch.cat((seq, insert), dim=1)
            out = trunk(inputs_embeds=seq, use_cache=False)
            consumed += seq.shape[1]
    if cached:
        final = trunk(inputs_embeds=decide, past_key_values=out.past_key_values, use_cache=True)
        consumed += 1
        if final.past_key_values.get_seq_length() != n + rounds:
            raise RuntimeError("Mixed cache length diverged")
    else:
        seq = torch.cat((seq, decide), dim=1)
        final = trunk(inputs_embeds=seq, use_cache=False)
        consumed += seq.shape[1]
    z, feat = readout(model, final.last_hidden_state[0, -1], opts)
    return z, feat, dict(forwards=rounds+2, serial_steps=rounds+2, processed_tokens=consumed,
                         added_positions=rounds, cache=cached, feedback=kind, filler_token_id=filler_ids[0])


def parity(trunk, model, tok, enc, dtype):
    import torch

    half = len(trunk.layers)//2
    tol = .025 if dtype == "fp32" else .30
    def compare(x, y):
        return dict(max_abs=(x-y).abs().max().item(), same_choice=x.argmax().item() == y.argmax().item())
    x, _, before, _ = a3(trunk, model, enc, half, trace=True)
    altered = tok.encode("?", add_special_tokens=False)[-1]
    changed_id = enc["ids"][enc["opt_idx"][0][0]-1]
    if altered == changed_id:
        altered = tok.encode(".", add_special_tokens=False)[-1]
    assert altered != changed_id
    _, _, after, _ = a3(trunk, model, enc, half, perturb=altered, trace=True)
    isolate = (before[half]-after[half]).abs().max().item()
    fused = (before[len(trunk.layers)]-after[len(trunk.layers)]).abs().max().item()
    direct, _, _ = recurrent(trunk, model, tok, enc, 0)
    stock = model.forward(enc)[0]
    naive = a3(trunk, model, enc, 0)[0]
    refeed = compare(recurrent(trunk, model, tok, enc, 2)[0],
                     recurrent(trunk, model, tok, enc, 2, cached=False)[0])
    filler = compare(recurrent(trunk, model, tok, enc, 2, "filler")[0],
                     recurrent(trunk, model, tok, enc, 2, "filler", cached=False)[0])
    result = dict(half=half, original_token=changed_id, replacing_token=altered,
                  unchanged_branch_hidden_delta_after_isolation=isolate,
                  unchanged_branch_hidden_delta_after_fusion=fused, half_logits=x.tolist(),
                  all_causal_vs_native=compare(naive, stock), embeds_vs_native=compare(direct, stock),
                  recurrent_cached_vs_full=refeed, filler_cached_vs_full=filler, logit_atol=tol)
    result["pass"] = (isolate < 1e-5 and fused > 1e-4 and all(
        result[k]["max_abs"] < tol and result[k]["same_choice"]
        for k in ("all_causal_vs_native", "embeds_vs_native", "recurrent_cached_vs_full", "filler_cached_vs_full")))
    return result


def run(args):
    import torch

    panel = read_items(args.inputs)
    if args.limit:
        panel = panel[:args.limit]
    args.out.mkdir(parents=True, exist_ok=False)
    with open_model("tree", root=args.root, gpu=args.gpu, dtype=args.dtype) as worker, torch.inference_mode():
        model, tok = worker.tree.model, worker.tok
        trunk = model.lm.get_base_model()
        half, total = len(trunk.layers)//2, len(trunk.layers)
        save(args.out/"manifest.json", dict(model=worker.metadata, inputs_sha256=sha(args.inputs),
             source_sha256=sha(__file__), command=sys.argv, layer_types=[l.block_type for l in trunk.layers],
             seed=42, latency="one synchronized singleton observation per item and arm after first-item parity warm-up; includes serialization and readout"))
        audits = []
        for item in panel:
            if item["dataset"] in [i["dataset"] for i in audits]:
                continue
            enc, _ = encode_item(tok, model, item)
            audits.append(dict(dataset=item["dataset"], qid=item["qid"], **parity(trunk, model, tok, enc, args.dtype)))
        save(args.out/"parity.json", audits)
        print("parity", json.dumps(audits), flush=True)
        if args.audit_only:
            return
        if not all(i["pass"] for i in audits) and args.dtype == "fp32":
            raise RuntimeError("FP32 parity failure; see parity.json")
        if not all(i["unchanged_branch_hidden_delta_after_isolation"] < 1e-5 and i["unchanged_branch_hidden_delta_after_fusion"] > 1e-4 for i in audits):
            raise RuntimeError("A3 isolation failure")
        use_cache = all(i["recurrent_cached_vs_full"]["same_choice"] and i["filler_cached_vs_full"]["same_choice"]
                        and max(i["recurrent_cached_vs_full"]["max_abs"], i["filler_cached_vs_full"]["max_abs"]) < i["logit_atol"] for i in audits)
        print("collecting, cache permitted", use_cache, flush=True)
        save(args.out/"config.json", dict(A3_early=half, A3_full=total, B2_rounds=[1,2], normalized_feedback="last_state_to_period_RMS",
                                        B2_cache=use_cache, fixed_positions="native packed absolute", train_features=args.features))
        feature_rows = []
        with (args.out/"predictions.jsonl").open("x", encoding="utf-8") as stream:
            for idx, item in enumerate(panel):
                methods = ["struct_native","B2_h1"] if args.features_only else [
                    "struct_native","A3_early","A3_full","B2_h1","B2_h2","B2_fill1","B2_fill2"]
                for name in methods:
                    torch.cuda.synchronize()
                    torch.cuda.reset_peak_memory_stats()
                    start = time.perf_counter()
                    enc, labels = encode_item(tok, model, item)
                    if name.startswith("A3"):
                        z, feature, _, cost = a3(trunk, model, enc, half if name=="A3_early" else total)
                    else:
                        rounds = int(name[-1]) if name != "struct_native" else 0
                        kind = "filler" if "fill" in name else "hidden"
                        z, feature, cost = recurrent(trunk, model, tok, enc, rounds, kind, cached=use_cache)
                    values = z.float().tolist()
                    probs = z.float().softmax(-1).tolist()
                    torch.cuda.synchronize()
                    if not all(map(math.isfinite, values)):
                        raise ValueError("Non-finite output")
                    rec = dict(dataset=item["dataset"], qid=item["qid"], method=name, prediction=labels[values.index(max(values))],
                               seconds=time.perf_counter()-start, peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20,
                               labels=labels, logits=dict(zip(labels,values)), probs=dict(zip(labels,probs)), input_tokens=len(enc["ids"]),
                               output_tokens=0, device=worker.metadata["device"], dtype=args.dtype, **cost)
                    stream.write(json.dumps(rec, ensure_ascii=False, allow_nan=False)+"\n")
                    if args.features and name in ("struct_native","B2_h1"):
                        feature_rows.append(dict(dataset=item["dataset"],qid=item["qid"],method=name,labels=labels,
                                                 feature=feature.cpu()))
                stream.flush()
                if idx % 8 == 0:
                    print("items",idx+1,"of",len(panel),flush=True)
        if args.features:
            torch.save(feature_rows, args.out/"readout_features.pt")
        save(args.out/"complete.json", dict(n=len(panel), rows=len(panel)*len(methods), sha256=sha(args.out/"predictions.jsonl")))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--inputs", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--root", type=Path, default=Path.cwd())
    p.add_argument("--gpu", type=int, required=True)
    p.add_argument("--dtype", choices=["fp32","bf16"], default="bf16")
    p.add_argument("--limit", type=int)
    p.add_argument("--audit-only", action="store_true")
    p.add_argument("--features", action="store_true")
    p.add_argument("--features-only", action="store_true")
    a = p.parse_args()
    # Configure CUDA before importing torch in run().
    os.environ["CUDA_VISIBLE_DEVICES"] = str(a.gpu)
    run(a)
