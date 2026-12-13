"""CPU numerical diagnostic for B. Never merges CPU scores into the CUDA census."""
import argparse
import json
import os
from pathlib import Path
from time import perf_counter

from abcd_b_run import check, input_digest, native


def load_cpu(args, meta):
    import torch
    from kev.checkpoint import Checkpoint, LoadOptions
    import kev.model
    import kev.checkpoint
    from importlib.metadata import version
    identity = meta["identity"]
    torch.set_num_threads(len(os.sched_getaffinity(0)))
    torch.manual_seed(42)
    ckdir = args.hf / "hub/models--jaredpalmer--kev-4b/snapshots" / identity["revision"]
    for name, sha in identity["release_files"].items():
        check(native.sha(ckdir / name) == sha, "Unexpected release")
    for mod in (kev.model, kev.checkpoint):
        check(native.sha(mod.__file__) == identity["native_sources"][mod.__name__], "Changed Kev source")
    for pkg in ("transformers", "peft"):
        check(version(pkg) == identity[pkg], "Changed package " + pkg)
    check(torch.__version__ == identity["torch"], "Changed torch")
    ck = Checkpoint(str(ckdir))
    check(not ck.full and ck.meta.base_revision == identity["base_revision"], "Mismatched checkpoint")
    tok, model = ck.load("cpu", LoadOptions(dtype=torch.bfloat16, merge=False, attn="sdpa", temperature=1.,
                                           backend="torch", cuda_graphs=False, fused=False))
    model.eval().requires_grad_(False)
    check(model.dtype == "bfloat16" and hasattr(model.lm, "peft_config") and model.head.temperature == 1,
          "Expected unmerged native Kev")
    return tok, model


def fast_linear(model):
    """CPU-only diagnostic. GEMM expands BF16 operands to FP32 before rounding output to BF16."""
    import torch
    import torch.nn.functional as F
    for m in model.lm.modules():
        if type(m) is torch.nn.Linear and m.weight.dtype == torch.bfloat16 and m.weight.numel() >= 512*512:
            w = m.weight.detach().float()
            b = m.bias.detach().float() if m.bias is not None else None
            def linear(x, w=w, b=b):
                return F.linear(x.float(), w, b).to(x.dtype)
            m.forward = linear


def prefix_scores(model, encs, batch):
    import torch
    from kev.model import rows_of
    # End the cached segment at the preceding 64-token DeltaNet chunk boundary.
    length = encs[0]["seg"].count(0)
    split = length // 64 * 64
    enc = dict(encs[0], seg=[0] * split)
    prefix_len, cache, _ = model.prefix(enc)
    check(prefix_len == split, "Bad cache split")
    for start in range(0, len(encs), batch):
        rows, readouts = [], []
        for e in encs[start:start+batch]:
            check(e["ids"][:split] == enc["ids"][:split] and e["pos"][:split] == enc["pos"][:split],
                  "Prefix drift")
            state, spos, (r,) = rows_of(e)
            rows.append((state[split:]+r["ids"], spos[split:]+r["pos"]))
            readouts.append((len(state)-split+r["decide"], [len(state)-split+i for i in r["opts"]]))
        hidden = model._rows_hidden(rows, cache=cache, prefix_len=split)
        for h, (d, opts) in zip(hidden, readouts, strict=True):
            yield model.head(h[d], h[torch.tensor(opts)]).float().tolist()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--hf", type=Path, required=True)
    p.add_argument("--fast", action="store_true")
    p.add_argument("--full-check", action="store_true")
    p.add_argument("--batch", type=int, default=4)
    p.add_argument("--limit", type=int, default=1)
    p.add_argument("--all-menus", action="store_true")
    p.add_argument("--extra-originals", action="store_true")
    p.add_argument("--qid")
    p.add_argument("--out", type=Path, default=Path("cpu_smoke.jsonl"))
    args = p.parse_args()
    args.size = "4B"
    os.environ["HF_HUB_CACHE"] = str(args.hf.resolve() / "hub")
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    import torch
    meta = json.loads(Path("manifest.json").read_bytes())
    args.questions = Path("plan.jsonl")
    args.sha256 = meta["hashes"]["plan.jsonl"]
    check(native.sha(native.__file__) == meta["runner_sha256"], "Runner changed")
    qs = sorted(native.dataset(args), key=lambda q: len(q["evidence"]))
    if args.qid:
        qs = [q for q in qs if q["qid"] == args.qid]
    qs = qs[:args.limit]
    if args.extra_originals:
        args.questions = Path("extra_originals.jsonl")
        args.sha256 = meta["hashes"]["extra_originals.jsonl"]
        qs.extend(sorted(native.dataset(args), key=lambda q: len(q["evidence"])))
    if args.out.exists():
        complete = set()
        for line in native.records(args.out):
            check(line["fast"] == args.fast and line["device"] == "cpu", "CPU settings changed")
            if line["variant"] == "prefix":
                complete.add(native.rkey(line))
    else:
        complete = set()
    t0 = perf_counter()
    tok, model = load_cpu(args, meta)
    print("Loaded unmerged BF16 model on", torch.get_num_threads(), "CPU cores", perf_counter()-t0, flush=True)
    with torch.inference_mode(), args.out.open("a", encoding="utf8") as out:
        if args.fast:
            fast_linear(model)
        for q in qs:
            t0 = perf_counter()
            views = [v for v in q["views"] if args.all_menus or v["arm"] == "cached"]
            if all((*native.qkey(q),tuple(v["order"])) in complete for v in views):
                continue
            encs = [native.encode(q, v["order"], tok, model) for v in views]
            for e, v in zip(encs, views, strict=True):
                check(v["sha256"] is None or v["sha256"] == input_digest(e), "Encoded ID drift")
            def save(v, e, z, variant):
                if variant == "prefix" and (*native.qkey(q),tuple(v["order"])) in complete:
                    return
                record = native.row(args, q, v["order"], e, z, 1 if variant == "full" else args.batch)
                record.update(variant=variant, fast=args.fast, device="cpu", arm=v["arm"])
                out.write(native.dump(record) + "\n")
                out.flush()
            if args.full_check:
                z, = native.logits(model, [encs[0]])
                save(views[0], encs[0], z, "full")
                print("Full", q["qid"], perf_counter()-t0, z, flush=True)
                t0 = perf_counter()
            for v,e,z in zip(views, encs, prefix_scores(model, encs, args.batch), strict=True):
                save(v,e,z,"prefix")
            print("Prefix", q["qid"], len(views), "menus in", round(perf_counter()-t0,2), "s", flush=True)


if __name__ == "__main__":
    main()
