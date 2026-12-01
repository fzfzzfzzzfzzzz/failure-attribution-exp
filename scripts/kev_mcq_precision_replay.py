"""Replay the BF16 correct-to-wrong deletion events at FP32 with the identical stored weights."""
import argparse
from collections import Counter
from contextlib import ExitStack
import fcntl
import json
import os
from pathlib import Path
import struct
import subprocess
import sys

from kev_mcq_deletion_run import REVISION, WEIGHTS, Scorer, digest, read_jsonl, state_text


def stored_dtypes(files):
    counts = Counter()
    for path in files:
        with path.open("rb") as handle:
            header_length = struct.unpack("<Q", handle.read(8))[0]
            header = json.loads(handle.read(header_length))
        counts.update(tensor["dtype"] for name, tensor in header.items() if name != "__metadata__")
    return dict(counts)


def winner(scores):
    best = max(scores.values())
    winners = [label for label, logit in scores.items() if logit == best]
    return winners[0] if len(winners) == 1 else None


def run(args):
    root = Path.cwd()
    cache = root/".cache/huggingface"
    os.environ.update(CUDA_VISIBLE_DEVICES=str(args.gpu), HF_HOME=str(cache), HF_HUB_CACHE=str(cache/"hub"),
                      TRANSFORMERS_OFFLINE="1", HF_HUB_OFFLINE="1", OMP_NUM_THREADS="3", KEV_DTYPE="fp32",
                      KEV_BACKEND="torch", KEV_FUSED="0", KEV_MERGE="0", KEV_CUDA_GRAPHS="0",
                      KEV_TEMPERATURE="1.0", KEV_PREFIX_CACHE="0", KEV_DATE_FACTS="0", KEV_MAX_BATCH="1")
    sys.path.insert(0, str(root/"vendor/kev"))
    import torch
    from kev.checkpoint import Checkpoint, LoadOptions

    torch.manual_seed(42)
    torch.set_num_threads(3)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    preds = read_jsonl(args.predictions)
    questions = {(q["dataset"], q["id"]): q for q in read_jsonl(args.inputs)}
    ckdir = cache/"hub/models--jaredpalmer--kev-4b/snapshots"/REVISION
    assert all(digest(ckdir/n) == value for n, value in WEIGHTS.items())
    with ExitStack() as stack:
        lock = stack.enter_context((root/f".cache/p2_gpu{args.gpu}.lock").open("a"))
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        used = int(subprocess.check_output(["nvidia-smi", "-i", str(args.gpu), "--query-gpu=memory.used",
                                            "--format=csv,noheader,nounits"], text=True).strip())
        if used > 700:
            raise RuntimeError(f"GPU {args.gpu} already has {used} MiB in use")
        checkpoint = Checkpoint(str(ckdir))
        tok, model = checkpoint.load("cuda", LoadOptions.from_env())
        assert model.hybrid and not model.option_isolation and not model.training and model.head.temperature == 1
        assert {p.dtype for p in model.parameters()} == {torch.float32}
        scorer = Scorer(tok, model, stack)
        result = []
        calls = 0
        for bf in preds:
            gold = bf["answerKey"]
            f = bf["full"]["logits"]
            if winner(f) != gold:
                continue
            targets = [(rm, winner(d["logits"])) for rm,d in bf["deleted"].items() if rm != gold
                       and winner(d["logits"]) not in (gold,None)]
            if not targets:
                continue
            item = questions[(bf["dataset"], bf["id"])]
            menu = {c["label"]: c["text"] for c in item["choices"]}
            state = state_text(item, bf["arm"])
            full, qf, kf = scorer.evaluate(state, menu)
            repeat, _, _ = scorer.evaluate(state, menu)
            assert full == repeat
            calls += 2
            for rm, rival in targets:
                subset = {k:v for k,v in menu.items() if k != rm}
                reduced, qr, kr = scorer.evaluate(state, subset)
                calls += 1
                keys = kf[[list(menu).index(k) for k in subset]]
                cross = {
                    "reduced_full": dict(zip(subset, ((keys @ qr) * model.head.scale).tolist(), strict=True)),
                    "full_reduced": dict(zip(subset, ((kr @ qf) * model.head.scale).tolist(), strict=True)),
                }
                orig = bf["deleted"][rm]["logits"]
                result.append({
                    "id": bf["id"], "dataset": bf["dataset"], "arm": bf["arm"], "answerKey": gold,
                    "removed": rm, "bf16_rival": rival, "bf16_full_margin": f[gold]-f[rival],
                    "bf16_reduced_margin": orig[gold]-orig[rival], "full": full, "reduced": reduced,
                    "fp32_full_margin": full["logits"][gold]-full["logits"][rival],
                    "fp32_reduced_margin": reduced["logits"][gold]-reduced["logits"][rival],
                    "fp32_full_winner": winner(full["logits"]), "fp32_reduced_winner": winner(reduced["logits"]),
                    "fp32_cross_logits": cross, "q_change": (qf-qr).abs().max().item(),
                    "k_change_by_option": dict(zip(subset, (keys-kr).abs().amax(1).tolist(), strict=True)),
                })
        base_dir = cache / ("hub/models--" + checkpoint.meta.base.replace("/", "--")) / "snapshots" / checkpoint.meta.base_revision
        dtype_info = {
            "stored_base_tensor_dtypes": stored_dtypes(sorted(base_dir.glob("model*.safetensors"))),
            "stored_adapter_tensor_dtypes": stored_dtypes([ckdir/"adapter_model.safetensors"]),
            "loaded_parameter_dtypes": dict(Counter(str(p.dtype) for p in model.parameters())),
            "torch": torch.__version__, "cuda": torch.version.cuda, "gpu": torch.cuda.get_device_name(),
            "tf32_matmul": torch.backends.cuda.matmul.allow_tf32, "tf32_cudnn": torch.backends.cudnn.allow_tf32,
            "precision": torch.get_float32_matmul_precision(),
        }
        assert dtype_info["stored_base_tensor_dtypes"]
        output = {"model_revision": REVISION, "weights_sha256": WEIGHTS, "base_revision": checkpoint.meta.base_revision,
                  "source_sha256": digest(Path(__file__)), "main_runner_sha256": digest(Path(__file__).with_name("kev_mcq_deletion_run.py")),
                  "predictions_sha256": digest(args.predictions), "n_calls": calls, "config": dtype_info, "events": result}
        tmp = args.output.with_suffix(".pending")
        tmp.write_text(json.dumps(output, ensure_ascii=False, allow_nan=False), encoding="utf-8")
        tmp.replace(args.output)
        print(dtype_info, "events", len(result), "calls", calls, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--inputs", type=Path, default=Path("data/processed/kev_mcq_deletion/validation_sample.jsonl"))
    p.add_argument("--predictions", type=Path, default=Path("results/kev_mcq_deletion/predictions.jsonl"))
    p.add_argument("--output", type=Path, default=Path("results/kev_mcq_deletion/fp32_replay.json"))
    p.add_argument("--gpu", type=int, default=0)
    run(p.parse_args())

