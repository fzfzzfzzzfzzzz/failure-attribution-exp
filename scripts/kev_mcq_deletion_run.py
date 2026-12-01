"""Score intact and leave-one-out MCQ menus with the public native Kev pointer."""
import argparse
from contextlib import ExitStack
import hashlib
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import time


REVISION = "6cfce5c2fa4b4bd64026336ab649c5ca78857d52"
WEIGHTS = {
    "head.pt": "dd633435998ecc751ac538717a3742e32149500fabf7d7276287dbf0693f347c",
    "adapter_model.safetensors": "90e817356246e7f18bfa7ca3d31794cd4fbeb3332a66a84cb51d9ceae925f2b2",
}
INSTRUCTION = "Choose the correct answer to the question from the available choices."
ARMS = ("stem_only", "full_options_in_state")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def json_line(value):
    return json.dumps(value, ensure_ascii=False, allow_nan=False)


def state_text(item, arm):
    if arm == "stem_only":
        return item["question"]
    rendered = "\n".join(choice["label"] + ": " + choice["text"] for choice in item["choices"])
    return item["question"] + "\n\nOriginal answer choices:\n" + rendered


class Scorer:
    def __init__(self, tok, model, stack):
        self.tok = tok
        self.model = model
        self.captured = {}

        def capture(name):
            def save(module, inputs, output):
                self.captured[name] = output.detach().float()
            return save

        for name, module in (("q", model.head.q), ("k", model.head.k), ("z", model.head)):
            handle = module.register_forward_hook(capture(name))
            stack.callback(handle.remove)

    def evaluate(self, state, menu):
        import torch
        from kev.api import SystemOneRequest, to_record
        from kev.model import admit

        req = SystemOneRequest(model="kev-4b", state=state,
                               questions={"answer": {"type": "choice", "instructions": INSTRUCTION, "criteria": menu}})
        record, metadata = to_record(req)
        labels = list(menu)
        assert metadata[0]["keys"] == labels
        enc = admit(self.model, self.tok, record, truncate=False)
        assert enc["state_tokens"] == enc["seg"].count(0)
        self.captured.clear()
        with torch.inference_mode():
            probabilities, _ = self.model.probs_batch([enc], [None], [False])
        probs = probabilities[0][0].flatten().float().cpu()
        query = self.captured["q"].reshape(-1)
        keys = self.captured["k"].reshape(len(menu), -1)
        native_logits = self.captured["z"].reshape(-1)
        dot_logits = (keys @ query) * self.model.head.scale
        assert torch.allclose(native_logits, dot_logits, atol=1e-5, rtol=1e-5)
        assert torch.allclose(torch.softmax(native_logits, 0).cpu(), probs, atol=1e-7, rtol=1e-6)
        assert probs.isfinite().all() and native_logits.isfinite().all()
        return {
            "probs": dict(zip(labels, probs.tolist(), strict=True)),
            "logits": dict(zip(labels, native_logits.tolist(), strict=True)),
            "state_tokens": enc["state_tokens"],
            "input_tokens": len(enc["ids"]),
        }, query, keys

    def item(self, item, arm):
        import torch

        menu = {choice["label"]: choice["text"] for choice in item["choices"]}
        labels = list(menu)
        assert len(labels) == len(item["choices"]) >= 3 and item["answerKey"] in labels
        state = state_text(item, arm)
        full, q_full, k_full = self.evaluate(state, menu)
        deleted = {}
        for removed in labels:
            keep = [label for label in labels if label != removed]
            reduced_menu = {label: menu[label] for label in keep}
            entry, q_reduced, k_reduced = self.evaluate(state, reduced_menu)
            k_common = k_full[[labels.index(label) for label in keep]]
            scale = self.model.head.scale
            terms = {
                "full_full": [full["logits"][label] for label in keep],
                "reduced_full": ((k_common @ q_reduced) * scale).tolist(),
                "full_reduced": ((k_reduced @ q_full) * scale).tolist(),
                "reduced_reduced": [entry["logits"][label] for label in keep],
            }
            entry["common_logits"] = {name: dict(zip(keep, values, strict=True)) for name, values in terms.items()}
            entry["key_max_abs_change"] = dict(zip(keep, (k_reduced - k_common).abs().amax(1).tolist(), strict=True))
            entry["query_max_abs_change"] = torch.max(torch.abs(q_reduced - q_full)).item()
            deleted[removed] = entry
        repeat, _, _ = self.evaluate(state, menu)
        return {
            "dataset": item["dataset"], "id": item["id"], "arm": arm, "answerKey": item["answerKey"],
            "labels": labels, "state_sha256": hashlib.sha256(state.encode("utf-8")).hexdigest(),
            "full": full, "repeat": repeat, "deleted": deleted,
        }


def shard(args):
    import fcntl

    root = Path.cwd()
    args.out.mkdir(parents=True, exist_ok=True)
    result = args.out / f"part_{args.index:02d}.jsonl"
    meta = result.with_suffix(".json")
    if result.exists() or meta.exists():
        raise RuntimeError(f"Output exists at {result} or {meta}")
    cache = root / ".cache/huggingface"
    os.environ.update(CUDA_VISIBLE_DEVICES=str(args.gpu), HF_HOME=str(cache), HF_HUB_CACHE=str(cache/"hub"),
                      TRANSFORMERS_OFFLINE="1", HF_HUB_OFFLINE="1", OMP_NUM_THREADS="3", KEV_DTYPE="bf16",
                      KEV_BACKEND="torch", KEV_FUSED="0", KEV_MERGE="0", KEV_CUDA_GRAPHS="0",
                      KEV_TEMPERATURE="1.0", KEV_PREFIX_CACHE="0", KEV_DATE_FACTS="0", KEV_MAX_BATCH="1")
    sys.path.insert(0, str(root/"vendor/kev"))
    with ExitStack() as stack:
        lock = stack.enter_context((root/f".cache/p2_gpu{args.gpu}.lock").open("a"))
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        memory = int(subprocess.check_output(["nvidia-smi", "-i", str(args.gpu), "--query-gpu=memory.used",
                                              "--format=csv,noheader,nounits"], text=True).strip())
        if memory > 700:
            raise RuntimeError(f"GPU {args.gpu} already has {memory} MiB in use")
        import torch
        from kev.checkpoint import Checkpoint, LoadOptions

        start = time.time()
        torch.manual_seed(42)
        torch.set_num_threads(3)
        ckdir = cache / "hub/models--jaredpalmer--kev-4b/snapshots" / REVISION
        assert all(digest(ckdir/name) == expected for name, expected in WEIGHTS.items())
        checkpoint = Checkpoint(str(ckdir))
        tok, model = checkpoint.load("cuda", LoadOptions.from_env())
        assert model.hybrid and not model.option_isolation and model.head.temperature == 1.0 and not model.training
        runner = Scorer(tok, model, stack)
        items = read_jsonl(args.inputs)[args.index::args.shards]
        calls = 0
        pending = result.with_suffix(".pending")
        with pending.open("w", encoding="utf-8") as handle:
            for i, item in enumerate(items):
                for arm in ARMS:
                    row = runner.item(item, arm)
                    handle.write(json_line(row) + "\n")
                    handle.flush()
                    calls += len(row["labels"]) + 2
                if i % 10 == 0:
                    print("items", i+1, "/", len(items), "calls", calls, flush=True)
        provenance = {
            "inputs_sha256": digest(args.inputs), "source_sha256": digest(Path(__file__)),
            "model_revision": REVISION, "weights_sha256": WEIGHTS, "base": checkpoint.meta.base,
            "base_revision": checkpoint.meta.base_revision, "torch": torch.__version__, "cuda": torch.version.cuda,
            "device": torch.cuda.get_device_name(), "host": socket.gethostname(), "gpu": args.gpu,
            "backbone_dtype": str(next(model.lm.parameters()).dtype), "head_dtype": str(model.head.q.weight.dtype),
            "temperature": model.head.temperature, "option_isolation": model.option_isolation, "seed": 42,
            "method": "admit(truncate=False); probs_batch(singleton,no_cached_prefix); eval",
            "instruction": INSTRUCTION, "question_id": "answer", "n_rows": len(items)*len(ARMS),
            "n_calls": calls, "shard_index": args.index, "shards": args.shards,
            "seconds": time.time()-start, "predictions_sha256": digest(pending),
        }
        meta.with_suffix(".metadata_pending").write_text(json_line(provenance), encoding="utf-8")
        pending.replace(result)
        meta.with_suffix(".metadata_pending").replace(meta)


def assemble(args):
    items = read_jsonl(args.inputs)
    rows = {}
    metadata = []
    for index in range(args.shards):
        path = args.out / f"part_{index:02d}.jsonl"
        meta = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
        assert meta["predictions_sha256"] == digest(path) and meta["inputs_sha256"] == digest(args.inputs)
        assert meta["model_revision"] == REVISION and meta["weights_sha256"] == WEIGHTS
        assert meta["source_sha256"] == digest(Path(__file__))
        part = read_jsonl(path)
        assert len(part) == meta["n_rows"]
        for row in part:
            key = (row["dataset"], row["id"], row["arm"])
            assert key not in rows
            rows[key] = row
        metadata.append(meta)
    result = args.out/"predictions.jsonl"
    pending = result.with_suffix(".pending")
    count = 0
    with pending.open("w", encoding="utf-8", newline="\n") as handle:
        for item in items:
            labels = [choice["label"] for choice in item["choices"]]
            for arm in ARMS:
                row = rows.pop((item["dataset"], item["id"], arm))
                assert row["labels"] == labels and row["answerKey"] == item["answerKey"]
                assert list(row["deleted"]) == labels and all(list(row[key]["logits"]) == labels for key in ("full","repeat"))
                for label, entry in row["deleted"].items():
                    keep = [key for key in labels if key != label]
                    assert list(entry["probs"]) == keep and list(entry["logits"]) == keep
                    assert all(list(values) == keep for values in entry["common_logits"].values())
                handle.write(json_line(row)+"\n")
                count += 1
    assert count == len(items)*len(ARMS) and not rows
    pending.replace(result)
    manifest = {"n_items": len(items), "n_rows": count, "n_calls": sum(m["n_calls"] for m in metadata),
                "inputs_sha256": digest(args.inputs), "predictions_sha256": digest(result), "shards": metadata}
    (args.out/"inference_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print("Merged", count, "rows,", manifest["n_calls"], "calls")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("shard", "assemble"))
    parser.add_argument("--inputs", type=Path, default=Path("data/processed/kev_mcq_deletion/validation_sample.jsonl"))
    parser.add_argument("--out", type=Path, default=Path("results/kev_mcq_deletion"))
    parser.add_argument("--shards", type=int, default=8)
    parser.add_argument("--index", type=int, default=0)
    parser.add_argument("--gpu", type=int, default=0)
    arguments = parser.parse_args()
    if arguments.mode == "shard":
        shard(arguments)
    else:
        assemble(arguments)

