"""Score the frozen public candidate panel with Cloudflare's native Clef decision head."""

import argparse
import hashlib
import importlib.util
import json
import socket
import sys
from importlib import metadata
from pathlib import Path
from time import perf_counter

import torch


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_release_code(model_dir):
    path = model_dir / "joint_schema_model.py"
    spec = importlib.util.spec_from_file_location("clef_release", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def encode_public(row, release, processor, max_length):
    ids = [candidate["id"] for candidate in row["candidates"]]
    if not ids or any(not isinstance(key, str) or not key for key in ids) or len(ids) != len(set(ids)):
        raise ValueError(f"Invalid candidate IDs in {row['qid']}")
    # The official encoder sorts option IDs. Prefix a slot only when needed to
    # present the requested order, retaining the original ID and description.
    model_ids = ids if ids == sorted(ids) else [
        f"{i:0{len(str(len(ids)))}d}_{key}" for i, key in enumerate(ids, start=1)
    ]
    question_id = row["question_id"]
    criteria = {key: candidate["description"] for key, candidate in zip(model_ids, row["candidates"])}
    request = {
        "state": row["evidence"],
        "questions": {
            question_id: {"type": "choice", "instructions": row["instruction"], "criteria": criteria}
        },
    }
    # The release silently truncates the state. One extra token detects overflow
    # without changing an input that fits the configured budget.
    encoded = release.encode_record(
        processor.tokenizer, request, processor=processor, max_length=max_length + 1
    )
    if len(encoded.input_ids) > max_length:
        raise ValueError(f"{row['qid']} exceeds {max_length} tokens")
    if list(encoded.questions[0].option_ids) != model_ids:
        raise ValueError(f"Clef changed the requested option order for {row['qid']}")
    return ids, model_ids, encoded


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", required=True, type=Path)
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--max-length", type=int, default=16_384)
    args = parser.parse_args()
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    input_rows = [json.loads(line) for line in args.input.read_text(encoding="utf-8").splitlines() if line]
    keys = [(r["panel"], r["dataset"], r["qid"]) for r in input_rows]
    if not keys or len(keys) != len(set(keys)):
        raise ValueError("Expected a nonempty public panel with unique (panel,dataset,qid) keys")

    device = torch.device("cuda:0")
    release = load_release_code(args.model_dir)
    model, processor = release.load_release_model(args.model_dir, device=device, dtype=torch.bfloat16)
    partial = out / "predictions.partial.jsonl"
    with torch.inference_mode(), partial.open("w", encoding="utf-8") as stream:
        for i, row in enumerate(input_rows, start=1):
            start = perf_counter()
            ids, model_ids, encoded = encode_public(row, release, processor, args.max_length)
            batch = release.collate_records([encoded], processor.tokenizer.pad_token_id, device)
            logits = model(batch)[0][0].float()
            if logits.ndim != 1 or len(logits) != len(ids) or not logits.isfinite().all().item():
                raise ValueError(f"Invalid candidate logits for {row['qid']}")
            probs = logits.softmax(-1).tolist()
            raw_logits = logits.tolist()
            latency_ms = (perf_counter() - start) * 1000
            prediction = {name: row[name] for name in ("dataset", "qid", "panel")}
            prediction.update(
                ids=ids, model_ids=model_ids, probabilities=probs, logits=raw_logits,
                input_tokens=len(encoded.input_ids), latency_ms=latency_ms,
            )
            stream.write(json.dumps(prediction, ensure_ascii=False, allow_nan=False) + "\n")
            stream.flush()
            if i == 1 or i % 25 == 0:
                print(f"Scored {i}/{len(keys)}", flush=True)
    predictions = out / "predictions.jsonl"
    partial.replace(predictions)
    environment = {
        "model": "Cloudflare/clef-flash", "revision": args.revision,
        "dtype": "bfloat16", "batch_size": 1, "max_length": args.max_length,
        "release_code_sha256": sha256(args.model_dir / "joint_schema_model.py"),
        "runner_sha256": sha256(Path(__file__)), "public_sha256": sha256(args.input),
        "predictions_sha256": sha256(predictions), "count": len(keys),
        "hostname": socket.gethostname(), "gpu": torch.cuda.get_device_name(device),
        "peak_gpu_allocated_bytes": torch.cuda.max_memory_allocated(device),
        "python": sys.version, "cuda": torch.version.cuda,
        "versions": {
            p: metadata.version(p)
            for p in ("torch", "transformers", "accelerate", "safetensors", "torchvision", "pillow")
        },
    }
    (out / "environment.json").write_text(json.dumps(environment, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
