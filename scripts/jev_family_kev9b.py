"""Run native Kev-9B on ordered public choice menus, using pinned HF snapshots."""
import argparse
import hashlib
from importlib.metadata import version
import json
import math
import os
from pathlib import Path
import platform
import socket
import subprocess
import time

import torch
from huggingface_hub import snapshot_download
from kev import api, checkpoint, model as kev_model


REPO = "jaredpalmer/kev-9b"
REVISION = "b5d8c18e44c60888d138b65cb6507ff0a5a448a0"
BASE = "Qwen/Qwen3.5-9B-Base"
BASE_REVISION = "68c46c4b3498877f3ef123c856ecfde50c39f404"


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def load_public(path, expected):
    if sha(path) != expected:
        raise ValueError(f"Public input hash mismatch on {path}")
    rows = [json.loads(line) for line in path.read_bytes().splitlines()]
    if not rows or len({(r["dataset"], r["qid"]) for r in rows}) != len(rows):
        raise ValueError("Expected a nonempty, unique public panel")
    return rows


def collect(rows, tokenizer, model, out):
    out.mkdir(parents=True, exist_ok=True)
    path = out / "predictions.jsonl"
    if path.exists():
        raise FileExistsError(path)
    partial = out / "predictions.partial.jsonl"
    with partial.open("w", encoding="utf-8") as stream, torch.inference_mode():
        for index, row in enumerate(rows, 1):
            ids = [c["id"] for c in row["candidates"]]
            criteria = {c["id"]: c["description"] for c in row["candidates"]}
            if list(criteria) != ids or not 2 <= len(ids) <= 16:
                raise ValueError(f"Invalid public candidates on {row['qid']}")
            qid = row["question_id"]
            request = api.SystemOneRequest(
                model=REPO, state=row["evidence"], questions={qid: {
                    "type": "choice", "instructions": row["instruction"], "criteria": criteria,
                }},
            )
            record, info = api.to_record(request)
            enc = kev_model.admit(model, tokenizer, record, truncate=False)
            if info[0]["keys"] != ids or info[0]["id"] != qid or enc["state_truncated"]:
                raise ValueError("Invalid native input encoding")
            torch.cuda.synchronize()
            start = time.perf_counter()
            distribution, = model.probs(enc)
            probs = distribution.tolist()
            torch.cuda.synchronize()
            elapsed = time.perf_counter() - start
            if (len(probs) != len(ids) or not all(math.isfinite(p) and 0 <= p <= 1 for p in probs)
                    or not math.isclose(sum(probs), 1., abs_tol=1e-5)):
                raise ValueError(f"Invalid native probabilities on {row['qid']}")
            choice = api.to_answers([probs], info)[qid]["choice"]
            result = dict(dataset=row["dataset"], qid=row["qid"], panel=row["panel"], ids=ids,
                          probabilities=probs, choice=choice, input_tokens=len(enc["ids"]),
                          state_tokens=enc["state_tokens"], output_tokens=0, shortened=False,
                          input_ids_sha256=hashlib.sha256(json.dumps(enc["ids"]).encode()).hexdigest(),
                          forward_seconds=elapsed)
            stream.write(json.dumps(result, ensure_ascii=False, allow_nan=False) + "\n")
            stream.flush()
            if index % 25 == 0 or index == len(rows):
                print(f"{out.name}: {index}/{len(rows)}", flush=True)
    partial.replace(path)
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, action="append")
    parser.add_argument("--sha256", required=True, action="append")
    parser.add_argument("--output-dir", type=Path, required=True, action="append")
    args = parser.parse_args()
    batches = [(p, s, o, load_public(p, s)) for p, s, o in
               zip(args.input, args.sha256, args.output_dir, strict=True)]
    if len({o.resolve() for _, _, o, _ in batches}) != len(batches):
        raise ValueError("Provide a separate directory for each panel")
    adapter = Path(snapshot_download(REPO, revision=REVISION, local_files_only=True,
                                     allow_patterns=["head.pt", "adapter_config.json", "adapter_model.safetensors"]))
    base = Path(snapshot_download(BASE, revision=BASE_REVISION, local_files_only=True,
                                  allow_patterns=["config.json", "tokenizer*.json", "model*.safetensors",
                                                  "model.safetensors.index.json"]))
    ck = checkpoint.Checkpoint(adapter)
    if (adapter.name != REVISION or base.name != BASE_REVISION or ck.meta.base != BASE
            or ck.meta.base_revision != BASE_REVISION):
        raise ValueError("Release metadata disagrees with pinned snapshots")
    gpu = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    if not gpu.isdigit() or torch.cuda.device_count() != 1:
        raise ValueError("Select one physical GPU with CUDA_VISIBLE_DEVICES")
    gpu_info = subprocess.check_output(["nvidia-smi", "-i", gpu, "--query-gpu=uuid,compute_mode",
                                        "--format=csv,noheader"], text=True).strip()
    gpu_uuid, mode = (s.strip() for s in gpu_info.split(","))
    if mode.lower() == "prohibited":
        raise RuntimeError(f"Compute is disabled on GPU {gpu}")
    if gpu_uuid.removeprefix("GPU-").lower() != str(torch.cuda.get_device_properties(0).uuid).lower():
        raise ValueError("Visible CUDA device does not match the physical GPU index")
    occupied = subprocess.check_output(["nvidia-smi", "-i", gpu,
                                        "--query-compute-apps=pid", "--format=csv,noheader"], text=True)
    if occupied.strip():
        raise RuntimeError(f"GPU {gpu} already has a compute process")
    torch.manual_seed(42)
    tokenizer, model = ck.load("cuda:0", checkpoint.LoadOptions(dtype=torch.bfloat16, merge=True, attn="sdpa"))
    options = ck.adapter_config()
    source_files = [Path(m.__file__).resolve() for m in (api, checkpoint, kev_model)]
    shards = sorted(base.glob("model*.safetensors"))
    if len(shards) != 4:
        raise RuntimeError("Expected the four pinned backbone shards")
    weights = {}
    for file in [*shards, adapter / "head.pt", adapter / "adapter_model.safetensors"]:
        digest = sha(file)
        if file.resolve().name != digest:
            raise ValueError(f"Snapshot content differs from the pinned HF blob for {file.name}")
        weights[file.name] = digest
    metadata = dict(model=REPO, model_revision=REVISION, base=BASE, base_revision=BASE_REVISION,
                    weight_sha256=weights, runner_sha256=sha(__file__),
                    native_source_sha256={f.name: sha(f) for f in source_files},
                    native_path="kev.api.to_record / kev.model.admit(truncate=False) / DecisionModel.probs",
                    host=socket.gethostname(), gpu=torch.cuda.get_device_name(0), physical_gpu=gpu,
                    gpu_uuid=gpu_uuid, compute_mode=mode,
                    python=platform.python_version(), cuda=torch.version.cuda,
                    packages={k: version(k) for k in ("torch", "transformers", "peft", "huggingface-hub")},
                    dtype=str(next(model.lm.parameters()).dtype), head_dtype=str(next(model.head.parameters()).dtype),
                    temperature=model.head.temperature, rank=options["r"], lora_merged=True,
                    seed=42, cross_request_cache=False, text_generation=False, attention="sdpa")
    for _, input_sha256, out, rows in batches:
        path = collect(rows, tokenizer, model, out)
        record = dict(metadata, public_input_sha256=input_sha256, rows=len(rows),
                      predictions_sha256=sha(path))
        (out / "metadata.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
