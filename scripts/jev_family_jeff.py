"""Run the official Jeff 1.1 choice head on a frozen, public JSONL request file.

Set PYTHONPATH to src/ in the official j-geuter/Jeff v1.3.0 checkout.
The released model folder must contain both the merged backbone and the head.
"""
import argparse
import hashlib
import json
import math
import os
import platform
import runpy
from importlib.metadata import version
from pathlib import Path

import torch
from jeff import JeffModel


def sha256_file(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--official-smoke", type=Path, help="Path to scripts/smoke_test.py in the pinned checkout")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    output = args.output_dir / "predictions.jsonl"
    partial = args.output_dir / "predictions.partial.jsonl"
    if output.exists():
        raise FileExistsError(output)
    rows = [json.loads(line) for line in args.input.read_text("utf-8").splitlines() if line.strip()]
    identities = [(r["dataset"], r["qid"], r["panel"]) for r in rows]
    if not rows or len(set(identities)) != len(rows):
        raise ValueError("Expected a nonempty panel with unique (dataset, qid, panel) keys")
    model = JeffModel(args.weights, device=args.device, long_input="refuse", reasoning=False, commit=False)
    if args.official_smoke:
        fixture = runpy.run_path(str(args.official_smoke))
        req = fixture["REQUEST"]
        actual = model.decide(req["state"], req["questions"])
        expected = json.loads(fixture["EXPECTED"].read_text())[model.name]["no-commit"]
        got, want = (fixture["probabilities"](item) for item in (actual, expected))
        if got.keys() != want.keys():
            raise ValueError("Native smoke fixture keys disagree")
        max_delta = max(abs(got[key] - want[key]) for key in want)
        smoke = {"maximum_probability_difference": max_delta, "official_tolerance": 0.05,
                 "actual": actual, "expected": expected}
        (args.output_dir / "official_smoke.json").write_text(json.dumps(smoke, indent=2) + "\n", "utf-8")
        if max_delta > smoke["official_tolerance"]:
            raise ValueError(f"Native smoke divergence exceeds the upstream tolerance: {max_delta}")
    with partial.open("w", encoding="utf-8") as stream:
        for row in rows:
            candidates = row["candidates"]
            ids = [c["id"] for c in candidates]
            if not 2 <= len(ids) <= 16 or len(set(ids)) != len(ids):
                raise ValueError(f"Single-pass choice requires 2–16 distinct candidates: {ids}")
            question = {
                "type": "choice",
                "instructions": row["instruction"],
                "criteria": {c["id"]: c["description"] for c in candidates},
            }
            # The same three steps as JeffModel.decide, retaining its native diagnostics.
            model.decider.start_request()
            prepared = model.row(row["evidence"], question, row["question_id"])
            if [c["id"] for c in prepared["options"]] != ids:
                raise ValueError("Option order changed during native question mapping")
            raw_probs, logits, tokens, seconds = model.decider.decide(prepared)
            answer = model.answer("choice", ids, raw_probs)
            probabilities = [answer["probabilities"][key] for key in ids]
            diag = model.decider.last
            if diag["shortened"] or diag["thought"] or diag["output_tokens"]:
                raise RuntimeError(f"Unexpected native decision diagnostics: {diag}")
            if not all(0 <= p <= 1 for p in probabilities) or not math.isclose(sum(probabilities), 1.0, abs_tol=1e-5):
                raise ValueError("Invalid native choice distribution")
            prediction = {
                "dataset": row["dataset"], "qid": row["qid"], "panel": row["panel"],
                "ids": ids, "probabilities": probabilities, "logits": logits,
                "choice": answer["choice"], "input_tokens": tokens, "output_tokens": 0,
                "shortened": False, "forward_seconds": seconds,
            }
            stream.write(json.dumps(prediction, ensure_ascii=False, allow_nan=False) + "\n")
            stream.flush()
    partial.replace(output)
    environment = {
        "model": model.name, "model_revision": "e2c4fb2f00189672c77e9d9a1619a8fd4884ab2d",
        "serving_code": "https://github.com/j-geuter/Jeff/tree/2c446ca3249f31c83cc4a230f3aed605858da330",
        "weights_checksums_sha256": sha256_file(args.weights / "SHA256SUMS"),
        "public_input_sha256": sha256_file(args.input), "runner_sha256": sha256_file(Path(__file__)),
        "predictions_sha256": sha256_file(output), "rows": len(rows),
        "python": platform.python_version(), "packages": {
            name: version(name) for name in ("torch", "transformers", "huggingface-hub", "safetensors", "accelerate")
        },
        "device": args.device, "visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "gpu": torch.cuda.get_device_name(args.device) if args.device.startswith("cuda") else None,
        "cuda": torch.version.cuda, "dtype": str(model.decider.base.dtype), "rule": model.rule,
        "bidirectional": model.decider.bidirectional, "reasoning": False, "long_input": "refuse",
    }
    (args.output_dir / "environment.json").write_text(
        json.dumps(environment, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(f"Finished {len(rows)} single-pass decisions", flush=True)


if __name__ == "__main__":
    main()
