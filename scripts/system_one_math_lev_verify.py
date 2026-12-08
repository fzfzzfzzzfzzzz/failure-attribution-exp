"""Verify a Lev release and replay one archived four-depth trajectory at fixed budgets."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess

import torch
from kev import api
from kev.checkpoint import Checkpoint, LoadOptions

from system_one_math_models import RELEASES, choice_schema
from system_one_math_run import INSTRUCTION


def main(folder, run, device):
    complete = json.loads((run / "complete.json").read_bytes())
    predictions = (run / "predictions.jsonl").read_bytes()
    if hashlib.sha256(predictions).hexdigest() != complete["sha256"]:
        raise ValueError("Prediction file hash mismatch")
    files = json.loads((folder / "manifest.json").read_bytes())["files"]
    hashes = {}
    for name in ("adapter_model.safetensors", "head.pt", "adapter_config.json", "temperatures.json"):
        with (folder/name).open("rb") as stream:
            sha = hashlib.file_digest(stream, "sha256").hexdigest()
        if sha != files[name]["sha256"]:
            raise ValueError(f"Release SHA256 mismatch: {name}")
        hashes[name] = sha
    official = Path(api.__file__).resolve().parents[1]
    revision = subprocess.check_output(["git", "-C", str(official), "rev-parse", "HEAD"], text=True).strip()
    if revision != "fd584e9b4893ed040054e10995a77aa339ec3313":
        raise ValueError("Load the pinned OpenLAIR code checkout")
    row = json.loads(predictions.splitlines()[0])
    checkpoint = Checkpoint(str(folder))
    tok, model = checkpoint.load(device, LoadOptions(temperature=1.0))
    temp = json.loads((folder / "temperatures.json").read_bytes())["temperatures"]
    spec = choice_schema(INSTRUCTION, row["choices"])
    record, info = api.to_record(api.SystemOneRequest(state=row["question"], questions={"answer": spec}))
    assert info[0]["keys"] == list(spec["criteria"])
    encoded = model.encode(tok, record, strict=True)
    with torch.inference_mode():
        fixed = []
        for depth, t in enumerate(temp, 1):
            model.set_depth(depth)
            z = model.forward_batch([encoded])[0][0]
            fixed.append((z.float()/t).softmax(-1).tolist())
    delta = max(abs(p-q) for a,b in zip(fixed,row["loop_probabilities"],strict=True)
                for p,q in zip(a,b,strict=True))
    if delta > 1e-5:
        raise ValueError(f"Fixed-budget and full-trajectory readout differ by {delta}")
    output = dict(model=RELEASES["lev-1.4b"], code_repository="https://github.com/OpenLAIR/lev",
                  code_revision=revision, backbone=checkpoint.meta.base,
                  backbone_revision=checkpoint.meta.base_revision, weights_dtype=checkpoint.meta.weights_dtype,
                  file_sha256=hashes, temperatures=temp, reference_item=row["item_id"],
                  fixed_budget_probabilities=fixed, max_absolute_probability_difference=delta)
    (run / "native_parity.json").write_text(json.dumps(output, indent=2)+"\n", encoding="utf-8")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model-dir", required=True, type=Path)
    p.add_argument("--run", required=True, type=Path)
    p.add_argument("--device", default="cuda:0")
    a = p.parse_args()
    main(a.model_dir, a.run, a.device)
