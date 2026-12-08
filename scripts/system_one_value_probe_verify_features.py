"""Verify the blind KEV export against locally retokenized public stems; no label files are needed."""
import hashlib
import json
import argparse
from pathlib import Path
import re

import torch
from tokenizers import Tokenizer


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main(public=None, out=None, protocol=None):
    root = Path(__file__).resolve().parents[1]
    run = root / "results/system_one_value_probe_20261203"
    public = public or run / "data/all_public.jsonl"
    out = out or run / "online"
    protocol = protocol or root / "configs/system_one_value_probe_20261203.json"
    receipt = json.loads((out / "complete.json").read_bytes())
    assert all(sha(out / name) == digest for name, digest in receipt["files"].items())
    assert receipt["runner_sha256"] == sha(root / "scripts/system_one_value_probe_features.py")
    assert receipt["protocol_sha256"] == sha(protocol)
    assert receipt["public_sha256"] == sha(public)
    public_rows = [json.loads(line) for line in public.read_bytes().splitlines()]
    observations = [json.loads(line) for line in (out / "tokens.jsonl").read_bytes().splitlines()]
    base = receipt["identity"]["base"].replace("/", "--")
    tok_file = root / ".cache/huggingface/hub" / ("models--" + base) / "snapshots" / receipt["identity"]["base_revision"] / "tokenizer.json"
    tok = Tokenizer.from_file(str(tok_file))
    delimiters = [tok.token_to_id(s) for s in ("<|fim_prefix|>", "<|fim_middle|>", "<|box_start|>", "<|box_end|>", "<|fim_suffix|>")]
    assert all(n is not None for n in delimiters)
    torch.set_num_threads(2)
    features = torch.load(out / "features.pt", map_location="cpu", weights_only=True)
    assert list(features) == [q["opaque_id"] for q in public_rows]
    widths = {"last16": torch.bfloat16, "last24": torch.bfloat16, "mean0": torch.float32,
              "mean16": torch.float32, "mean24": torch.float32}
    for q, actual in zip(public_rows, observations, strict=True):
        assert set(q) == {"opaque_id", "evidence"} and actual["opaque_id"] == q["opaque_id"]
        escaped = re.sub(r"<\|([A-Za-z0-9_]+)\|>", r"<¦\1¦>", q["evidence"])
        ids = [delimiters[0], *tok.encode(escaped, add_special_tokens=False).ids]
        assert actual["input_ids"] == ids and not set(delimiters).intersection(ids[1:])
        assert actual["token_ids_sha256"] == hashlib.sha256(json.dumps(ids, separators=(",", ":")).encode()).hexdigest()
        assert actual["backbone_calls"] == 1 and actual["pointer_calls"] == 0 and actual["tokens"] == len(ids)
        vectors = features[q["opaque_id"]]
        assert set(vectors) == set(widths)
        for key, v in vectors.items():
            assert v.shape == (2560,) and v.dtype == widths[key]
            assert torch.isfinite(v).all() and v.abs().sum() > 0
    report = dict(endpoints=len(public_rows), independently_retokenized_correct=len(observations),
                  all_features_finite_and_nonzero=len(features) * len(widths),
                  native_pointer_calls=receipt["pointer_calls"], backbone_forwards=receipt["backbone_forwards"],
                  actual_ids_exactly_state_plus_visible_stem=True, menu_and_decision_delimiters_in_content=0,
                  protocol_sha256=receipt["protocol_sha256"], public_sha256=receipt["public_sha256"],
                  receipt_sha256=sha(out / "complete.json"), tokenizer_sha256=sha(tok_file), verifier_sha256=sha(Path(__file__)))
    destination = out / "independent_verification.json"
    data = (json.dumps(report, indent=2) + "\n").encode()
    if destination.exists():
        assert destination.read_bytes() == data
    else:
        with destination.open("xb") as f:
            f.write(data)
    print(json.dumps(report))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--public", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--protocol", type=Path)
    args = parser.parse_args()
    main(args.public, args.out, args.protocol)
