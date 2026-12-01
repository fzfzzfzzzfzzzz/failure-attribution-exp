"""Verify independently sealed remote shards and restore the frozen sample order."""

import json
from pathlib import Path

from kev_deletion_pilot_infer import BASE_REVISION, REVISION, WEIGHTS, check_saved, expected_calls, file_hash, read_rows
from kev_deletion_pilot_prepare import FIXTURE, FIXTURE_SHA, OUT, ROOT, as_jsonl, write_frozen


def main():
    preparation = json.loads((OUT / "preparation.json").read_bytes())
    remote = {}
    for line in (OUT / "remote_sha256.txt").read_text(encoding="ascii").splitlines():
        checksum, name = line.split()
        remote[name] = checksum
    runner = ROOT / "scripts/kev_deletion_pilot_infer.py"
    native = {f"kev.{name}": file_hash(ROOT / f"vendor/kev/kev/{name}.py")
              for name in ("api", "checkpoint", "model")}
    if (file_hash(FIXTURE) != FIXTURE_SHA or file_hash(OUT / "pilot_inputs.jsonl") != preparation["inputs_sha256"]
            or file_hash(OUT / "pilot_labels.jsonl") != preparation["labels_sha256"]):
        raise ValueError("Pilot source mismatch")
    inputs = read_rows(OUT / "pilot_inputs.jsonl")
    parts = list(OUT.glob("part_*.jsonl.manifest.json"))
    expected_n = 4
    if len(parts) != expected_n:
        raise ValueError("Incomplete shard set")
    merged = [None] * len(inputs)
    summaries = []
    for i in range(expected_n):
        out = OUT / f"part_{i}.jsonl"
        meta = Path(str(out) + ".manifest.json")
        for path in (out, meta):
            if file_hash(path) != remote[path.name]:
                raise ValueError(f"Transfer hash mismatch: {path}")
        manifest = json.loads(meta.read_bytes())
        rows = read_rows(out)
        selected = inputs[i::expected_n]
        required = dict(input_sha256=preparation["inputs_sha256"], runner_sha256=file_hash(runner),
                        model_revision=REVISION, base_revision=BASE_REVISION, weights_sha256=WEIGHTS,
                        kev_sha256=native, n_items=len(selected), expected_calls=sum(map(expected_calls, selected)),
                        index=i, shards=expected_n)
        if any(manifest[k] != v for k, v in required.items()) or len(rows) != len(selected):
            raise ValueError(f"Shard {i} specification or coverage mismatch")
        for j, (item, row) in enumerate(zip(selected, rows, strict=True)):
            check_saved(row, item)
            merged[j * expected_n + i] = row
        summaries.append(dict(index=i, sha256=file_hash(out), manifest_sha256=file_hash(meta), questions=len(rows),
                              calls=manifest["expected_calls"]))
    if len(merged) != 232 or any(r is None for r in merged) or sum(r["calls"] for r in merged) != 3622:
        raise ValueError("Pilot is incomplete")
    digest = write_frozen("predictions.jsonl", as_jsonl(merged))
    seal = dict(questions=len(merged), pairs=sum(len(r["deleted"]) for r in merged), calls=sum(r["calls"] for r in merged),
                repeats=sum(r["repeat"] is not None for r in merged), predictions_sha256=digest,
                source="lab151", runner_sha256=file_hash(runner), inputs_sha256=preparation["inputs_sha256"],
                labels_sha256=preparation["labels_sha256"], sample_sha256=FIXTURE_SHA, shards=summaries)
    write_frozen("completed.json", (json.dumps(seal, indent=2) + "\n").encode())
    print(json.dumps(seal))


if __name__ == "__main__":
    main()
