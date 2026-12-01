"""Launch native shards on idle CUDA cards or verify and collect transferred shards."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

from kev_deletion_pilot_infer import BASE_REVISION, REVISION, WEIGHTS, atomic_write, check_saved, expected_calls, file_hash, read_rows


ROOT = next(parent for parent in Path(__file__).resolve().parents if (parent / "scripts/kev_deletion_pilot_infer.py").is_file())


def launch(args):
    import fcntl
    from contextlib import ExitStack

    folder = args.folder.resolve()
    source = folder / "pilot_inputs.jsonl"
    runner = ROOT / "scripts/kev_deletion_pilot_infer.py"
    if file_hash(source) != args.input_sha256 or file_hash(runner) != args.runner_sha256:
        raise ValueError("Transferred input or runner hash mismatch")
    items = read_rows(source)
    cards = subprocess.check_output(["nvidia-smi", "--query-gpu=index", "--format=csv,noheader,nounits"], text=True)
    available = [int(index) for index in cards.split()]
    for ix in args.indices if args.indices is not None else range(args.shards):
        if not 0 <= ix < args.shards:
            raise ValueError("Shard index out of range")
        output = folder / f"part_{ix}.jsonl"
        if output.exists() and len(read_rows(output)) == len(items[ix::args.shards]):
            print(f"Shard {ix} already populated", flush=True)
            continue
        with ExitStack() as stack:
            slot = stack.enter_context((folder / f"part_{ix}.process.lock").open("a"))
            try:
                fcntl.flock(slot, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                print(f"Shard {ix} already active", flush=True)
                continue
            for card in available.copy():
                lock = (ROOT / f".cache/p2_gpu{card}.lock").open("a")
                try:
                    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    lock.close()
                    available.remove(card)
                    continue
                status = subprocess.check_output(["nvidia-smi", "-i", str(card),
                    "--query-gpu=name,compute_mode,memory.used,utilization.gpu", "--format=csv,noheader,nounits"], text=True)
                name, mode, memory, busy = [value.strip() for value in status.split(",")]
                if name != "NVIDIA GeForce RTX 3090" or mode == "Prohibited" or int(memory) > 700 or int(busy) > 4:
                    lock.close()
                    available.remove(card)
                    continue
                with lock, (folder / f"part_{ix}.log").open("a") as log:
                    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(card), OMP_NUM_THREADS="3",
                               HF_HOME=str(ROOT / ".cache/huggingface"), HF_HUB_CACHE=str(ROOT / ".cache/huggingface/hub"))
                    proc = subprocess.Popen([sys.executable, "-u", str(runner), "--input", str(source),
                                "--output", str(output), "--shards", str(args.shards), "--index", str(ix)],
                                env=env, stdout=log, stderr=log, stdin=subprocess.DEVNULL,
                                start_new_session=True, pass_fds=(lock.fileno(), slot.fileno()))
                print(f"Shard {ix}: GPU {card}, PID {proc.pid}", flush=True)
                available.remove(card)
                break
            else:
                print(f"Shard {ix} pending; no idle unlocked GPU", flush=True)
                break


def collect(args):
    folder = args.folder
    inputs = read_rows(folder / "pilot_inputs.jsonl")
    inputs_hash = file_hash(folder / "pilot_inputs.jsonl")
    labels_hash = file_hash(folder / "pilot_labels.jsonl")
    sample_hash = file_hash(folder / "sample.jsonl")
    prepared = json.loads((folder / "preparation.json").read_bytes())
    assert (inputs_hash, labels_hash) == (prepared["inputs_sha256"], prepared["labels_sha256"])
    assert sample_hash == prepared["sample_sha256"]
    assert len({(r["dataset"], r["id"]) for r in inputs}) == len(inputs)
    remote = {}
    for line in (folder / "remote_sha256.txt").read_text(encoding="ascii").splitlines():
        checksum, name = line.split()
        remote[name] = checksum
    runner_sha = file_hash(ROOT / "scripts/kev_deletion_pilot_infer.py")
    kev_sha = {f"kev.{name}": file_hash(ROOT / f"vendor/kev/kev/{name}.py") for name in ("api", "model", "checkpoint")}
    merged = [None] * len(inputs)
    parts = []
    for ix in range(args.shards):
        output = folder / f"part_{ix}.jsonl"
        manifest_path = folder / f"part_{ix}.jsonl.manifest.json"
        log = folder / f"part_{ix}.log"
        for path in (output, manifest_path, log):
            if file_hash(path) != remote[path.name]:
                raise ValueError(f"Transfer hash mismatch for {path.name}")
        manifest = json.loads(manifest_path.read_bytes())
        rows = read_rows(output)
        selection = inputs[ix::args.shards]
        required = dict(input_sha256=inputs_hash, runner_sha256=runner_sha, model_revision=REVISION, base_revision=BASE_REVISION,
                        weights_sha256=WEIGHTS, kev_sha256=kev_sha, shards=args.shards, index=ix, n_items=len(selection),
                        expected_calls=sum(map(expected_calls, selection)), device="NVIDIA GeForce RTX 3090",
                        precision="BF16 backbone, FP32 pointer")
        if not all(manifest[k] == value for k, value in required.items()):
            raise ValueError(f"Wrong specification in shard {ix}")
        for offset, (row, item) in enumerate(zip(rows, selection, strict=True)):
            check_saved(row, item)
            merged[ix + offset * args.shards] = row
        parts.append(dict(index=ix, questions=len(rows), calls=manifest["expected_calls"], sha256=file_hash(output),
                          manifest_sha256=file_hash(manifest_path), log_sha256=file_hash(log)))
    assert all(merged)
    serialized = "".join(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n" for row in merged)
    result_hash = hashlib.sha256(serialized.encode()).hexdigest()
    seal = dict(questions=len(merged), pairs=sum(len(r["deleted"]) for r in merged),
                calls=sum(r["calls"] for r in merged), repeats=sum(r["repeat"] is not None for r in merged),
                predictions_sha256=result_hash, inputs_sha256=inputs_hash, labels_sha256=labels_hash,
                sample_sha256=sample_hash, runner_sha256=runner_sha, source=args.source_host, shards=parts)
    for key in ("questions", "pairs", "calls", "repeats"):
        assert seal[key] == prepared[key]
    for name, contents in (("predictions.jsonl", serialized), ("completed.json", json.dumps(seal, indent=2) + "\n")):
        path = folder / name
        if path.exists() and path.read_bytes() != contents.encode():
            raise ValueError(f"Existing verified file differs: {path}")
        if not path.exists():
            atomic_write(path, contents)
    print(json.dumps(seal))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    run = modes.add_parser("launch")
    run.add_argument("--input-sha256", required=True)
    run.add_argument("--runner-sha256", required=True)
    run.add_argument("--indices", type=int, nargs="+")
    gather = modes.add_parser("collect")
    gather.add_argument("--source-host", required=True)
    for mode in (run, gather):
        mode.add_argument("--folder", required=True, type=Path)
        mode.add_argument("--shards", required=True, type=int)
    args = parser.parse_args()
    if args.shards < 1:
        parser.error("Need at least one shard")
    (launch if args.mode == "launch" else collect)(args)
