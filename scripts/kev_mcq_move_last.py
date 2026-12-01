"""Compare deletion to moving exactly that option to the end, with all options and original labels intact."""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
import json
import os
from pathlib import Path
import socket
import subprocess
import sys

from kev_mcq_deletion_run import REVISION, WEIGHTS, Scorer, digest, read_jsonl, state_text

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/kev_mcq_deletion"
DATA = ROOT / "data/processed/kev_mcq_deletion/validation_sample.jsonl"


def wins(scores):
    top = max(scores.values())
    return [k for k, val in scores.items() if val == top]


def run_shard(gpu, count, shard_index):
    import fcntl
    cache = ROOT / ".cache/huggingface"
    os.environ.update(CUDA_VISIBLE_DEVICES=str(gpu), HF_HOME=str(cache), HF_HUB_CACHE=str(cache / "hub"),
                      TRANSFORMERS_OFFLINE="1", HF_HUB_OFFLINE="1", OMP_NUM_THREADS="3", KEV_DTYPE="bf16",
                      KEV_BACKEND="torch", KEV_FUSED="0", KEV_MERGE="0", KEV_CUDA_GRAPHS="0",
                      KEV_TEMPERATURE="1.0", KEV_PREFIX_CACHE="0", KEV_DATE_FACTS="0", KEV_MAX_BATCH="1")
    sys.path.insert(0, str(ROOT / "vendor/kev"))
    path = OUT / f"move_{shard_index:02}.jsonl"
    with ExitStack() as stack:
        lock = stack.enter_context((ROOT / f".cache/p2_gpu{gpu}.lock").open("a"))
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        memory = int(subprocess.check_output(["nvidia-smi", "-i", str(gpu), "--query-gpu=memory.used",
                                              "--format=csv,noheader,nounits"], text=True).strip())
        if memory > 700:
            raise RuntimeError(f"GPU {gpu} already has {memory} MiB in use")
        import torch
        from kev.checkpoint import Checkpoint, LoadOptions
        torch.manual_seed(42)
        torch.set_num_threads(3)
        ckdir = cache / "hub/models--jaredpalmer--kev-4b/snapshots" / REVISION
        assert all(digest(ckdir / name) == value for name, value in WEIGHTS.items())
        tok, model = Checkpoint(str(ckdir)).load("cuda", LoadOptions.from_env())
        assert model.hybrid and not model.option_isolation and model.head.temperature == 1 and not model.training
        runner = Scorer(tok, model, stack)
        pending = path.with_suffix(".pending")
        with pending.open("w", encoding="utf-8") as out:
            for case in read_jsonl(DATA)[shard_index::count]:
                menu = {c["label"]: c["text"] for c in case["choices"]}
                state = state_text(case, "stem_only")
                anchor = runner.evaluate(state, menu)[0]
                movement = {}
                for label in list(menu)[:-1]:
                    reordered = {k:v for k,v in menu.items() if k != label}
                    reordered[label] = menu[label]
                    raw = runner.evaluate(state, reordered)[0]
                    assert raw["input_tokens"] == anchor["input_tokens"]
                    movement[label] = raw
                row = dict(dataset=case["dataset"], id=case["id"], gold=case["answerKey"],
                           anchor=anchor, moved=movement)
                out.write(json.dumps(row, ensure_ascii=False) + "\n")
        pending.replace(path)
        metadata = dict(model_revision=REVISION, weights_sha256=WEIGHTS, device=torch.cuda.get_device_name(),
                        host=socket.gethostname(), torch=torch.__version__, data_sha256=digest(DATA),
                        source_sha256=digest(Path(__file__)), scorer_sha256=digest(ROOT / "scripts/kev_mcq_deletion_run.py"),
                        output_sha256=digest(path), shard=shard_index, shards=count)
        path.with_suffix(".json").write_text(json.dumps(metadata), encoding="utf-8")


def summarize(rows):
    counts = Counter()
    for source, primary in rows:
        counts["n_all"] += 1
        natural = source["anchor"]["logits"]
        assert source["gold"] == primary["answerKey"] and list(natural) == primary["labels"]
        for key, value in natural.items():
            assert abs(value - primary["full"]["logits"][key]) <= 1e-5
        assert set(source["moved"]) == set(primary["labels"][:-1])
        gold = source["gold"]
        if wins(natural) != [gold]:
            continue
        counts["initial_correct"] += 1
        seen = set()
        for label, moved in source["moved"].items():
            if label == gold:
                continue
            assert list(moved["logits"]) == [k for k in natural if k != label] + [label]
            d = wins(primary["deleted"][label]["logits"])
            m = wins(moved["logits"])
            counts["eligible"] += 1
            if len(m) > 1 or len(d) > 1:
                counts["tied"] += 1
                continue
            wrong_move, wrong_delete = m[0] != gold, d[0] != gold
            counts[f"delete_{int(wrong_delete)}_move_{int(wrong_move)}"] += 1
            if wrong_move:
                seen.add("move")
                counts["move_picked_moved"] += m[0] == label
                counts["move_picked_other_wrong"] += m[0] != label
            if wrong_delete:
                seen.add("delete")
            if wrong_delete and wrong_move:
                seen.add("both_same_intervention")
                counts["both_same_wrong"] += d == m
                counts["both_move_picked_moved"] += m[0] == label
                counts["both_different_surviving_wrong"] += d != m and m[0] != label
                if d == m:
                    seen.add("same_wrong")
        for tag in seen:
            counts["questions_" + tag] += 1
        counts[f"questions_delete_{int('delete' in seen)}_move_{int('move' in seen)}"] += 1
    return dict(counts)


def collect(shards):
    primary = {(r["dataset"],r["id"]):r for r in read_jsonl(OUT / "predictions.jsonl") if r["arm"] == "stem_only"}
    full = []
    provenance = []
    for ix in range(shards):
        path = OUT / f"move_{ix:02}.jsonl"
        meta = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
        assert meta["output_sha256"] == digest(path) and meta["data_sha256"] == digest(DATA)
        assert meta["source_sha256"] == digest(Path(__file__)) and meta["model_revision"] == REVISION
        provenance.append(meta)
        full.extend(read_jsonl(path))
    qids = [(q["dataset"],q["id"]) for q in full]
    assert len(set(qids)) == len(qids) == len(primary) and set(qids) == primary.keys()
    groups = defaultdict(list)
    ordered = sorted(full, key=lambda q:(q["dataset"], q["id"]))
    for q in ordered:
        pair = (q, primary[q["dataset"],q["id"]])
        groups[q["dataset"]].append(pair)
        groups["all"].append(pair)
    out = OUT / "move_last.jsonl"
    with out.open("w", encoding="utf-8") as sink:
        for q in ordered:
            sink.write(json.dumps(q, ensure_ascii=False) + "\n")
    result = {name:summarize(pairs) for name,pairs in groups.items()}
    (OUT / "move_last_summary.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    manifest = dict(shards=provenance, outputs_sha256=digest(out), reference_sha256=digest(OUT/"predictions.jsonl"),
                    n_calls=sum(1+len(q["moved"]) for q in full))
    (OUT / "move_last_metadata.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result["all"], indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("shard", "all", "collect"))
    parser.add_argument("--shards", type=int, default=8)
    parser.add_argument("--gpu", type=int, default=0)
    args = parser.parse_args()
    if args.action == "all":
        def launch(ix):
            log = OUT / f"move_{ix:02}.log"
            with log.open("w", encoding="utf-8") as sink:
                subprocess.run([sys.executable, __file__, "shard", "--gpu", str(ix), "--shards", str(args.shards)],
                               check=True, stdout=sink, stderr=subprocess.STDOUT)
        with ThreadPoolExecutor(max_workers=args.shards) as pool:
            list(pool.map(launch, range(args.shards)))
        collect(args.shards)
    elif args.action == "shard":
        run_shard(args.gpu, args.shards, args.gpu)
    else:
        collect(args.shards)
