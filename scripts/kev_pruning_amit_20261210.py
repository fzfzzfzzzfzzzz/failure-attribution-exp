"""Run the released Amit CI reader on frozen KEV-4B shortlists."""
import argparse
from collections import defaultdict
import csv
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import time

from kev_menu_paired_infer import setup_amit, sha
from kev_menu_paired_prepare import freeze_rows, read_rows


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/kev_pruning_20261210/amit"
PAIRED = ROOT / "results/kev_menu_paired_20261201"
SCALE = ROOT / "results/kev_scale_stability_20261203"
MODEL = "Amit-CI-4B"


def record(qid, order, logits):
    assert list(logits) == list(order)
    return dict(dataset="Who&When", qid=qid, model=MODEL, order=order, logits=list(logits.values()),
                prediction=max(order, key=logits.get))


def prepare(panels_path):
    OUT.mkdir(parents=True, exist_ok=True)
    inputs = {x["id"]: x for x in read_rows(PAIRED / "inputs.jsonl") if x["dataset"] == "Who&When"}
    for x in read_rows(SCALE / "questions.jsonl"):
        if x["dataset"] == "Who&When":
            old = inputs[x["qid"]]
            assert old["state"] == x["evidence"] and old["instruction"] == x["instruction"]
            assert list(old["menu"].items()) == [(c["id"], c["text"]) for c in x["candidates"]]
    archives = {}
    input_sha = sha(PAIRED / "inputs.jsonl")
    for path in sorted(PAIRED.glob("amit_*.jsonl")):
        manifest = json.loads(path.with_suffix(".json").read_text())
        assert sha(path) == manifest["sha256"] and manifest["identity"]["inputs_sha256"] == input_sha
        for r in read_rows(path):
            if r["dataset"] == "Who&When":
                for arm, scores in r["scores"]["amit"].items():
                    order = inputs[r["id"]]["variants"][arm]
                    key = r["id"], tuple(order)
                    pred = record(r["id"], order, scores)
                    assert archives.setdefault(key, pred) == pred
    needed = defaultdict(set)
    panels = []
    for row in read_rows(panels_path):
        assert row["model"] == "Kev-4B" and row["dataset"] == "Who&When"
        assert row["original_order"] == list(inputs[row["qid"]]["menu"])
        needed[row["qid"]].add(tuple(row["original_order"]))
        if len(row["order"]) > 1:
            needed[row["qid"]].add(tuple(row["order"]))
        panels.append(dict(row, selector_model=row["model"], model=MODEL))
    assert set(needed) == set(inputs)
    reused, requests = [], []
    for qid, orders in sorted(needed.items()):
        item = inputs[qid]
        missing = []
        for order in sorted(orders):
            if (qid, order) in archives:
                reused.append(archives[qid, order])
            else:
                missing.append(list(order))
        if missing:
            requests.append(dict(id=qid, state=item["state"], instruction=item["instruction"], menu=item["menu"],
                                 variants={str(i):o for i,o in enumerate(missing)},
                                 anchor=archives[qid, tuple(item["menu"])]))
    freeze_rows(OUT/"requests.jsonl", requests)
    freeze_rows(OUT/"archived.jsonl", reused)
    freeze_rows(OUT/"panels.jsonl", panels)
    counts = dict(selector="Kev-4B", traces=len(needed), source_panels_sha256=sha(panels_path),
                  requests_sha256=sha(OUT/"requests.jsonl"), archived_sha256=sha(OUT/"archived.jsonl"),
                  panels_sha256=sha(OUT/"panels.jsonl"), archive_inputs_sha256=input_sha,
                  archive_used=len(reused), planned_new=sum(len(x["variants"]) for x in requests))
    freeze_rows(OUT/"freeze.json", [counts])
    print(json.dumps(counts))


def run(args):
    import fcntl
    os.environ.update(CUDA_VISIBLE_DEVICES=str(args.gpu), OMP_NUM_THREADS="2", HF_HUB_OFFLINE="1",
                      TRANSFORMERS_OFFLINE="1")
    import torch
    import transformers
    torch.manual_seed(42)
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    assert sha(args.requests) == args.sha256
    assert 0 <= args.index < args.shards
    requests = sorted(read_rows(args.requests), key=lambda r: -len(r["state"]))[args.index::args.shards]
    args.out.mkdir(parents=True, exist_ok=True)
    path = args.out / f"part_{args.index:02d}.jsonl"
    manifest = path.with_suffix(".json")
    lock_path = Path.home() / "failure-attribution-exp-20261104/.cache" / f"p2_gpu{args.gpu}.lock"
    with lock_path.open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        used = subprocess.check_output(["nvidia-smi", "-i", str(args.gpu), "--query-gpu=memory.used",
                                        "--format=csv,noheader,nounits"], text=True).strip()
        assert int(used) < 700, f"GPU {args.gpu} already uses {used} MiB"
        score, model_meta = setup_amit()
        identity = dict(requests_sha256=args.sha256, runner_sha256=sha(__file__), shards=args.shards,
                        index=args.index, model=model_meta, torch=str(torch.__version__),
                        transformers=transformers.__version__, gpu=torch.cuda.get_device_name(),
                        hardware_host=socket.gethostname(), tf32=False, precision="BF16 backbone, FP32 head",
                        code={name:sha(Path(__file__).with_name(name)) for name in
                              ("kev_menu_paired_infer.py", "who_dev_menu_amit.py")})
        if manifest.exists():
            assert json.loads(manifest.read_text())["identity"] == identity
        else:
            assert not path.exists()
            manifest.write_text(json.dumps(dict(identity=identity), indent=2))
        # Verify this replica reproduces a whole-menu archived forward before mixing sources.
        anchor = requests[len(requests)//2]
        with torch.inference_mode():
            actual = score(dict(anchor, variants={"original":list(anchor["menu"])}))["amit"]["original"]
            assert record(anchor["id"], list(anchor["menu"]), actual) == anchor["anchor"]
            expected = [(r["id"], o) for r in requests for o in r["variants"].values()]
            saved = read_rows(path) if path.exists() else []
            assert [(x["qid"], x["order"]) for x in saved] == expected[:len(saved)]
            completed = {(r["qid"], tuple(r["order"])) for r in saved}
            start = time.monotonic()
            with path.open("a", encoding="utf8") as out:
                for index, row in enumerate(requests):
                    pending = {a:o for a,o in row["variants"].items() if (row["id"],tuple(o)) not in completed}
                    if not pending:
                        continue
                    scores = score(dict(row, variants=pending))["amit"]
                    for arm, order in pending.items():
                        out.write(json.dumps(record(row["id"], order, scores[arm]), allow_nan=False)+"\n")
                    out.flush()
                    if index % 10 == 0:
                        print(index+1, len(requests), round(time.monotonic()-start, 1), flush=True)
        rows_done = read_rows(path)
        assert [(r["qid"],r["order"]) for r in rows_done] == expected
        manifest.write_text(json.dumps(dict(identity=identity, rows=len(rows_done), sha256=sha(path),
                                            replay_qid=anchor["id"], replay="exact logits"), indent=2))


def prepare_precision(args):
    inputs = {r["id"]:r for r in read_rows(PAIRED / "inputs.jsonl") if r["dataset"] == "Who&When"}
    cases = defaultdict(dict)
    with args.pairs.open(encoding="utf8") as f:
        for row in csv.DictReader(f):
            if row["b"] != row["c"]:
                cases[row["qid"]][row["arm"]] = json.loads(row["order"])
    requests = []
    for qid, variants in sorted(cases.items()):
        item = inputs[qid]
        requests.append(dict(id=qid, state=item["state"], instruction=item["instruction"],
                             menu=item["menu"], variants=variants))
    freeze_rows(OUT/"precision_requests.jsonl", requests)
    print(len(requests), "traces with BF16 masking/rescoring disagreement")


def precision(args):
    import fcntl
    os.environ.update(CUDA_VISIBLE_DEVICES=str(args.gpu), OMP_NUM_THREADS="2", HF_HUB_OFFLINE="1",
                      TRANSFORMERS_OFFLINE="1")
    import torch
    from who_dev_menu_amit import SOURCE, Scorer
    sys.path.insert(0, str(SOURCE))
    torch.manual_seed(42)
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    assert sha(args.requests) == args.sha256
    records = []
    lock_path = Path.home() / "failure-attribution-exp-20261104/.cache" / f"p2_gpu{args.gpu}.lock"
    with lock_path.open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        used = subprocess.check_output(["nvidia-smi", "-i", str(args.gpu), "--query-gpu=memory.used",
                                        "--format=csv,noheader,nounits"], text=True).strip()
        assert int(used) < 700
        scorer = Scorer()
        scorer.model.backbone.float()
        torch.cuda.empty_cache()
        assert all(p.dtype == torch.float32 for p in scorer.model.parameters())
        for row in read_rows(args.requests):
            variants = {"original":list(row["menu"]), **row["variants"]}
            scores = {}
            for arm, order in variants.items():
                menu = {k: row["menu"][k] for k in order}
                scored = scorer.score(dict(sample_id=row["id"], instruction=row["instruction"],
                                           state=row["state"], menu=menu))
                scores[arm] = scored["amit"]["logits"]
            records.append(dict(qid=row["id"], logits=scores))
    freeze_rows(args.output, records)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    sub = cli.add_subparsers(dest="action", required=True)
    prep = sub.add_parser("prepare")
    prep.add_argument("--panels", type=Path, default=OUT.parent/"panels.jsonl")
    go = sub.add_parser("run")
    go.add_argument("--requests", type=Path, required=True)
    go.add_argument("--sha256", required=True)
    go.add_argument("--out", type=Path, required=True)
    go.add_argument("--gpu", type=int, required=True)
    go.add_argument("--index", type=int, default=0)
    go.add_argument("--shards", type=int, default=1)
    pp = sub.add_parser("precision-plan")
    pp.add_argument("--pairs", type=Path, default=OUT/"analysis/paired.csv")
    fp = sub.add_parser("precision")
    fp.add_argument("--requests", type=Path, required=True)
    fp.add_argument("--sha256", required=True)
    fp.add_argument("--gpu", type=int, required=True)
    fp.add_argument("--output", type=Path, required=True)
    options = cli.parse_args()
    if options.action == "prepare":
        prepare(options.panels)
    elif options.action == "precision-plan":
        prepare_precision(options)
    elif options.action == "precision":
        precision(options)
    else:
        run(options)
