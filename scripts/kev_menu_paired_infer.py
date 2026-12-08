"""Score the frozen three-benchmark menus on idle CUDA cards. Run from the experiment root."""
import argparse
from contextlib import ExitStack
import hashlib
import json
import math
import os
from pathlib import Path
import socket
import subprocess
import sys
import time


ROOT = Path.cwd()
OUT = ROOT / "results/kev_menu_paired_20261201"


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_json(path, value):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, indent=2) + "\n", encoding="utf8")
    tmp.replace(path)


def pack(menus, evaluate):
    scores = {}
    for labels in menus.values():
        order = tuple(labels)
        if order not in scores:
            logits = evaluate(labels)
            assert list(logits) == labels and all(map(math.isfinite, logits.values()))
            scores[order] = logits
    return {arm: scores[tuple(labels)] for arm, labels in menus.items()}


def setup_kev(stack):
    from kev.checkpoint import Checkpoint, LoadOptions
    from kev.api import SystemOneRequest, to_record
    from kev.model import SERVE_MAX_BRANCH, SERVE_MAX_STATE, encode
    from kev_deletion_pilot_infer import BASE_REVISION, REVISION, WEIGHTS, native_evaluator
    from kev_liu_tree import TreeScorer
    from kev_liu_tree_who_run import prep_tree
    import torch

    path = Path(os.environ["HF_HUB_CACHE"]) / "models--jaredpalmer--kev-4b/snapshots" / REVISION
    assert all(sha(path / k) == v for k, v in WEIGHTS.items())
    ck = Checkpoint(str(path))
    assert ck.meta.base_revision == BASE_REVISION
    tok, model = ck.load("cuda", LoadOptions.from_env())
    assert not model.training and not model.option_isolation and model.head.temperature == 1
    assert next(model.lm.parameters()).dtype == torch.bfloat16 and model.head.q.weight.dtype == torch.float32
    tree = TreeScorer(tok, model)
    native = native_evaluator(tok, model, stack)

    def score(row):
        item = dict(instructions=row["instruction"], question_id=row["question_id"], state=row["state"])
        def run_native(labels):
            menu = {k: row["menu"][k] for k in labels}
            logits, _ = native(item, menu)
            return logits
        baseline = pack(row["variants"], run_native)
        q = dict(type="choice", instructions=row["instruction"], criteria=row["menu"])
        record, metadata = to_record(SystemOneRequest(model="kev-4b", state=row["state"], questions={row["question_id"]:q}))
        enc = encode(tok, record, max_state=SERVE_MAX_STATE, max_branch=SERVE_MAX_BRANCH, strict=True, option_isolation=True)
        assert metadata[0]["keys"] == list(row["menu"]) and not enc["state_truncated"]
        prepared = prep_tree(tree, enc, list(row["menu"]))
        def run_tree(labels):
            answer, = tree.evaluate(prepared, [labels])
            return answer["logits"]
        return dict(native=baseline, tree=pack(row["variants"], run_tree))

    return score, dict(revision=REVISION, base_revision=BASE_REVISION, weights=WEIGHTS)


def setup_amit():
    from who_dev_menu_amit import CHECKPOINT, CODE, REVISION, SOURCE, Scorer
    sys.path.insert(0, str(SOURCE))
    weights = {"backbone/model.safetensors":"40b6e8c5947815a50dcb6828fd5e707d2ed08679ccbcce617c648063aed9b0ea",
               "decision_head.pt":"61614b4ccecbba4b1f633faa84e0d0818d3850ea082915c89cabb899e43db7ad"}
    assert all(sha(CHECKPOINT / k) == v for k, v in weights.items())
    impl = Scorer()
    def score(row):
        def run(labels):
            request = dict(sample_id=row["id"], state=row["state"], instruction=row["instruction"],
                           menu={k: row["menu"][k] for k in labels})
            return impl.score(request)["amit"]["logits"]
        return dict(amit=pack(row["variants"], run))
    return score, dict(revision=REVISION, official_source_revision=CODE, weights=weights,
                       official_sources={name:sha(SOURCE/name) for name in ("data.py","data_candidate_independent.py",
                           "modeling_candidate_independent_qwen.py","modeling_candidate_independent_gemma.py")})


def main(args):
    import fcntl
    assert 0 <= args.index < args.shards
    cache = ROOT / ".cache/huggingface"
    os.environ.update(CUDA_VISIBLE_DEVICES=str(args.gpu), OMP_NUM_THREADS="2", HF_HOME=str(cache),
                      HF_HUB_CACHE=str(cache/"hub"), HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
                      KEV_DTYPE="bf16", KEV_BACKEND="torch", KEV_ATTN="sdpa", KEV_FUSED="0", KEV_MERGE="0",
                      KEV_CUDA_GRAPHS="0", KEV_TEMPERATURE="1.0", KEV_PREFIX_CACHE="0", KEV_DATE_FACTS="0",
                      KEV_MAX_BATCH="1", KEV_TRUNCATE_STATES="0", KEV_LORA_SCALE="1")
    sys.path.insert(0, str(ROOT/"vendor/kev"))
    import torch
    import transformers
    torch.set_num_threads(2)
    torch.manual_seed(42)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    path = OUT / "inputs.jsonl"
    data_sha = sha(path)
    assert json.loads((OUT/"freeze.json").read_text())["inputs_sha256"] == data_sha
    rows = sorted((json.loads(s) for s in path.read_text(encoding="utf8").splitlines()),
                  key=lambda r:-len(r["state"]))[args.index::args.shards]
    part = OUT / f"{args.method}_{args.index:02d}.jsonl"
    header = part.with_suffix(".json")
    identity = dict(inputs_sha256=data_sha, runner_sha256=sha(__file__), shards=args.shards,
                    index=args.index, method=args.method, torch=str(torch.__version__),
                    transformers=transformers.__version__, dtype="bf16 backbone / fp32 head", tf32=False)
    deps = (["kev_deletion_pilot_infer.py","kev_liu_tree.py","kev_liu_tree_who_run.py","kev_mcq_deletion_run.py"]
            if args.method == "kev" else ["who_dev_menu_amit.py"])
    identity["code"] = {name:sha(Path(__file__).with_name(name)) for name in deps}
    if args.method == "kev":
        identity["vendor"] = {name:sha(ROOT/"vendor/kev/kev"/name) for name in ("api.py","model.py","checkpoint.py")}
    with ExitStack() as stack:
        for lock_path in (part.with_suffix(".lock"), ROOT / f".cache/p2_gpu{args.gpu}.lock"):
            lock = stack.enter_context(lock_path.open("a"))
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        used = subprocess.check_output(["nvidia-smi","-i",str(args.gpu),"--query-gpu=memory.used",
                                        "--format=csv,noheader,nounits"], text=True).strip()
        if int(used) > 700:
            raise RuntimeError(f"GPU {args.gpu} already uses {used} MiB")
        score, weights = setup_kev(stack) if args.method == "kev" else setup_amit()
        identity["model"] = weights
        if header.exists():
            assert json.loads(header.read_text())["identity"] == identity
        else:
            assert not part.exists()
            write_json(header, dict(identity=identity))
        saved = [json.loads(s) for s in part.read_text().splitlines()] if part.exists() else []
        assert [(s["dataset"],s["id"]) for s in saved] == [(r["dataset"],r["id"]) for r in rows[:len(saved)]]
        start = time.monotonic()
        with torch.inference_mode(), part.open("a",encoding="utf8") as stream:
            for index, row in enumerate(rows[len(saved):],len(saved)+1):
                scores = score(row)
                stream.write(json.dumps(dict(dataset=row["dataset"], id=row["id"], scores=scores), allow_nan=False)+"\n")
                stream.flush()
                if index <= 3 or index % 10 == 0:
                    print(index, len(rows), row["dataset"], row["id"], round(time.monotonic()-start,1), flush=True)
        write_json(header, dict(identity=identity, rows=len(rows), sha256=sha(part), host=socket.gethostname(),
                                gpu=torch.cuda.get_device_name(), peak_mib=torch.cuda.max_memory_allocated()/2**20))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("method", choices=["kev","amit"])
    p.add_argument("--gpu", type=int, required=True)
    p.add_argument("--index", type=int, default=0)
    p.add_argument("--shards", type=int, default=1)
    main(p.parse_args())
