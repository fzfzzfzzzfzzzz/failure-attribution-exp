"""Run E5 clue pairs only, using the same native serializer, reader and cost instrumentation."""
import argparse
from contextlib import ExitStack
import fcntl
import json
import os
import sys
from pathlib import Path

from system_one_recovery_native import ROOT, RUN, Reader, digest, dump, gpu_free


def main(args):
    cache = ROOT / ".cache/huggingface"
    os.environ.update(CUDA_VISIBLE_DEVICES=str(args.gpu), HF_HOME=str(cache), HF_HUB_CACHE=str(cache/"hub"),
                      HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", OMP_NUM_THREADS="2")
    sys.path[:0] = [str(ROOT/"vendor/kev"), str(ROOT/"scripts")]
    import torch
    from kev.checkpoint import Checkpoint, LoadOptions
    from kev_mcq_deletion_run import REVISION, WEIGHTS
    torch.set_num_threads(2)
    torch.manual_seed(42)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    args.out.mkdir(exist_ok=True, parents=True)
    ckdir = cache/"hub/models--jaredpalmer--kev-4b/snapshots"/REVISION
    assert {k: digest(ckdir/k) for k in WEIGHTS} == WEIGHTS
    public = [json.loads(line) for line in args.panel.read_text(encoding="utf8").splitlines()]
    assert public and all(not (set(q) & {"answerKey","gold","rationale","answer"}) for q in public)
    checks = {}
    with ExitStack() as stack:
        lock = stack.enter_context((ROOT/f".cache/p2_gpu{args.gpu}.lock").open("a"))
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        device = gpu_free(args.gpu)
        tok, model = Checkpoint(str(ckdir)).load("cuda", LoadOptions(dtype=torch.bfloat16, merge=False,
                              attn="sdpa", temperature=1., backend="torch", cuda_graphs=False, fused=False))
        reader = Reader(tok, model, stack)
        stack.enter_context(torch.inference_mode())
        first = public[0]
        reader.measured(first,{c["id"]:c["text"] for c in first["candidates"]},"E0")
        dest = args.out/"predictions.jsonl"
        with dest.open("x",encoding="utf8") as f:
            for q in public:
                oid, method = q["qid"].rsplit("|",1)
                assert method in ("E5_parent", "E5_wrong")
                menu = {c["id"]: c["text"] for c in q["candidates"]}
                row = dict(reader.measured(q, menu, method), qid=oid, public_variant_qid=q["qid"])
                f.write(dump(row)+"\n")
                f.flush()
                by_id = checks.setdefault((q["dataset"],oid), {})
                assert method not in by_id
                by_id[method] = row["encoded_tokens"]
        assert all(set(v) == {"E5_parent","E5_wrong"} and len(set(v.values())) == 1 for v in checks.values())
        with (args.out/"metadata.json").open("x", encoding="utf8") as f:
            f.write(dump(dict(rows=len(public), pairs=len(checks), all_encoded_lengths_matched=True, device=device,
                     input_sha256=digest(args.panel), source_sha256=digest(Path(__file__)),
                     native_reader_sha256=digest(Path(__file__).with_name("system_one_recovery_native.py")),
                     weights=WEIGHTS, revision=REVISION, output_sha256=digest(dest), argv=sys.argv))+"\n")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--gpu", type=int, required=True)
    cli.add_argument("--panel", type=Path, default=RUN/"e5_inputs.jsonl")
    cli.add_argument("--out", type=Path, default=RUN/"native_e5")
    main(cli.parse_args())
