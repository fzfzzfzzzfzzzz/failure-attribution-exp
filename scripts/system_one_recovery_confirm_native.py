"""Prospective paired native vs existing tree confirmation on the new disjoint public manifest."""
import argparse
from contextlib import ExitStack
import fcntl
import json
import os
from pathlib import Path
import sys

from system_one_recovery_native import ROOT, RUN, Reader, dump, digest, gpu_free


def main(gpu):
    cache = ROOT / ".cache/huggingface"
    os.environ.update(CUDA_VISIBLE_DEVICES=str(gpu), HF_HOME=str(cache), HF_HUB_CACHE=str(cache/"hub"),
                      HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", OMP_NUM_THREADS="2")
    sys.path[:0] = [str(ROOT/"vendor/kev"),str(ROOT/"scripts")]
    import torch
    from kev.checkpoint import LoadOptions, Checkpoint
    from kev_mcq_deletion_run import REVISION, WEIGHTS
    torch.set_num_threads(2)
    torch.manual_seed(42)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    original = json.loads((RUN/"native/metadata.json").read_text())
    assert original["source_sha256"]["system_one_recovery_native.py"] == digest(Path(__file__).with_name("system_one_recovery_native.py"))
    import kev_liu_tree, kev_liu_tree_who_run
    for module in (kev_liu_tree, kev_liu_tree_who_run):
        p = Path(module.__file__)
        assert digest(p) == original["source_sha256"][p.name]
    ckdir = cache/"hub/models--jaredpalmer--kev-4b/snapshots"/REVISION
    assert {k:digest(ckdir/k) for k in WEIGHTS} == WEIGHTS
    inputs=RUN/"confirmation.jsonl"
    items=[json.loads(l) for l in inputs.read_text().splitlines()]
    assert len({(q["dataset"], q["qid"]) for q in items}) == len(items)
    assert all(not (set(q) & {"answerKey","gold","rationale","answer"}) for q in items)
    prior={(q["dataset"],q["qid"]) for f in ("panel.jsonl","train.jsonl") for l in (RUN/f).read_text().splitlines() if (q:=json.loads(l))}
    assert not prior.intersection((q["dataset"],q["qid"]) for q in items)
    dest=RUN/"confirmation_native"
    dest.mkdir(exist_ok=True,parents=True)
    with ExitStack() as stack:
        lock=stack.enter_context((ROOT/f".cache/p2_gpu{gpu}.lock").open("a"))
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        device=gpu_free(gpu)
        tok,model=Checkpoint(str(ckdir)).load("cuda",LoadOptions(dtype=torch.bfloat16,merge=False,
                            attn="sdpa",temperature=1.,backend="torch",cuda_graphs=False,fused=False))
        reader=Reader(tok,model,stack)
        stack.enter_context(torch.inference_mode())
        q=items[0]
        menu={c["id"]:c["text"] for c in q["candidates"]}
        for m in ("E0","E6"):
            reader.measured(q,menu,m)
        out=dest/"predictions.jsonl"
        with out.open("x",encoding="utf8") as f:
            for i,q in enumerate(items):
                menu={c["id"]:c["text"] for c in q["candidates"]}
                for m in ("E0","E6"):
                    f.write(dump(reader.measured(q,menu,m))+"\n")
                f.flush()
                if i%10==0: print(i+1,len(items),flush=True)
        with (dest/"metadata.json").open("x",encoding="utf8") as f:
            f.write(dump(dict(n=len(items), outputs=2*len(items), source_sha256=digest(Path(__file__)),
                  native_sources=original["source_sha256"], cfg_as_native_sha256=digest(RUN/"native/metadata.json"),
                  weights=WEIGHTS,revision=REVISION,device=device,argv=sys.argv,panel_sha256=digest(inputs),
                  output_sha256=digest(out),prior_id_overlap=0))+"\n")


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--gpu",type=int,required=True)
    main(cli.parse_args().gpu)
