"""FP32 memory fallback for all heads attending to the entire context.

When a long causal attention matrix will not fit on a single card, process
one KV head and its own group of query heads at a time. Neither time nor
context is split. Validate on a shorter sequence against the stock SDPA call.
"""
import argparse
import fcntl
import os
from pathlib import Path
import subprocess
import abcd_d_precision as audit


def main(args):
    uuid = subprocess.check_output(["nvidia-smi","-i",str(args.gpu),"--query-gpu=uuid",
                                    "--format=csv,noheader"],text=True).strip()
    os.environ.update(CUDA_VISIBLE_DEVICES=uuid, OMP_NUM_THREADS="2", MKL_NUM_THREADS="2",
                      NVIDIA_TF32_OVERRIDE="0", PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True")
    import torch
    from torch.nn import functional as F
    real = F.scaled_dot_product_attention
    checks = []
    calls = {}

    def grouped(q,k,v,**kw):
        if q.shape[2]<=1 or kw["attn_mask"] is not None or not kw["is_causal"]:
            return real(q,k,v,**kw)
        assert q.shape[1]%k.shape[1]==0 and k.shape==v.shape and q.dtype==torch.float32
        assert kw["dropout_p"]==0
        n = k.shape[1]
        assert n>=2
        groups = zip(q.chunk(n,dim=1),k.chunk(n,dim=1),v.chunk(n,dim=1),strict=True)
        result = torch.cat([real(qi,ki,vi,**kw) for qi,ki,vi in groups],dim=1)
        calls[str((tuple(q.shape),tuple(k.shape)))] = 1+calls.get(str((tuple(q.shape),tuple(k.shape))),0)
        if q.shape[2]<2500 and len(checks)<12:
            gap = (result-real(q,k,v,**kw)).abs().max().item()
            assert gap<1e-5
            checks.append(gap)
        return result

    F.scaled_dot_product_attention = grouped
    audit.CASES = [audit.CASES[2],audit.CASES[1],audit.CASES[0]]
    args.precision = "fp32"
    args.index = 0
    try:
        audit.run(args)
    finally:
        F.scaled_dot_product_attention = real
        audit.write_json(Path("precision/grouping.json"),dict(calls=calls, checks=checks,
                         runner=audit.digest(Path(__file__)), key="one KV head with its query group, full context"))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,required=True)
    p.add_argument("--gpu",type=int,required=True)
    args = p.parse_args()
    with (args.root/f".cache/p2_gpu{args.gpu}.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        main(args)
