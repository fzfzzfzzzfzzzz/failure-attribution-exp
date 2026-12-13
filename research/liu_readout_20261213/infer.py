"""Run label-free paired local checks using the same KEV loader as experiment D.
Set PYTHONPATH to the directory containing abcd_d_run.py. Use a separate run directory.
"""
import argparse
import fcntl
import json
import math
import socket
import subprocess
import time
from contextlib import ExitStack
from pathlib import Path

from abcd_d_run import load_model, digest, read_jsonl


def run(a):
    path = Path("requests.jsonl")
    proto = json.loads(Path("protocol.json").read_bytes())
    assert digest(path) == proto["requests_sha256"]
    assert digest(Path(__file__)) == proto["runner_sha256"]
    rows = read_jsonl(path)
    assert len(rows) == proto["n"] and len({r["id"] for r in rows}) == len(rows)
    assert all(set(r) == {"id", "states", "state_tokens"} for r in rows)
    rows = sorted(rows, key=lambda r: -r["state_tokens"])[a.index::a.shards]
    assert rows
    start = time.perf_counter()
    print("loading", socket.gethostname(), a.gpu, len(rows), flush=True)
    tok, model, _, meta = load_model(a)
    import torch
    from kev.api import SystemOneRequest, to_record
    from kev.model import admit
    for key, v in proto["checkpoint"].items():
        assert v == meta[key], key
    print("loaded", round(time.perf_counter()-start,2), flush=True)

    def encode(row):
        items = []
        for state in row["states"]:
            req = SystemOneRequest(model="Kev",state=state,questions={"assessment":proto["question"]})
            rec, info = to_record(req)
            assert info[0]["keys"] == list(proto["question"]["criteria"])
            enc = admit(model, tok, rec, truncate=False)
            assert not enc["state_truncated"] and enc["state_tokens"] == row["state_tokens"], (row["id"],enc["state_tokens"],row["state_tokens"])
            items.append(enc)
        assert len(items) in {2,4} and len({len(e["ids"]) for e in items}) == 1
        return items

    def forward(batch):
        torch.cuda.synchronize()
        tick = time.perf_counter()
        z = torch.stack([x[0] for x in model.forward_batch(batch)]).float().cpu()
        elapsed = time.perf_counter() - tick
        assert z.shape == (len(batch),3) and z.isfinite().all()
        return z,elapsed

    outfile = Path(f"part{a.index:02}.jsonl")
    identity = dict(model=meta, index=a.index, shards=a.shards, n=len(rows),
                    protocol=digest(Path("protocol.json")),runner=digest(Path(__file__)))
    header = outfile.with_suffix(".json")
    if header.exists():
        assert json.loads(header.read_bytes())["identity"] == identity
    else:
        assert not outfile.exists()
        header.write_text(json.dumps(dict(identity=identity),indent=2))
    old = read_jsonl(outfile) if outfile.exists() else []
    assert [r["id"] for r in old] == [r["id"] for r in rows[:len(old)]]
    with torch.inference_mode(), outfile.open("a",encoding="utf-8",newline="\n") as stream:
        # Same shape for all arms of a comparison. Compare with a serial pass and a reversed batch.
        sample = encode(rows[0])
        z,_ = forward(sample)
        serial = torch.stack([forward([e])[0][0] for e in sample])
        rev,_ = forward(sample[::-1])
        check = dict(serial_max_delta=(z-serial).abs().max().item(),
                     reverse_max_delta=(z-rev.flip(0)).abs().max().item(),id=rows[0]["id"])
        print("warmup",check, flush=True)
        for i,row in enumerate(rows[len(old):],len(old)):
            batch = encode(row)
            z,elapsed = forward(batch)
            obj = dict(id=row["id"],logits=z.tolist(),seconds=elapsed,
                       tokens=len(batch[0]["ids"]),state_tokens=row["state_tokens"])
            print(json.dumps(obj,allow_nan=False),file=stream,flush=True)
            if i%25==0 or i+1==len(rows):
                print(i+1,len(rows),round(elapsed,3),round(time.perf_counter()-start,2),flush=True)
    header.write_text(json.dumps(dict(identity=identity, parity=check, sha256=digest(outfile),
                        n=len(rows),peak_mib=torch.cuda.max_memory_allocated()/2**20,
                        wall_seconds=time.perf_counter()-start),indent=2))
    print("complete",len(rows),flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--root",type=Path,required=True)
    p.add_argument("--gpu",type=int,required=True)
    p.add_argument("--shards",type=int,default=2)
    p.add_argument("--index",type=int,required=True)
    p.set_defaults(cpu=False,threads=2)
    a=p.parse_args()
    assert 0<=a.index<a.shards
    with ExitStack() as stack:
        for filename in (Path(f"part{a.index:02}.lock"), a.root/f".cache/p2_gpu{a.gpu}.lock"):
            f=stack.enter_context(filename.open("a"))
            fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        assert not subprocess.check_output(["nvidia-smi","-i",str(a.gpu),
                   "--query-compute-apps=pid","--format=csv,noheader"],text=True).strip()
        run(a)
