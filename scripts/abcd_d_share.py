"""Optional D launcher exposing immutable state+instruction snapshots for A.

This wrapper leaves D scoring code and per-menu timings unchanged. Snapshots
are private to the running user. Account separately for snapshot write time.
"""
import os
from pathlib import Path
import time
from types import SimpleNamespace

import abcd_d_cached as run


if __name__ == "__main__":
    args = run.parse()
    path = args.directory.resolve()
    store = path/"shared"
    store.mkdir(mode=0o700, exist_ok=True)
    assert store.stat().st_uid == os.getuid() and not store.stat().st_mode & 0o077
    file = path/f"cpu{args.index:02}.jsonl"
    summary = path/f"sharing{args.index:02}.json"
    if not summary.exists():
        run.write_json(summary, dict(script=run.digest(Path(__file__)), before=run.digest(file),
                                    no_snapshot=[r["qid"] for r in run.read_jsonl(file)]))
    original = run.cached

    def snapshot(row, tok, model, tree):
        import torch
        other = path.parent/"A/shared"/(row["qid"]+".pt")
        if other.is_file():
            assert other.stat().st_uid == os.getuid() and not other.is_symlink()
            t = time.perf_counter()
            data = torch.load(other, map_location="cpu", weights_only=False)
            read_time = time.perf_counter()-t
            assert data["qid"] == row["qid"] and data["cache"].get_seq_length() == len(data["ids"])
            native_forward = model.lm.forward
            def reuse(*a, **kw):
                if kw.get("past_key_values") is None:
                    assert kw["input_ids"][0].tolist() == data["ids"]
                    return SimpleNamespace(past_key_values=data["cache"])
                return native_forward(*a, **kw)
            model.lm.forward = reuse
            try:
                result = original(row,tok,model,tree)
            finally:
                model.lm.forward = native_forward
            result.update(shared_from="A", read_seconds=read_time, prefix_seconds=data["seconds"])
            return result
        record = {}
        def collect(module, kwargs, kws, out):
            if record or kws.get("past_key_values") is not None:
                return
            record.update(cache=out.past_key_values, ids=kws["input_ids"][0].tolist())
        handle = model.lm.register_forward_hook(collect,with_kwargs=True)
        try:
            result = original(row,tok,model,tree)
        finally:
            handle.remove()
        assert record["cache"].get_seq_length()==len(record["ids"])
        t = time.perf_counter()
        output = store/(row["qid"]+".pt")
        record.update(qid=row["qid"],seconds=result["prefix_seconds"])
        torch.save(record,output.with_suffix(".tmp"))
        result.update(snapshot_seconds=time.perf_counter()-t, snapshot_bytes=output.with_suffix(".tmp").stat().st_size)
        output.with_suffix(".tmp").replace(output)
        return result

    run.cached = snapshot
    run.main(args)
