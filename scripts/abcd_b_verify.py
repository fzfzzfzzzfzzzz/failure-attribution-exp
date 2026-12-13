"""Replay the four menus of every both-single-correct/double-wrong case on one device."""
import argparse
from contextlib import ExitStack
import json
import os
from pathlib import Path

from abcd_b_run import native, check


def local(verify):
    import csv
    from abcd_b_prepare import OUT, write
    from abcd_b_score import get_data, indexed, paired, read
    panel, cache, rows, _ = get_data("cuda")
    pairs, _, _ = paired(panel, cache, rows, "cuda")
    source = {q["qid"]:q["order"] for q in panel}
    keys, cases = {}, []
    for r in pairs:
        if not r["two_hits_to_loss"]:
            continue
        qid, a, b = r["qid"], r["drop_a"], r["drop_b"]
        record = {k:r[k] for k in ("qid","gold","drop_a","drop_b","both","all_single_hit")}
        for name, drop in [("base",()),("only_a",(a,)),("only_b",(b,)),("both",(a,b))]:
            kept = tuple(i for i in source[qid] if i not in drop)
            k = ("Who&When",qid,kept)
            s = rows[k]
            z = dict(zip(kept,s["logits"],strict=True))
            record[name+"_gold_minus_new_winner"] = z[r["gold"]] - z[r["both"]]
            keys[k] = dict(dataset=k[0],qid=qid,order=kept,input_ids_sha256=s["input_ids_sha256"])
        cases.append(record)
    if not verify:
        check(cases, "No cases require post-run verification")
        write(OUT / "verify_inputs.jsonl", keys.values())
        with (OUT / "counterexamples.csv").open("w",encoding="utf8",newline="") as f:
            writer = csv.DictWriter(f,fieldnames=list(cases[0]))
            writer.writeheader()
            writer.writerows(cases)
        print(len(cases),"cases",len(keys),"unique menus")
        return
    repeated = indexed(read("verified.jsonl"))
    check(set(repeated)==set(keys), "Counterexample replay incomplete")
    fields = ["dataset","qid","model","order","prediction","input_ids_sha256","tokens","logits","physical_batch"]
    equal = sum(all(r[field] == rows[k][field] for field in fields) for k,r in repeated.items())
    largest = max(abs(x-y) for k,r in repeated.items() for x,y in zip(r["logits"],rows[k]["logits"],strict=True))
    info = dict(cases=len(cases),unique=len(keys),equal=equal,max_abs_logit=largest,
                predictions_equal=sum(r["prediction"]==rows[k]["prediction"] for k,r in repeated.items()),
                hashes={fn:native.sha(OUT/fn) for fn in ("verified.jsonl","verify_inputs.jsonl","counterexamples.csv")},
                verifier_sha256=native.sha(__file__))
    native.write_json(OUT/"verification.json",info)
    print(info)
    check(equal == len(keys), "Replay not identical")


def remote(args):
    import torch
    import fcntl
    setup = json.loads(Path("setup.json").read_bytes())
    complete = json.loads(Path("complete.json").read_bytes())
    check(setup["runner_sha256"]==native.sha(native.__file__) and
          complete["setup_sha256"]==native.sha("setup.json"), "Runner or setup changed")
    args.size = "4B"
    args.questions, args.sha256 = Path("plan.jsonl"), setup["plan_sha256"]
    check(os.environ.get("CUDA_VISIBLE_DEVICES")==args.gpus, "Expose only the assigned GPU")
    qs = {native.qkey(q):q for q in native.dataset(args)}
    with ExitStack() as stack:
        lock = stack.enter_context(Path("run.lock").open("a"))
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        tok,model,identity,sync = native.release(args,stack)
        check(setup["identity"] == identity, "Changed verification device or model")
        stack.enter_context(torch.inference_mode())
        records = []
        for r in native.records(Path("verify_inputs.jsonl")):
            q = qs[native.qkey(r)]
            o = tuple(r["order"])
            check(o in native.orders(q), "Out-of-panel replay request")
            e = native.encode(q,o,tok,model)
            z, = native.logits(model,[e])
            result = native.row(args,q,o,e,z,1)
            check(result["input_ids_sha256"]==r["input_ids_sha256"], "Token IDs changed")
            records.append(result)
        sync()
        Path("verified.jsonl").write_bytes(b"".join(native.dump(r).encode()+b"\n" for r in records))
        print("Verified",len(records),"menus")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("mode",choices=["select","run","check"])
    p.add_argument("--hf",type=Path)
    p.add_argument("--gpus")
    args = p.parse_args()
    if args.mode=="run":
        remote(args)
    else:
        local(args.mode=="check")
