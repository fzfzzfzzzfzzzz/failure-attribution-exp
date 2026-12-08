"""Freeze blind probe designs and collect ordered menu logits on one GPU per worker."""
import argparse
from collections import Counter
from contextlib import nullcontext
import hashlib
import json
import math
from pathlib import Path
import random
import socket
import time


ROOT = Path(__file__).resolve().parents[1]
DEFAULT = ROOT / "results/choice_response_20261201"
SEED = "choice-response-v1-20261201"


def digest(obj):
    raw = json.dumps(obj, ensure_ascii=False, separators=(",", ":"), sort_keys=True).encode()
    return hashlib.sha256(raw).hexdigest()


def read(path):
    return [json.loads(line) for line in path.read_text(encoding="utf8").splitlines() if line.strip()]


def frozen(path, data):
    raw = data.encode("utf8")
    if path.exists():
        if path.read_bytes() != raw:
            raise ValueError(f"Different existing freeze: {path}")
    else:
        path.write_bytes(raw)


def rotations(ids):
    return [ids[j:] + ids[:j] for j in range(len(ids))]


def probes(ids):
    """Only the ordered, opaque candidate identities enter this function."""
    ids = tuple(ids)
    n = len(ids)
    assert n >= 2 and len(set(ids)) == n
    rot = rotations(ids)
    if n <= 6:
        full = list(dict.fromkeys([ids, ids[::-1], *rot]))
        if n == 3:
            full = full[:3]
    else:
        full = [ids, ids[::-1], rot[n//2], rot[n//2][::-1]]
    base = len(full)
    deleted = []
    if 3 <= n <= 6:
        for j, omit in enumerate(ids):
            parent = full.index(rot[j]) if rot[j] in full else j % base
            deleted.append(dict(order=[i for i in full[parent] if i != omit], parent=parent))
    elif n > 6:
        # Each candidate appears exactly twice across two complementary partitions.
        ring = sorted(ids, key=lambda i: digest([SEED, "partition", i]))
        for j, offset in enumerate((0, n//4)):
            cycle = ring[offset:] + ring[:offset]
            for side, half in enumerate((cycle[:n//2], cycle[n//2:])):
                parent = 2*j + side
                deleted.append(dict(order=[i for i in full[parent] if i in half], parent=parent))
    target = base + len(deleted)
    rng = random.Random(digest([SEED, "full-only", sorted(ids)]))
    while len(full) < target:
        trial = list(ids)
        rng.shuffle(trial)
        if tuple(trial) not in full:
            full.append(tuple(trial))
    for probe in deleted:
        subset = probe["order"]
        assert 2 <= len(subset) < n
        assert subset == [i for i in full[probe["parent"]] if i in subset]
    return dict(base_full=base, full=[list(order) for order in full], deleted=deleted)


def external(ids, gold, key):
    wrong = [c for c in ids if c not in gold]
    ordered = sorted(wrong, key=lambda i: digest([SEED, "outer", key, i]))
    variants = {"reverse": list(reversed(ids))}
    if wrong and len(ids) > 2:
        drops = {"drop_first": wrong[:1], "drop_last": wrong[-1:],
                 "drop_random": ordered[:1], "drop_random_40pct": ordered[:min(len(ids)-2,max(1,round(.4*len(ids))))]}
        for condition, removed in drops.items():
            variants[condition] = [i for i in ids if i not in removed]
    return variants


def prepare(out):
    inputs = read(out/"inputs.jsonl")
    labels = {(r["dataset"], r["qid"]): set(r["gold"]) for r in read(out/"labels.jsonl")}
    plans, repeat_seen, splits = [], Counter(), {}
    for row in inputs:
        key = (row["dataset"], row["qid"])
        ids = [c["id"] for c in row["candidates"]]
        assert labels[key] and labels[key] <= set(ids)
        group = (row["dataset"], row["group"])
        assert splits.setdefault(group, row["split"]) == row["split"]
        pools = {"full": ids}
        if row["split"] == "test":
            pools.update(external(ids, labels[key], key))
        for condition, pool in pools.items():
            design = probes(pool)
            # Regenerating with arbitrary alternative assessment labels cannot affect the blind design.
            for fake in (pool[:1], pool[1:2]):
                assert probes(list(pool)) == design and set(fake) <= set(pool)
            repeat = condition == "full" and row["split"] == "train" and repeat_seen[row["dataset"]] < 3
            repeat_seen[row["dataset"]] += int(repeat)
            plans.append(dict(dataset=key[0], qid=key[1], group=row["group"], split=row["split"],
                              condition=condition, pool=pool, repeat=repeat,
                              evidence_sha256=hashlib.sha256(row["evidence"].encode()).hexdigest(), **design))
    dump = lambda obj: json.dumps(obj, ensure_ascii=False, separators=(",", ":"))
    frozen(out/"probe_manifest.jsonl", "".join(dump(r)+"\n" for r in plans))
    config = dict(seed=SEED, protocol_version=1, inputs_sha256=hashlib.sha256((out/"inputs.jsonl").read_bytes()).hexdigest(),
                  probe_sha256=hashlib.sha256((out/"probe_manifest.jsonl").read_bytes()).hexdigest(),
                  models=["native","tree","ci"], precision="BF16 backbone, FP32 head, TF32 off",
                  label_mode="stable; display sequence logged; native key retained in candidate text",
                  external="test only; reverse, first, last, hash-random 1 and round(40% of original n) wrong; min 2 kept",
                  sizes="n<=6 leave each out once; n>6 complementary near-halves twice; n=2 only original and reverse",
                  controls="1-shot, base full, matched parent masking, base full + D, equal-menu-count full-only",
                  lower_budget="nested simple ranking methods; full-only reference matched by query count, not FLOPs",
                  repeat="first three train questions per task, independent exact-input repeat",
                  failure="retry same frozen menu; stop incomplete shard and preserve completed bundles",
                  assessment="primary per dataset and model; select on validation; cluster bootstrap by source",
                  counts=dict(Counter(r["dataset"] for r in plans)))
    frozen(out/"protocol.json", json.dumps(config, indent=2, ensure_ascii=False)+"\n")
    print(config["counts"])


def collect(args):
    import fcntl
    from choice_response_models import open_model
    out = args.out
    plans = read(out/"probe_manifest.jsonl")
    inputs = {(r["dataset"], r["qid"]): r for r in read(out/"inputs.jsonl")}
    config = json.loads((out/"protocol.json").read_text(encoding="utf8"))
    for key, filename in (("inputs_sha256","inputs.jsonl"), ("probe_sha256","probe_manifest.jsonl")):
        assert hashlib.sha256((out/filename).read_bytes()).hexdigest() == config[key]
    # Same ordered menu may implement two external conditions. Keep both condition
    # identities and charge each query plan its full deployment cost in analysis.
    tasks = {}
    for plan in plans:
        if args.smoke and (plan["condition"] != "full" or not plan["repeat"]):
            continue
        k = (plan["dataset"], plan["qid"], tuple(plan["pool"]))
        if k in tasks:
            tasks[k]["aliases"].append(plan["condition"])
        else:
            tasks[k] = dict(plan, aliases=[plan["condition"]])
    ordered = sorted(tasks.values(), key=lambda t: digest([t["qid"], t["condition"]]))
    if args.smoke:
        ordered = [next(t for t in ordered if t["dataset"] == ds) for ds in sorted({t["dataset"] for t in ordered})]
    assert 0 <= args.index < args.shards
    ordered = ordered[args.index::args.shards]
    part = out/("smoke" if args.smoke else "parts")/f"{args.model}_{args.index}_{args.shards}.jsonl"
    part.parent.mkdir(parents=True, exist_ok=True)
    impl = Path(__file__).with_name("choice_response_models.py")
    identity = dict(protocol=digest(config), code=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                    adapter=hashlib.sha256(impl.read_bytes()).hexdigest(), model=args.model, shards=args.shards,
                    index=args.index, tasks=digest([[t["dataset"],t["qid"],t["aliases"]] for t in ordered]))
    def orderkey(t):
        return t["dataset"], t["qid"], t["condition"]
    with part.with_suffix(".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        import subprocess
        used = int(subprocess.check_output(["nvidia-smi","-i",str(args.gpu),"--query-gpu=memory.used",
                        "--format=csv,noheader,nounits"],text=True).strip())
        if used > 700:
            raise RuntimeError(f"GPU {args.gpu} already uses {used} MiB")
        frozen(part.with_suffix(".identity.json"), json.dumps(identity,sort_keys=True)+"\n")
        saved = read(part) if part.exists() else []
        assert list(map(orderkey,saved)) == list(map(orderkey,ordered[:len(saved)]))
        if len(saved) == len(ordered):
            return
        start = time.perf_counter()
        with open_model(args.model,gpu=args.gpu,dtype="bf16", label_mode="stable") as runner, part.open("a",encoding="utf8") as stream:
            metadata = getattr(runner, "metadata", {})
            if callable(metadata):
                metadata = metadata()
            frozen(part.with_suffix(".model.json"), json.dumps(metadata, default=str, sort_keys=True)+"\n")
            for idx, plan in enumerate(ordered[len(saved):],len(saved)+1):
                row = inputs[plan["dataset"],plan["qid"]]
                assert hashlib.sha256(row["evidence"].encode()).hexdigest() == plan["evidence_sha256"]
                text_map = {o["id"]:o["text"] for o in row["candidates"]}
                menu = {i:text_map[i] for i in plan["pool"]}
                params = dict(instruction=row["instruction"], question_id=row["question_id"])
                def score(order):
                    measured = runner.score(row["evidence"], {i:menu[i] for i in order}, **params)
                    scores = measured["logits"]
                    assert list(scores) == order and all(map(math.isfinite,scores.values()))
                    return {**measured,"order":order,"logits":list(scores.values())}
                ctx = runner.pool(row["evidence"], menu, **params) if hasattr(runner, "pool") else nullcontext()
                with ctx:
                    full = [score(order) for order in plan["full"]]
                    deleted = [dict(score(p["order"]), parent=p["parent"]) for p in plan["deleted"]]
                repeat = score(plan["pool"]) if plan["repeat"] else None
                result = dict(plan, model=args.model, full=full, deleted=deleted, repeat=repeat)
                stream.write(json.dumps(result,ensure_ascii=False, allow_nan=False)+"\n")
                stream.flush()
                if idx == 1 or idx % 20 == 0 or idx == len(ordered):
                    print(idx, len(ordered), plan["dataset"], round(time.perf_counter()-start,1), flush=True)
        part.with_suffix(".done.json").write_text(json.dumps(dict(host=socket.gethostname(), gpu=args.gpu,
            rows=len(ordered), previous=len(saved), elapsed_s=time.perf_counter()-start, sha256=hashlib.sha256(part.read_bytes()).hexdigest())))


def merge(out):
    plans = read(out/"probe_manifest.jsonl")
    expected = {(p["dataset"],p["qid"],p["condition"]):p for p in plans}
    allrows = {}
    for path in sorted((out/"parts").glob("*.jsonl")):
        done = json.loads(path.with_suffix(".done.json").read_text())
        assert hashlib.sha256(path.read_bytes()).hexdigest() == done["sha256"]
        for row in read(path):
            for condition in row["aliases"]:
                key = row["model"],row["dataset"],row["qid"],condition
                plan = expected[key[1:]]
                assert key not in allrows and row["pool"] == plan["pool"]
                assert [p["order"] for p in row["full"]] == plan["full"]
                assert [(p["order"],p["parent"]) for p in row["deleted"]] == [(p["order"],p["parent"]) for p in plan["deleted"]]
                allrows[key] = dict(row,condition=condition)
    for model in ("native","tree","ci"):
        assert {k[1:] for k in allrows if k[0]==model} == set(expected), f"Incomplete {model}"
    with (out/"responses.jsonl").open("w",encoding="utf8") as f:
        for key in sorted(allrows):
            f.write(json.dumps(allrows[key], ensure_ascii=False,allow_nan=False)+"\n")
    print("Verified",len(allrows),"bundles")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("action",choices=["prepare","collect","merge"])
    ap.add_argument("--out",type=Path,default=DEFAULT)
    ap.add_argument("--model",choices=["native","tree","ci"],default="native")
    ap.add_argument("--gpu",type=int,default=0)
    ap.add_argument("--shards",type=int,default=1)
    ap.add_argument("--index",type=int,default=0)
    ap.add_argument("--smoke",action="store_true")
    a = ap.parse_args()
    if a.action=="collect":
        collect(a)
    elif a.action=="prepare":
        prepare(a.out)
    else:
        merge(a.out)
