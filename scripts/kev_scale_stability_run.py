"""Run, resume and merge native Kev predictions on frozen labeled-menu permutations."""
import argparse
from collections import defaultdict
from contextlib import ExitStack
import hashlib
import json
import math
import os
from pathlib import Path
import socket
import sys
import time

from system_one_d46_run import sha


REVISIONS = {"4B": "6cfce5c2fa4b4bd64026336ab649c5ca78857d52",
             "9B": "b5d8c18e44c60888d138b65cb6507ff0a5a448a0",
             "27B": "01b81998019be550f0ae858727df49bac9511195"}
BASE_REVISIONS = {"4B": "1001bb4d826a52d1f399e183466143f4da7b741b",
                  "9B": "68c46c4b3498877f3ef123c856ecfde50c39f404",
                  "27B": "1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0"}


def dump(obj):
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


def records(path):
    return [json.loads(line) for line in path.read_bytes().splitlines()]


def write_json(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(dump(obj) + "\n", encoding="utf8")
    tmp.replace(path)


def qkey(q):
    return q["dataset"], q["qid"]


def rkey(r):
    return *qkey(r), tuple(r["order"])


def rank(tag, q):
    return hashlib.sha256(dump([tag, *qkey(q)]).encode()).digest()


def orders(q):
    return list(dict.fromkeys(tuple(v["order"]) for v in q["views"]))


def timed_orders(q):
    first = {}
    for v in sorted(q["views"], key=lambda v: v["index"]):
        first.setdefault(v["arm"], tuple(v["order"]))
    return list(dict.fromkeys(first.values()))


def selected_timing(qs):
    groups = defaultdict(list)
    for q in qs:
        groups[q["dataset"], q["wave"]].append(q)
    return {qkey(q) for group in groups.values() for q in sorted(group, key=lambda q: rank("timing", q))[:4]}


def shards(qs, count):
    groups = defaultdict(list)
    result = [[] for _ in range(count)]
    for q in qs:
        groups[q["dataset"]].append(q)
    for dataset in sorted(groups):
        for i, q in enumerate(sorted(groups[dataset], key=lambda q: rank("worker", q))):
            result[i % count].append(q)
    return result


def dataset(args):
    if sha(args.questions) != args.sha256:
        raise ValueError("Question bytes differ from the pinned manifest")
    qs = records(args.questions)
    if len({qkey(q) for q in qs}) != len(qs) or not qs:
        raise ValueError("Expected unique nonempty panel")
    for q in qs:
        if set(q) & {"gold", "answer", "gold_id", "gold_ids", "label", "answerKey", "rationale"}:
            raise ValueError("Private field in input")
        ids = [c["id"] for c in q["candidates"]]
        if len(set(ids)) != len(ids) or not q["views"]:
            raise ValueError("Malformed original menu")
        for order in orders(q):
            if len(set(order)) != len(order) or not set(order) <= set(ids) or len(order) < 2:
                raise ValueError("Invalid requested menu")
    return qs


def encode(q, order, tok, model):
    from kev.api import SystemOneRequest, to_record
    from kev.model import admit
    choices = {c["id"]:c["text"] for c in q["candidates"]}
    criteria = {i:choices[i] for i in order}
    req = SystemOneRequest(model="Kev", state=q["evidence"], questions={q["question_id"]: {
        "type":"choice", "instructions":q["instruction"], "criteria":criteria}})
    record, meta = to_record(req)
    enc = admit(model, tok, record, truncate=False)
    if meta[0]["keys"] != list(order) or meta[0]["id"] != q["question_id"] or enc["state_truncated"]:
        raise ValueError("Native admission mismatch")
    return enc


def logits(model, encs):
    output = model.forward_batch(encs)
    if len(output) != len(encs) or any(len(row) != 1 for row in output):
        raise ValueError("Unexpected native readout")
    return [row[0].float().tolist() for row in output]


def row(args, q, order, enc, values, batch):
    if len(values) != len(order) or not all(map(math.isfinite, values)):
        raise ValueError("Invalid candidate logits")
    return dict(model="Kev-"+args.size, dataset=q["dataset"], qid=q["qid"], order=list(order),
                prediction=order[values.index(max(values))], logits=values, tokens=len(enc["ids"]),
                input_ids_sha256=hashlib.sha256(json.dumps(enc["ids"],separators=(",",":")).encode()).hexdigest(),
                physical_batch=batch)


def chunks(items, anchor):
    pack = []
    for order, enc in items:
        if len(enc["ids"]) > 512 or anchor:
            if pack:
                yield pack
                pack = []
            yield [(order,enc)]
        else:
            pack.append((order,enc))
            if len(pack) == 4:
                yield pack
                pack = []
    if pack:
        yield pack


def recover(path, allowed):
    seen = set()
    if path.exists():
        # Only a torn terminal write may be removed on recovery.
        with path.open("rb+") as f:
            offset = 0
            for line in f:
                if not line.endswith(b"\n"):
                    f.truncate(offset)
                    break
                key = rkey(json.loads(line))
                if key in seen or key not in allowed:
                    raise ValueError("Foreign or duplicate request in " + str(path))
                seen.add(key)
                offset += len(line)
    return seen


def release(args, stack):
    import fcntl
    from importlib.metadata import version
    import torch
    from kev.checkpoint import Checkpoint, LoadOptions
    physical = args.gpus.split(",")
    from system_one_d46_27b import acquire_gpus, sharded_placement
    acquire_gpus(physical, stack)
    gpu_ids = []
    import subprocess
    for gpu in physical:
        gpu_ids.append(subprocess.check_output(["nvidia-smi","-i",gpu,"--query-gpu=name,uuid,driver_version",
                                                "--format=csv,noheader"],text=True).strip())
    torch.set_num_threads(2)
    torch.manual_seed(42)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    opts = LoadOptions(dtype=torch.bfloat16, merge=False, attn="sdpa", temperature=1., backend="torch",
                       cuda_graphs=False, fused=False)
    base_digest = None
    if args.size == "27B":
        from system_one_d46_27b import verify, BASE, BASE_REVISION
        root = args.d46_27b_dir.resolve()
        base = root / "base"
        ckdir = root / "v1"
        names = sorted(set(json.loads((base/"model.safetensors.index.json").read_bytes())["weight_map"].values()))
        names += ["config.json","model.safetensors.index.json","tokenizer_config.json","tokenizer.json",
                  "merges.txt","vocab.json","chat_template.jinja"]
        if len(names) != 25:
            raise ValueError("Incomplete 27B base shard manifest")
        base_digest = verify(base,root/"base-release.json",BASE,BASE_REVISION,names)
        snap = args.hf / "hub" / "models--Qwen--Qwen3.8-27B" / "snapshots" / BASE_REVISION
        snap.mkdir(parents=True,exist_ok=True)
        for name in names:
            p, target = snap/name, base/name
            try:
                p.symlink_to(target)
            except FileExistsError:
                pass
            if p.resolve(strict=True) != target.resolve(strict=True):
                raise ValueError("Mismatched base snapshot")
        verify(ckdir,ckdir/"release.json","jaredpalmer/kev-27b",REVISIONS["27B"],
               ["head.pt","adapter_config.json","adapter_model.safetensors"])
    else:
        if len(physical) != 1:
            raise ValueError("Use a single GPU for 4B and 9B")
        ckdir = (args.hf/"hub"/("models--jaredpalmer--kev-"+args.size.lower())/"snapshots"/REVISIONS[args.size])
    ck = Checkpoint(str(ckdir))
    if ck.full or ck.meta.base_revision != BASE_REVISIONS[args.size]:
        raise ValueError("Incorrect checkpoint release")
    tok, model = ck.load("cpu" if args.size == "27B" else "cuda",opts)
    model.eval().requires_grad_(False)
    placement, parity = None, None
    if args.size == "27B":
        placement, parity = sharded_placement(model,tok,len(physical))
    if model.dtype != "bfloat16" or not hasattr(model.lm,"peft_config") or model.head.temperature != 1:
        raise ValueError("Expected unmerged BF16 native Kev")
    info = dict(model="Kev-"+args.size, revision=REVISIONS[args.size], base=ck.meta.base,
                base_revision=ck.meta.base_revision, release_files={n:sha(ckdir/n) for n in
                    ("head.pt","adapter_model.safetensors","adapter_config.json")}, base_digests=base_digest,
                host=socket.gethostname(), gpus=gpu_ids, physical_gpus=physical, placement=placement,
                parity=parity, torch=torch.__version__, cuda=torch.version.cuda, transformers=version("transformers"),
                peft=version("peft"), precision=model.dtype, head_dtype=str(next(model.head.parameters()).dtype),
                temperature=1., merged=False, attention="sdpa", cuda_graphs=False, fused=False,
                native_sources={name:sha(sys.modules[name].__file__) for name in ("kev.checkpoint","kev.model")})
    def sync():
        for device in range(len(physical)):
            torch.cuda.synchronize(device)
    return tok, model, info, sync


def run_part(args, qs, timed, folder, info, tok, model, sync):
    import fcntl
    import torch
    folder.mkdir(parents=True,exist_ok=True)
    with (folder/"worker.lock").open("a") as lock, torch.inference_mode():
        fcntl.flock(lock, fcntl.LOCK_EX|fcntl.LOCK_NB)
        setup = dict(identity=info, questions_sha256=args.sha256, runner_sha256=sha(__file__),
                     shard=folder.name, anchor=args.anchor, sampled_timing="First view per arm on <=4 questions per dataset/wave, deduplicated by order",
                     num_questions=len(qs), singleton_above_tokens=512, max_batch=1 if args.anchor else 4)
        if (folder/"setup.json").exists():
            if json.loads((folder/"setup.json").read_bytes()) != setup:
                raise ValueError("Changed worker identity on resume")
        else:
            write_json(folder/"setup.json",setup)
        needed = {(*qkey(q),o) for q in qs for o in orders(q)}
        needed_timings = {(*qkey(q),o) for q in qs if qkey(q) in timed for o in timed_orders(q)}
        predpath, timepath = folder/"predictions.jsonl", folder/"timings.jsonl"
        done, measured = recover(predpath, needed), recover(timepath, needed_timings)
        if (folder/"complete.json").exists():
            stored = json.loads((folder/"complete.json").read_bytes())
            if done != needed or measured != needed_timings or stored["predictions_sha256"] != sha(predpath) or stored["timings_sha256"] != sha(timepath):
                raise ValueError("Incomplete completed shard")
            return
        if qs:
            by_len = sorted(qs,key=lambda q:len(q["evidence"]))
            for q in (by_len[0],by_len[-1]):
                logits(model,[encode(q,orders(q)[0],tok,model)])
            sync()
        with predpath.open("a",encoding="utf8") as pf, timepath.open("a",encoding="utf8") as tf:
            for i,q in enumerate(qs,1):
                # Build batches from the full fixed plan even when a partial job resumes.
                all_orders = orders(q)
                if any((*qkey(q),o) not in done for o in all_orders):
                    encoded = [(o,encode(q,o,tok,model)) for o in all_orders]
                    for batch in chunks(encoded,args.anchor):
                        if all((*qkey(q),o) in done for o,_ in batch):
                            continue
                        scores = logits(model,[e for _,e in batch])
                        for (o,e),z in zip(batch,scores,strict=True):
                            k = (*qkey(q),o)
                            if k not in done:
                                pf.write(dump(row(args,q,o,e,z,len(batch)))+"\n")
                                done.add(k)
                        pf.flush()
                if qkey(q) in timed:
                    for o in timed_orders(q):
                        k = (*qkey(q),o)
                        if k in measured:
                            continue
                        sync()
                        start = time.perf_counter()
                        e = encode(q,o,tok,model)
                        z, = logits(model,[e])
                        winner = o[z.index(max(z))]
                        sync()
                        seconds = time.perf_counter()-start
                        timing = row(args,q,o,e,z,1)
                        timing.update(seconds=seconds, warm=True, prediction=winner)
                        tf.write(dump(timing)+"\n")
                        tf.flush()
                        measured.add(k)
                if i % 10 == 0:
                    print(folder.name, i, "/",len(qs), "questions;",len(done),"menus",flush=True)
        if done != needed or measured != needed_timings:
            raise ValueError("Incomplete panel")
        write_json(folder/"complete.json",dict(questions_sha256=args.sha256, menus=len(done), timings=len(measured),
                   predictions_sha256=sha(predpath), timings_sha256=sha(timepath)))


def part_name(i, n):
    return f"shard{i:03d}-of-{n:03d}"


def merge(args, qs):
    timed = selected_timing(qs)
    groups = shards(qs,args.shards)
    all_rows, all_timing, setups, identities = [], [], [], set()
    for i, subset in enumerate(groups):
        folder = args.out/part_name(i,args.shards)
        setup = json.loads((folder/"setup.json").read_bytes())
        complete = json.loads((folder/"complete.json").read_bytes())
        identity = setup["identity"]
        identities.add((identity["model"],identity["revision"],identity["base_revision"],setup["runner_sha256"],setup["anchor"]))
        if complete["questions_sha256"] != args.sha256 or setup["questions_sha256"] != args.sha256:
            raise ValueError("Source changed")
        for fn, plan, target in [("predictions",{(*qkey(q),o) for q in subset for o in orders(q)},all_rows),
                                 ("timings",{(*qkey(q),o) for q in subset if qkey(q) in timed for o in timed_orders(q)},all_timing)]:
            path=folder/(fn+".jsonl")
            rs=records(path)
            if sha(path)!=complete[fn+"_sha256"] or len(rs)!=len(plan) or {rkey(r) for r in rs}!=plan:
                raise ValueError("Incomplete or changed "+str(path))
            if any(r["model"] != identity["model"] for r in rs):
                raise ValueError("Wrong model")
            target.extend(rs)
        setups.append(setup)
    if len(identities)!=1:
        raise ValueError("Incompatible shards")
    for name, rows in [("predictions",all_rows),("timings",all_timing)]:
        dest=args.out/(name+".jsonl")
        tmp=dest.with_suffix(".tmp")
        with tmp.open("w",encoding="utf8",newline="\n") as f:
            for r in sorted(rows,key=rkey):
                f.write(dump(r)+"\n")
        tmp.replace(dest)
    write_json(args.out/"setup.json",dict(model=setups[0]["identity"]["model"],questions_sha256=args.sha256,
               runner_sha256=setups[0]["runner_sha256"],shards=setups))
    write_json(args.out/"complete.json",dict(questions=len(qs),menus=len(all_rows),timings=len(all_timing),
               rows=len(all_rows),questions_sha256=args.sha256, predictions_sha256=sha(args.out/"predictions.jsonl"),
               timings_sha256=sha(args.out/"timings.jsonl")))
    print("merged",len(all_rows),len(all_timing),flush=True)


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("mode",choices=["run","merge"],nargs="?",default="run")
    for key in ("questions","out"):
        cli.add_argument("--"+key,type=Path,required=True)
    cli.add_argument("--sha256",required=True)
    cli.add_argument("--shards",type=int,default=1)
    cli.add_argument("--shard",default="0")
    cli.add_argument("--size",choices=list(REVISIONS))
    cli.add_argument("--gpus")
    cli.add_argument("--hf",type=Path)
    cli.add_argument("--d46-27b-dir",type=Path)
    cli.add_argument("--anchor",action="store_true")
    cli.add_argument("--gate",type=Path)
    args=cli.parse_args()
    qs=dataset(args)
    if args.mode=="merge":
        merge(args,qs)
        return
    if not args.gpus or not args.size or not args.hf:
        cli.error("Use --size --gpus --hf for run mode")
    args.hf=args.hf.resolve()
    os.environ.update(CUDA_VISIBLE_DEVICES=args.gpus,HF_HOME=str(args.hf),HF_HUB_CACHE=str(args.hf/"hub"),
                      HF_HUB_OFFLINE="1",TRANSFORMERS_OFFLINE="1",OMP_NUM_THREADS="2")
    part_ids=[int(s) for s in args.shard.split(",")]
    if len(set(part_ids))!=len(part_ids) or not all(0<=i<args.shards for i in part_ids):
        raise ValueError("Invalid logical shard IDs")
    with ExitStack() as stack:
        tok,model,info,sync = release(args,stack)
        print(args.size,"loaded",args.gpus,flush=True)
        if args.gate:
            while not args.gate.is_file():
                time.sleep(3)
            if args.gate.read_text().strip()!=args.sha256:
                raise ValueError("Gate differs from the frozen panel")
        groups=shards(qs,args.shards)
        timed=selected_timing(qs)
        for i in part_ids:
            run_part(args,groups[i],timed,args.out/part_name(i,args.shards),info,tok,model,sync)


if __name__=="__main__":
    main()
