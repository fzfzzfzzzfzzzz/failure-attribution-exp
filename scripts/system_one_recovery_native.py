"""Frozen KEV recovery ablations. Run from the resident KEV project root on Linux."""
import argparse
from collections import Counter
from contextlib import ExitStack
from hashlib import sha256
import importlib.metadata
import json
import os
from pathlib import Path
import random
import socket
import subprocess
import sys
import time

# Set by main before importing torch and vendored KEV.
ROOT = Path.cwd()
RUN = ROOT / "results/system_one_recovery_20261202"


def digest(p):
    return sha256(p.read_bytes()).hexdigest()


def dump(row):
    return json.dumps(row, ensure_ascii=False, allow_nan=False)


def serialize(tok, model, q, questions, isolated=False):
    from kev.api import SystemOneRequest, to_record
    from kev.model import SERVE_MAX_BRANCH, SERVE_MAX_STATE, admit, encode
    req = SystemOneRequest(model="kev-4b", state=q["evidence"], questions=questions)
    record, meta = to_record(req)
    enc = (encode(tok, record, max_state=SERVE_MAX_STATE, max_branch=SERVE_MAX_BRANCH,
                  strict=True, option_isolation=True) if isolated else admit(model, tok, record, truncate=False))
    assert not enc["state_truncated"] and [m["id"] for m in meta] == list(questions)
    return enc


def native_question(q, menu):
    return {q["question_id"]: dict(type="choice", instructions=q["instruction"], criteria=menu)}


def insert(enc, count, token):
    d, = enc["decide_idx"]
    assert enc["ids"][d:] == [enc["ids"][-1]] and max(enc["opt_idx"][0]) == d - 1
    assert enc["pos"] == list(range(len(enc["ids"]))) and not enc["option_isolation"]
    return dict(enc, ids=enc["ids"][:d] + [token] * count + enc["ids"][d:],
                seg=enc["seg"][:d] + [1] * count + enc["seg"][d:],
                opt=enc["opt"][:d] + [-1] * count + enc["opt"][d:],
                pos=list(range(len(enc["ids"]) + count)), decide_idx=[d + count])


def encoding_details(enc):
    return dict(encoded_tokens=len(enc["ids"]), ids_sha256=sha256(dump(enc["ids"]).encode()).hexdigest(),
                state_tokens=enc["state_tokens"], decide_idx=enc["decide_idx"], opt_idx=enc["opt_idx"])


class Reader:
    def __init__(self, tok, model, stack):
        from kev_liu_tree import TreeScorer
        self.tok, self.model = tok, model
        self.tree = TreeScorer(tok, model)
        self.calls = []
        self.raw = []
        def observe(mod, args, kw):
            ids = kw["input_ids"]
            self.calls.append(list(ids.shape))
        def capture(mod, args, output):
            self.raw.append(output.detach().flatten())
        stack.callback(model.lm.register_forward_pre_hook(observe, with_kwargs=True).remove)
        stack.callback(model.head.register_forward_hook(capture).remove)
        self.filler = {}
        for kind, literal in (("period", "."), ("newline", "\n")):
            ids = tok.encode(literal, add_special_tokens=False)
            assert len(ids) == 1
            self.filler[kind] = ids[0]

    def serve(self, enc):
        import torch
        self.raw.clear()
        probs, _ = self.model.probs_batch([enc], [None], [False])
        logits = [z.cpu() for z in self.raw]
        assert len(logits) == len(probs[0])
        for z, p in zip(logits, probs[0], strict=True):
            assert torch.allclose(z.softmax(-1), p, atol=1e-6, rtol=1e-6)
        return [z.tolist() for z in logits]

    def score(self, q, menu, method, change=None):
        import torch
        from kev_liu_tree_who_run import prep_tree
        extra = dict(requests=1)
        questions = native_question(q, menu)
        if method.startswith("A"):
            assert method in ("A1_separate", "A1_shared", "A2_shared")
            questions = {}
            flavors = ["direct", "support", "conflict"] if method == "A2_shared" else ["direct"]
            texts = {"direct": "Is this candidate the correct response to the task?",
                     "support": "Does the evidence support this candidate as the correct response?",
                     "conflict": "Is this candidate inconsistent with the evidence or the task requirements?"}
            for idx, (key, value) in enumerate(menu.items()):
                for field in flavors:
                    candidate_text = change if change is not None and idx == 0 else value
                    instr = f'{q["instruction"]}\nCandidate: {key}: {candidate_text}\n{texts[field]}'
                    questions[f"j{idx}_{field}"] = dict(type="choice", instructions=instr, criteria={"No": "", "Yes": ""})
            groups = [{k: v} for k, v in questions.items()] if method == "A1_separate" else [questions]
            pairs, encs = [], []
            for group in groups:
                enc = serialize(self.tok, self.model, q, group)
                pairs.extend(self.serve(enc))
                encs.append(encoding_details(enc))
            by_key = {k: dict(zip(flavors, pairs[i * len(flavors):(i + 1) * len(flavors)], strict=True))
                      for i, k in enumerate(menu)}
            scores = {}
            for k, records in by_key.items():
                scores[k] = sum((pair[1] - pair[0]) * (-1 if f == "conflict" else 1)
                                for f, pair in records.items()) / len(records)
            return scores, dict(extra, requests=len(groups), yes_no_logits=by_key, encodings=encs)
        enc = serialize(self.tok, self.model, q, questions, isolated=(method == "E6"))
        if method.startswith("B1"):
            *_, count = method.split("_")
            filler = "period" if method == "B1_0" else method.split("_")[1]
            enc = insert(enc, int(count), self.filler[filler])
            z, = self.model.forward(enc)
            logits = z.tolist()
            extra.update(extra_tokens=int(count), filler_id=self.filler[filler] if int(count) else None)
        elif method == "E6":
            prepared = prep_tree(self.tree, enc, tuple(menu))
            out, = self.tree.evaluate(prepared, [list(menu)])
            logits = [out["logits"][k] for k in menu]
            extra.update(manual_decision_passes=1, decision_token_positions=1,
                         decision_linear_branch_updates=len(menu))
        else:
            logits, = self.serve(enc)
        return dict(zip(menu, logits, strict=True)), dict(extra, **encoding_details(enc))

    def measured(self, q, menu, method, change=None):
        import torch
        self.calls.clear()
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        start = time.perf_counter()
        logits, details = self.score(q, menu, method, change)
        assert len(logits) == len(menu)
        vals = torch.tensor(list(logits.values()), dtype=torch.float64)
        assert vals.isfinite().all()
        probs = dict(zip(logits, vals.softmax(0).tolist(), strict=True))
        prediction = max(logits, key=logits.get)
        torch.cuda.synchronize()
        seconds = time.perf_counter() - start
        extra = details.get("manual_decision_passes", 0)
        return dict(dataset=q["dataset"], qid=q["qid"], split=q["split"], method=method, order=list(menu),
                    prediction=prediction, logits=logits, probabilities=probs, seconds=seconds,
                    forwards=len(self.calls), serial_steps=len(self.calls) + extra, forward_shapes=list(self.calls),
                    input_tokens=sum(b * n for b, n in self.calls) + extra,
                    input_tokens_definition="padded backbone input elements plus one logical tree decision where applicable",
                    output_tokens=0, peak_memory_mib=torch.cuda.max_memory_allocated() / 2**20,
                    **details)


def menus(q):
    full = {r["id"]: r["text"] for r in q["candidates"]}
    assert len(full) == len(q["candidates"])
    for m in ["E0", "B1_0", "E6", "A1_shared", "A1_separate", "A2_shared"]:
        yield m, full
    for n in (1, 4, 16):
        for filler in ("newline", "period"):
            yield f"B1_{filler}_{n}", full
    keys = list(full)
    yield "E0_reverse", {k: full[k] for k in reversed(keys)}
    rng = random.Random("recovery-v1|" + q["dataset"] + "|" + q["qid"])
    if len(keys) >= 3:
        shuffled = list(keys)
        while shuffled == keys or shuffled == keys[::-1]:
            rng.shuffle(shuffled)
        yield "E0_shuffle", {k: full[k] for k in shuffled}
    # Blindly schedule every removal, so the scorer can later restrict to omitted distractors.
    for k in keys:
        yield "E0_drop_" + k, {j: full[j] for j in keys if j != k}


def gpu_free(gpu):
    ident = subprocess.check_output(["nvidia-smi", "-i", str(gpu), "--query-gpu=uuid,memory.free",
                                     "--format=csv,noheader,nounits"], text=True).strip()
    uuid, free = ident.split(", ")
    apps = subprocess.check_output(["nvidia-smi", "--query-compute-apps=gpu_uuid", "--format=csv,noheader"],
                                   text=True).splitlines()
    if uuid in apps or int(free) < 20000:
        raise RuntimeError(f"GPU {gpu} occupied ({ident}); refusing to interfere")
    return ident


def run(args):
    import fcntl
    cache = ROOT / ".cache/huggingface"
    os.environ.update(CUDA_VISIBLE_DEVICES=str(args.gpu), HF_HOME=str(cache), HF_HUB_CACHE=str(cache/"hub"),
                      HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", OMP_NUM_THREADS="2")
    sys.path[:0] = [str(ROOT/"vendor/kev"), str(ROOT/"scripts")]
    import torch
    from kev.checkpoint import Checkpoint, LoadOptions
    from kev_mcq_deletion_run import REVISION, WEIGHTS
    import kev.api, kev.model, kev_liu_tree, kev_liu_tree_who_run
    args.out.mkdir(parents=True, exist_ok=True)
    source = {p.name: digest(p) for p in [Path(__file__), *[Path(m.__file__) for m in
              (kev.api, kev.model, kev_liu_tree, kev_liu_tree_who_run)]]}
    ckdir = cache/"hub/models--jaredpalmer--kev-4b/snapshots"/REVISION
    assert all(digest(ckdir/k) == v for k, v in WEIGHTS.items())
    ck = Checkpoint(str(ckdir))
    rows = [json.loads(line) for line in args.panel.read_text(encoding="utf8").splitlines()]
    assert len({(q["dataset"], q["qid"]) for q in rows}) == len(rows) and rows
    assert all(not (set(q) & {"gold", "answerKey", "answer", "rationale"}) for q in rows)
    torch.set_num_threads(2)
    torch.manual_seed(42)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    with ExitStack() as stack:
        lock = stack.enter_context((ROOT/f".cache/p2_gpu{args.gpu}.lock").open("a"))
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        physical = gpu_free(args.gpu)
        tok, model = ck.load("cuda", LoadOptions(dtype=torch.bfloat16, merge=False, attn="sdpa",
                             temperature=1., backend="torch", cuda_graphs=False, fused=False))
        assert model.hybrid and model.dtype == "bfloat16" and not model.training
        reader = Reader(tok, model, stack)
        stack.enter_context(torch.inference_mode())
        def emit(handle, item):
            handle.write(dump(item) + "\n")
            handle.flush()
        metadata = dict(source_sha256=source, panel_sha256=digest(args.panel), adapter_revision=REVISION,
                        weights=WEIGHTS, base=ck.meta.base, base_revision=ck.meta.base_revision,
                        adapter_rank=ck.meta.lora, head_dim=ck.meta.head_dim, special_embeddings=ck.meta.special_embeddings,
                        layers=dict(Counter(l.block_type for l in reader.tree.trunk.layers)), unmerged=True,
                        dtype=model.dtype, head_dtype=str(model.head.q.weight.dtype), temp=1., sdpa=True,
                        gpu=physical, hostname=socket.gethostname(), gpu_index=args.gpu, cuda=torch.version.cuda,
                        versions={k:importlib.metadata.version(k) for k in ["torch","transformers","peft","triton"]},
                        filler_ids=reader.filler, argv=sys.argv, seed=42)
        with (args.out/"start.json").open("x", encoding="utf8") as f:
            emit(f, metadata)
        # Real frozen smoke fixture; its historical output is never consulted by models.
        known = json.loads(args.known.read_text(encoding="utf8"))
        smoke = dict(dataset="AQuA-known", qid=known["qid"], instruction=known["instruction"],
                     question_id="answer", candidates=known["choices"], evidence=known["question"], split="smoke")
        menu = {c["id"]: c["text"] for c in smoke["candidates"]}
        reader.measured(smoke, menu, "E0")
        with (args.out/"known.jsonl").open("x", encoding="utf8") as f:
            for _ in range(3):
                emit(f, reader.measured(smoke, menu, "E0"))
            for suffix, remainder, product in [("verified", 3, 1053), ("incorrect", 5, 1051)]:
                evidence = f"Intermediate check: the multiple below 1056 is {product}; the remainder on division by 27 is {remainder}."
                q = dict(smoke, evidence=smoke["evidence"] + "\n" + evidence)
                emit(f, dict(reader.measured(q, menu, "E5_" + suffix), evidence=evidence,
                             supplied_evidence_tokens=len(tok.encode(evidence, add_special_tokens=False))))
        counts = Counter()
        with (args.out/"predictions.jsonl").open("x", encoding="utf8") as f:
            for i, q in enumerate(rows):
                for m, menu in menus(q):
                    item = reader.measured(q, menu, m)
                    emit(f, item)
                    counts[m] += 1
                print(i+1, len(rows), q["dataset"], q["qid"], flush=True)
        # Modify one branch of the exact shared binary request; independent neighbors should be unchanged.
        public = rows[0]
        menu = {c["id"]: c["text"] for c in public["candidates"]}
        original = reader.measured(public, menu, "A1_shared")
        altered = reader.measured(public, menu, "A1_shared", change="The proposed answer is missing.")
        delta = {k: altered["logits"][k]-v for k,v in original["logits"].items()}
        with (args.out/"isolation.json").open("x", encoding="utf8") as f:
            emit(f, dict(original=original, altered=altered, changed_candidate=next(iter(menu)), delta=delta))
        meta = dict(metadata, counts=counts, files_sha256={k: digest(args.out/k) for k in
                    ("known.jsonl", "predictions.jsonl", "isolation.json")})
        with (args.out/"metadata.json").open("x", encoding="utf8") as f:
            emit(f, meta)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--gpu", type=int, required=True)
    p.add_argument("--panel", type=Path, default=RUN/"panel.jsonl")
    p.add_argument("--out", type=Path, default=RUN/"native")
    p.add_argument("--known", type=Path, default=ROOT/"results/kev4b_backbone_arithmetic_20261202/input.json")
    run(p.parse_args())
