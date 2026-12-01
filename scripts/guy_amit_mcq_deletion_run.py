"""Replay the frozen MCQs using Guy Amit's published candidate-independent Qwen3."""
import argparse
import hashlib
import itertools
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from kev_mcq_deletion_run import INSTRUCTION, digest, read_jsonl, state_text


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/processed/kev_mcq_deletion/validation_sample.jsonl"
KEV = ROOT / "results/kev_mcq_deletion/scored_questions.jsonl"
OUT = ROOT / "results/guy_amit_mcq_deletion"
WEIGHTS = "cb37a7c86b4af9f42081021a59b9d439cd6f73ed"
CODE = "d46eb125871a073b8a311d20813e5b1df6704fe1"
SAMPLE_SHA = "35593dcd32c5ad7d9aee33f478e6f7123b87c2f8cbf267fd648380e567256dda"
ARMS = ("stem_only", "full_options_in_state")


def json_line(row):
    return json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n"


def winner(logits):
    maximum = max(logits.values())
    return {k for k, v in logits.items() if v == maximum}


def permutations(labels, exhaustive):
    original = tuple(labels)
    moves = [original[:i] + original[i+1:] + (k,) for i, k in enumerate(labels[:-1])]
    orders = [*moves, original[::-1]]
    if exhaustive:
        orders.extend(itertools.permutations(original))
    return [x for x in dict.fromkeys(orders) if x != original]


class NativeRunner:
    def __init__(self, model, tokenizer, batch_size):
        from data_candidate_independent import CandidateIndependentCollator
        self.model = model
        self.tok = tokenizer
        self.batch_size = batch_size
        self.collate = CandidateIndependentCollator(tokenizer, max_length=4096)
        assert self.collate.marker_ids == self.model.special_token_ids

    def score(self, item, state, menus):
        import torch
        texts = {entry["label"]: entry["label"] + ": " + entry["text"] for entry in item["choices"]}
        token_count = lambda text: len(self.tok.encode(text, add_special_tokens=False))
        prefix_len = int(self.tok.bos_token_id is not None) + token_count(state) + token_count(INSTRUCTION)
        lengths = {k: token_count(v) for k,v in texts.items()}
        outputs = []
        for start in range(0, len(menus), self.batch_size):
            group = menus[start:start+self.batch_size]
            inputs = [dict(id=item["id"], state=state, question=INSTRUCTION,
                           options=[dict(id=k, text=texts[k]) for k in keys], target=[0.0]*len(keys))
                      for keys in group]
            batch = self.collate(inputs)
            assert batch["candidate_ids"] == [list(keys) for keys in group]
            expected = [prefix_len + 7 + 2*len(keys) + sum(lengths[k] for k in keys) for keys in group]
            assert batch["attention_mask"].sum(1).tolist() == expected
            assert all(n <= self.collate.max_length for n in expected)
            feed = {k:v.to("cuda") for k,v in batch.items() if torch.is_tensor(v) and k != "targets"}
            with torch.inference_mode():
                logits = self.model(**feed).logits.cpu()
            for i, keys in enumerate(group):
                scores = logits[i, :len(keys)]
                assert torch.isfinite(scores).all()
                outputs.append(dict(logits=dict(zip(keys, scores.tolist(), strict=True)),
                                    n_tokens=expected[i]))
        return outputs


def trusted_shards(phase, args):
    paths = [OUT / f"{phase}_{i:02}.jsonl" for i in range(args.shards)]
    records = []
    for path in paths:
        metadata = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
        assert metadata["sha256"] == digest(path) and metadata["code_sha256"] == digest(Path(__file__))
        assert metadata["sample_sha256"] == SAMPLE_SHA
        rows = read_jsonl(path)
        assert len(rows) == metadata["rows"]
        records.extend(rows)
    return records


def consolidate(args):
    order = trusted_shards("order", args)
    observations = {}
    for row in order:
        key = (row["dataset"], row["id"], row["arm"])
        assert key not in observations
        observations[key] = row
    sample = read_jsonl(DATA)
    assert len(sample) == 300 and len(order) == 600
    assert set(observations) == {(x["dataset"],x["id"],a) for x in sample for a in ARMS}
    if args.mode == "verify-order":
        def stable(row, run):
            return winner(run["logits"]) == winner(row["full"]["logits"])
        passed = all(stable(r,r["repeat"]) and all(stable(r,t) for t in r["reordered"]) for r in order)
        evidence = dict(same_winner_on_every_repeat_and_reorder=passed,
                        rows=len(order), reorderings=sum(len(r["reordered"]) for r in order),
                        inputs_sha256=SAMPLE_SHA, source_sha256=digest(Path(__file__)),
                        shard_sha256=[digest(OUT/f"order_{i:02}.jsonl") for i in range(args.shards)])
        (OUT/"order_audit.json").write_text(json_line(evidence),encoding="utf-8")
        print(evidence)
        return
    deleted = trusted_shards("delete", args)
    assert len(deleted) == len(order)
    for new in deleted:
        target = observations[new["dataset"],new["id"],new["arm"]]
        assert target["state_sha256"] == new["state_sha256"] and new["full"] == target["full"]
        assert "deleted" not in target and set(new["deleted"]) == set(target["labels"])
        target["deleted"] = new["deleted"]
    merged = OUT/"predictions.jsonl"
    pending = merged.with_suffix(".pending")
    with pending.open("w", encoding="utf-8", newline="\n") as f:
        for item in sample:
            for arm in ARMS:
                row = observations[item["dataset"],item["id"],arm]
                assert "deleted" in row and row["answerKey"] == item["answerKey"]
                f.write(json_line(row))
    pending.replace(merged)
    shard_metadata = [json.loads((OUT/f"{phase}_{i:02}.json").read_text(encoding="utf-8"))
                      for phase in ("order","delete") for i in range(args.shards)]
    raw = dict(model="Guy-Amit/qwen3-4b-ci-decision-4096-poc", revision=WEIGHTS,
               official_code_revision=CODE, inputs_sha256=SAMPLE_SHA, prior_kev_sha256=digest(KEV),
               runner_sha256=digest(Path(__file__)), predictions_sha256=digest(merged),
               native_input_count=sum(r["native_input_count"] for r in shard_metadata), n_rows=len(order),
               order_audit=json.loads((OUT/"order_audit.json").read_text(encoding="utf-8")),
               shards=shard_metadata)
    (OUT/"inference_manifest.json").write_text(json_line(raw),encoding="utf-8")
    print(raw["n_rows"], raw["native_input_count"], raw["predictions_sha256"])


def run(args):
    if digest(DATA) != SAMPLE_SHA:
        raise ValueError("Unexpected validation sample")
    if args.mode in ("verify-order","merge"):
        consolidate(args)
        return
    import fcntl
    import torch
    import transformers
    sys.path.insert(0,str(args.source))
    from modeling_candidate_independent_qwen import CandidateIndependentQwen3
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    torch.manual_seed(42)
    if args.mode == "delete":
        evidence = json.loads((OUT/"order_audit.json").read_text(encoding="utf-8"))
        assert evidence["rows"] == 600 and evidence["source_sha256"] == digest(Path(__file__))
    OUT.mkdir(parents=True,exist_ok=True)
    items = read_jsonl(DATA)[args.index::args.shards]
    sensitive = {(r["dataset"],r["id"]) for r in read_jsonl(KEV) if r["arm"] == "stem_only" and r["events"]}
    assert len(sensitive) == 13
    path = OUT / f"{args.mode}_{args.index:02}.jsonl"
    lock = (ROOT/f".cache/p2_gpu{args.gpu}.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX|fcntl.LOCK_NB)
    free = int(subprocess.check_output(["nvidia-smi", "-i",str(args.gpu),"--query-gpu=memory.free",
                                        "--format=csv,noheader,nounits"], text=True).strip())
    assert free >= 20000
    model,tok = CandidateIndependentQwen3.from_checkpoint(args.checkpoint,device="cpu")
    model = model.to(device="cuda",dtype=torch.float32).eval()
    assert {p.dtype for p in model.parameters()} == {torch.float32}
    scorer = NativeRunner(model,tok,args.batch_size)
    started = time.time()
    total = 0
    with path.with_suffix(".pending").open("w",encoding="utf-8",newline="\n") as f:
        for i,item in enumerate(items):
            labels = [c["label"] for c in item["choices"]]
            for arm in ARMS:
                state = state_text(item, arm)
                original, = scorer.score(item,state,[labels])
                row = dict(dataset=item["dataset"], id=item["id"], arm=arm, labels=labels,
                           answerKey=item["answerKey"], state_sha256=hashlib.sha256(state.encode()).hexdigest(),
                           full=original)
                if args.mode == "order":
                    exhaustive = arm == "stem_only" and (item["dataset"],item["id"]) in sensitive
                    menus = permutations(labels,exhaustive)
                    orders = scorer.score(item,state,menus)
                    repeat, = scorer.score(item,state,[labels])
                    row.update(repeat=repeat, reordered=[dict(order=list(m),**s) for m,s in zip(menus,orders,strict=True)])
                    total += len(menus) + 2
                else:
                    menus = [[k for k in labels if k != removed] for removed in labels]
                    row["deleted"] = dict(zip(labels,scorer.score(item,state,menus),strict=True))
                    total += len(labels) + 1
                f.write(json_line(row))
            f.flush()
            if i % 10 == 0:
                print("completed items",i+1,len(items),flush=True)
    path.with_suffix(".pending").replace(path)
    source_files = ["data.py","data_candidate_independent.py","modeling_candidate_independent_gemma.py",
                    "modeling_candidate_independent_qwen.py"]
    metadata = dict(stage=args.mode, rows=2*len(items), native_input_count=total,
                    sha256=digest(path), sample_sha256=digest(DATA), code_sha256=digest(Path(__file__)),
                    source_files={s:digest(args.source/s) for s in source_files}, model_revision=WEIGHTS,
                    checkpoint_config_sha256=digest(args.checkpoint/"decision_config.json"),
                    backbone_config_sha256=digest(args.checkpoint/"backbone/config.json"),
                    native_source_revision=CODE, option_format="original-label: text", instruction=INSTRUCTION,
                    dummy_targets="zeros for collator only; targets omitted from model.forward", truncation=False,
                    dtype="float32", tf32_matmul=False, tf32_cudnn=False, torch=torch.__version__,
                    transformers=transformers.__version__, gpu=torch.cuda.get_device_name(0),
                    batch_size=args.batch_size, wall_seconds=time.time()-started)
    path.with_suffix(".json").write_text(json_line(metadata),encoding="utf-8")
    lock.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode",choices=["order","verify-order","delete","merge"])
    parser.add_argument("--gpu",type=int,default=0)
    parser.add_argument("--index",type=int,default=0)
    parser.add_argument("--shards",type=int,default=6)
    parser.add_argument("--batch-size",type=int,default=8)
    parser.add_argument("--source",type=Path,default=Path("/data/fangc/models/guy-amit-ci-code-d46eb125"))
    parser.add_argument("--checkpoint",type=Path,default=Path("/data/fangc/models/guy-amit-ci-4b-cb37a7c8"))
    arguments = parser.parse_args()
    os.environ["CUDA_VISIBLE_DEVICES"] = str(arguments.gpu)
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    run(arguments)
