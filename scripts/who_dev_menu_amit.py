"""Run Amit's released CI model on each frozen Who&When menu with complete trajectories."""
import argparse
from functools import lru_cache
import hashlib
import json
import os
from pathlib import Path
import socket
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/who_dev_menu_robustness"
SOURCE = Path("/data/fangc/models/guy-amit-ci-code-d46eb125")
CHECKPOINT = Path("/data/fangc/models/guy-amit-ci-4b-cb37a7c8")
PRECISION = "bfloat16 backbone and float32 decision head"
CODE = "d46eb125871a073b8a311d20813e5b1df6704fe1"
REVISION = "cb37a7c86b4af9f42081021a59b9d439cd6f73ed"


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read(path):
    return [json.loads(line) for line in path.read_text(encoding="utf8").splitlines()]


def metadata(path, record):
    staged = path.with_suffix(".writing")
    staged.write_text(json.dumps(record, ensure_ascii=False, indent=2)+"\n", encoding="utf8")
    staged.replace(path)


class Scorer:
    def __init__(self):
        from data_candidate_independent import CandidateIndependentCollator
        from modeling_candidate_independent_qwen import CandidateIndependentQwen3
        import torch
        self.model, self.tok = CandidateIndependentQwen3.from_checkpoint(CHECKPOINT, device="cpu")
        self.model.backbone.to(dtype=torch.bfloat16)
        self.model.to("cuda").eval()
        assert all(p.dtype == torch.float32 for n,p in self.model.named_parameters() if not n.startswith("backbone."))
        assert self.model.backbone.dtype == torch.bfloat16
        cfg = self.model.backbone.config
        assert cfg.max_position_embeddings == 40960 and set(cfg.layer_types) == {"full_attention"}
        self.collator = CandidateIndependentCollator(self.tok, max_length=cfg.max_position_embeddings)
        assert self.collator.marker_ids == self.model.special_token_ids
        self.text_length = lru_cache(maxsize=2048)(lambda x:len(self.tok.encode(x, add_special_tokens=False)))

    def score(self, row):
        import torch
        labels = list(row["menu"])
        texts = [f"{k}: {row['menu'][k]}" for k in labels]
        # Keep the stable external step ID in both the record's ID and the candidate text,
        # exactly as in Kev's choice serializer. The official author code ignores IDs when embedding.
        native = dict(id=row["sample_id"],state=row["state"],question=row["instruction"],
                      options=[dict(id=k,text=v) for k,v in zip(labels,texts,strict=True)],target=[0.0]*len(labels))
        n_state = self.text_length(row["state"])
        length = (int(self.tok.bos_token_id is not None) + 7 + 2*len(labels) + n_state
                  + self.text_length(row["instruction"]) + sum(self.text_length(t) for t in texts))
        assert length <= self.collator.max_length
        batch = self.collator([native])
        assert batch["candidate_ids"] == [labels] and int(batch["attention_mask"].sum()) == length
        feed = {k:v.cuda() for k,v in batch.items() if torch.is_tensor(v) and k != "targets"}
        with torch.inference_mode():
            z = self.model(**feed).logits[0].float()
        assert z.shape == (len(labels),) and z.isfinite().all()
        values = dict(zip(labels,z.tolist(),strict=True))
        winners = [k for k,v in values.items() if v == max(values.values())]
        return dict(sample_id=row["sample_id"], labels=labels, tokens=length, state_tokens=n_state,
                    amit=dict(choice=labels[z.argmax().item()], tied=winners, logits=values,
                              probabilities=dict(zip(labels, z.softmax(-1).tolist(), strict=True))))


def run(args):
    import fcntl
    import subprocess
    os.environ.update(CUDA_VISIBLE_DEVICES=str(args.gpu), OMP_NUM_THREADS="2", TRANSFORMERS_OFFLINE="1", HF_HUB_OFFLINE="1")
    sys.path.insert(0,str(SOURCE))
    import torch
    import transformers
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.manual_seed(42)
    source_files = ["data.py","data_candidate_independent.py","modeling_candidate_independent_qwen.py",
                    "modeling_candidate_independent_gemma.py"]
    identity = dict(inputs_sha256=digest(args.inputs), runner_sha256=digest(Path(__file__)), official_revision=CODE,
                    official_sha256={n:digest(SOURCE/n) for n in source_files}, revision=REVISION,
                    config_sha256=digest(CHECKPOINT/"decision_config.json"), backbone_config_sha256=digest(CHECKPOINT/"backbone/config.json"),
                    precision=PRECISION, shards=args.shards, smoke=args.smoke)
    OUT.mkdir(parents=True,exist_ok=True)
    directory = OUT/"amit_shards"
    directory.mkdir(exist_ok=True)
    dest = directory/(f"smoke_{args.gpu}.jsonl" if args.smoke else f"part_{args.index}.jsonl")
    hdr = dest.with_suffix(".json")
    if hdr.exists():
        assert json.loads(hdr.read_text())["identity"] == identity
    else:
        assert not dest.exists()
        metadata(hdr,dict(identity=identity))
    rows = read(args.inputs)
    if args.smoke:
        rows.sort(key=lambda r:len(r["state"]))
        rows = [rows[0],rows[len(rows)//2],rows[-1]]
    else:
        rows = sorted(rows,key=lambda r:-len(r["state"]))[args.index::args.shards]
    existing = read(dest) if dest.exists() else []
    assert [r["sample_id"] for r in existing] == [r["sample_id"] for r in rows[:len(existing)]]
    lock = (ROOT/(".cache/p2_gpu%d.lock"%args.gpu)).open("a")
    fcntl.flock(lock, fcntl.LOCK_EX|fcntl.LOCK_NB)
    free = int(subprocess.check_output(["nvidia-smi","-i",str(args.gpu),"--query-gpu=memory.free",
                                        "--format=csv,noheader,nounits"],text=True).strip())
    assert free >= 20000
    scorer = Scorer()
    with dest.open("a", encoding="utf8",newline="\n") as output:
        start = time.monotonic()
        for index,row in enumerate(rows[len(existing):],len(existing)):
            torch.cuda.reset_peak_memory_stats()
            before = time.monotonic()
            result = scorer.score(row)
            result["seconds"] = round(time.monotonic()-before,4)
            result["peak_memory_mib"] = round(torch.cuda.max_memory_allocated()/2**20,1)
            output.write(json.dumps(result,ensure_ascii=False,allow_nan=False)+"\n")
            output.flush()
            if index < 4 or (index+1)%10 == 0 or args.smoke:
                print(index+1,len(rows),result["tokens"],result["seconds"],result["peak_memory_mib"],flush=True)
    metadata(hdr,dict(identity=identity, sha256=digest(dest), rows=len(rows), gpu=torch.cuda.get_device_name(),
                      index=args.index, host=socket.gethostname(), torch=torch.__version__,transformers=transformers.__version__,
                      tf32=False, seconds=time.monotonic()-start, train_max_length=4096, backbone_context_limit=40960,
                      implementation="fresh official collator, native full-sequence model forward on every menu"))


def merge(args):
    requests = read(args.inputs)
    scores, shards = {}, []
    for i in range(args.shards):
        p = OUT/f"amit_shards/part_{i}.jsonl"
        m = json.loads(p.with_suffix(".json").read_text())
        assert m["sha256"] == digest(p) and m["identity"]["inputs_sha256"] == digest(args.inputs)
        assert m["identity"]["runner_sha256"] == digest(Path(__file__))
        shards.append(m)
        for row in read(p):
            assert row["sample_id"] not in scores
            scores[row["sample_id"]] = row
    assert len(scores) == len(requests) and set(scores) == {r["sample_id"] for r in requests}
    raw = OUT/"amit_predictions.jsonl"
    staged = raw.with_suffix(".pending")
    with staged.open("w",encoding="utf8",newline="\n") as f:
        for r in requests:
            rec = scores[r["sample_id"]]
            assert rec["labels"] == list(r["menu"])
            f.write(json.dumps(rec,ensure_ascii=False,allow_nan=False)+"\n")
    staged.replace(raw)
    metadata(OUT/"amit_manifest.json",dict(model="Guy-Amit/qwen3-4b-ci-decision-4096-poc",
             revision=REVISION, official_code_revision=CODE, rows=len(scores), predictions_sha256=digest(raw),
             input_sha256=digest(args.inputs), min_tokens=min(r["tokens"] for r in scores.values()),
             max_tokens=max(r["tokens"] for r in scores.values()), over_training_length=sum(r["tokens"]>4096 for r in scores.values()),
             precision=PRECISION, shards=shards))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs",type=Path,default=OUT/"requests.jsonl")
    parser.add_argument("--gpu",type=int,default=5)
    parser.add_argument("--index",type=int,default=0)
    parser.add_argument("--shards",type=int,default=3)
    parser.add_argument("--smoke",action="store_true")
    parser.add_argument("--merge",action="store_true")
    args = parser.parse_args()
    (merge if args.merge else run)(args)
