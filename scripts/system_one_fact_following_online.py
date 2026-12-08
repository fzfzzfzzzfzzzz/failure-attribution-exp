"""Score an immutable blinded list of independent KEV inputs with the frozen readers."""
import argparse
from contextlib import ExitStack
from hashlib import sha256
import importlib.metadata
import json
import os
from pathlib import Path
import subprocess
import tempfile

from system_one_candidate_reader_online import BRANCHES, SEEDS, Online, pack
from system_one_d123_features import immutable_json, jsonline, load, prepare, read, sha


PREVIOUS = Path("results/system_one_candidate_reader_20261203")
OUT = Path("results/system_one_fact_following_20261203/online")
PUBLIC_FIELDS = {"opaque_id", "evidence", "instruction", "question_id", "candidates"}


def public_inputs(path, digest):
    if sha(path) != digest:
        raise ValueError("Public endpoint file disagrees with its frozen SHA-256")
    rows = read(path)
    if not rows or len({q["opaque_id"] for q in rows}) != len(rows):
        raise ValueError("Public endpoint IDs must be nonempty and unique")
    for q in rows:
        if set(q) != PUBLIC_FIELDS:
            raise ValueError("Only opaque ID, evidence, instruction, question ID and menu are allowed")
        if any(not isinstance(q[k], str) or not q[k] for k in PUBLIC_FIELDS - {"candidates"}):
            raise ValueError("Malformed public field")
        menu = q["candidates"]
        if len(menu) < 2 or any(set(c) != {"id", "text"} for c in menu):
            raise ValueError("Malformed public candidate list")
        if any(not isinstance(c[k], str) for c in menu for k in ("id", "text")):
            raise ValueError("Malformed public candidate")
        if len({c["id"] for c in menu}) != len(menu):
            raise ValueError("Repeated candidate ID")
    return rows


def collect_scores(reader, heads, questions):
    import torch

    rows = []
    calls = []
    frozen_features = {}
    for sequence, q in enumerate(questions):
        reader.calls.clear()
        item = prepare(q, reader.tok, reader.model)
        features, = reader.tap([item])
        names = ("decision", "candidates", "memory", "native_logits")
        assert [v.dtype for v in features] == [torch.bfloat16] * 3 + [torch.float32]
        frozen_features[q["opaque_id"]] = {
            name: value.detach().cpu().contiguous().clone() for name, value in zip(names, features, strict=True)
        }
        decision, candidates, memory, candidate_mask, memory_mask, native = pack([features])
        assert reader.calls == [[1, len(item.enc["ids"])]]
        assert item.order == [c["id"] for c in q["candidates"]]
        common = dict(opaque_id=q["opaque_id"], sequence=sequence, candidate_ids=item.order,
                      tokens=len(item.enc["ids"]), memory_positions=[b for a, b in item.spans],
                      candidate_positions=item.enc["opt_idx"][0],
                      token_ids_sha256=sha256(json.dumps(item.enc["ids"], separators=(",", ":")).encode()).hexdigest())

        def append(method, seed, scores, residual):
            assert scores.shape == (1, len(item.order)) and torch.isfinite(scores).all()
            values = scores[0].tolist()
            # Native KEV and the previous singleton export break ties by menu order.
            winner = item.order[values.index(max(values))]
            rows.append(dict(common, method=method, seed=seed, logits=values, prediction=winner,
                             fusion_residual=None if residual is None else residual[0].tolist()))

        append("native", None, native, None)
        for (method, seed), head in heads.items():
            context, _ = head.contexts(decision, candidates, memory, memory_mask)
            score = head.read(candidates, candidate_mask, native, context)
            residual = head.residual(candidates, candidate_mask, context)
            assert torch.equal(score, native + residual)
            append(method, seed, score, residual)
        assert len(reader.calls) == 1
        calls.append(reader.calls[0])
    assert len(rows) == 7 * len(questions) and len(calls) == len(questions)
    return rows, calls, frozen_features


def publish(path, mode, writer):
    """Publish a fully serialized file atomically without replacing an existing result."""
    fd, name = tempfile.mkstemp(dir=path.parent)
    temporary = Path(name)
    try:
        with os.fdopen(fd, mode, encoding=None if mode == "wb" else "utf8") as f:
            writer(f)
            f.flush()
            os.fsync(f.fileno())
        try:
            os.link(temporary, path)
        except FileExistsError:
            if sha(temporary) != sha(path):
                raise ValueError(f"Conflicting existing output {path}") from None
    finally:
        temporary.unlink()


def save_rows(path, rows):
    publish(path, "w", lambda f: f.writelines(jsonline(row) + "\n" for row in rows))


def main(path, digest, gpu, out):
    questions = public_inputs(path, digest)
    previous = json.loads((PREVIOUS / "online/settings.json").read_bytes())
    checkpoints = {(b, s): PREVIOUS / f"fit/checkpoints/{b}_s{s}.pt" for b in BRANCHES for s in SEEDS}
    checkpoint_sha = {f"{b}_s{s}": sha(p) for (b, s), p in checkpoints.items()}
    assert checkpoint_sha == previous["checkpoints"]
    source = {n: sha(Path("scripts") / n) for n in previous["code_sha256"]}
    assert source == previous["code_sha256"]
    receipt = out / "complete.json"
    if receipt.exists():
        prior = json.loads(receipt.read_bytes())
        assert prior["inputs_sha256"] == digest and prior["runner_sha256"] == sha(Path(__file__))
        assert prior["checkpoint_sha256"] == checkpoint_sha and prior["frozen_source_sha256"] == source
        assert prior["rows"] == 7 * len(questions) and prior["backbone_forwards"] == len(questions)
        assert sha(out / "predictions.jsonl") == prior["predictions_sha256"]
        assert sha(out / "features.pt") == prior["features_sha256"]
        print("Verified completed blind export", prior["predictions_sha256"])
        return
    with ExitStack() as stack:
        tokenizer, kev, identity = load(gpu, stack)
        from system_one_candidate_reader_model import load_deployment
        for k in ("base", "base_revision", "kev_revision", "weights", "dtype", "head_dtype", "torch", "cuda"):
            assert identity[k] == previous["identity"][k], k
        assert all(not p.requires_grad for p in kev.parameters())
        heads = {k: load_deployment(p, "cuda") for k, p in checkpoints.items()}
        reader = Online(tokenizer, kev)

        def observe(module, args, kwargs):
            reader.calls.append(list(kwargs["input_ids"].shape))

        stack.callback(kev.lm.register_forward_pre_hook(observe, with_kwargs=True).remove)
        rows, calls, features = collect_scores(reader, heads, questions)
    import torch
    out.mkdir(exist_ok=True, parents=True)
    save_rows(out / "predictions.jsonl", rows)
    publish(out / "features.pt", "wb", lambda f: torch.save(features, f))
    driver = subprocess.check_output(["nvidia-smi", "-i", str(gpu), "--query-gpu=name,driver_version",
                                      "--format=csv,noheader"], text=True).strip()
    immutable_json(receipt, dict(inputs_sha256=digest, endpoints=len(questions), rows=len(rows),
                   backbone_forwards=len(calls), physical_batches=calls, checkpoint_sha256=checkpoint_sha,
                   predictions_sha256=sha(out / "predictions.jsonl"), identity=identity, gpu_driver=driver,
                   features_sha256=sha(out / "features.pt"), feature_spec={
                       "decision": "last norm h_decide [2560] BF16",
                       "candidates": "last norm candidate endpoints [C,2560] BF16 in candidate_ids order",
                       "memory": "public stem endpoints layer 16 followed by 24 [2S,2560] BF16 in span order",
                       "native_logits": "full-precision native scores [C] FP32 in candidate_ids order"},
                   package_versions={n: importlib.metadata.version(n) for n in ("transformers", "peft", "tokenizers")},
                   frozen_source_sha256=source, runner_sha256=sha(Path(__file__)), dependencies={
                       n: sha(Path("vendor/kev/kev") / n) for n in ("model.py", "api.py", "checkpoint.py")},
                   verified_fp32_fusion=True, physical_order="Input order of the frozen randomized opaque endpoint file"))
    print("Scored", len(questions), "blinded endpoints,", len(rows), "outputs,", len(calls), "backbone forwards.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--public", type=Path, required=True)
    parser.add_argument("--sha256", required=True)
    parser.add_argument("--gpu", type=int, required=True)
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    main(args.public, args.sha256, args.gpu, args.out)
