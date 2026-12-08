"""Collect every public stem token at KEV layers 16/24, with one frozen singleton forward per endpoint."""
import argparse
from contextlib import ExitStack
from dataclasses import replace
from hashlib import sha256
import json
from pathlib import Path

from system_one_candidate_reader_online import Online
from system_one_d123_features import immutable_json, load, prepare, sha
from system_one_fact_following_online import public_inputs, publish, save_rows


OLD = Path("results/system_one_fact_following_20261203")
OUT = Path("results/system_one_fact_positions_20261203/online")


def signature(q):
    return (q["evidence"], q["instruction"], q["question_id"], tuple((c["id"], c["text"]) for c in q["candidates"]))


def token_record(q, item, tokenizer):
    from kev.model import _SPECIAL_RE

    # KEV escapes literal control-token syntax with a one-character-to-one-character replacement.
    evidence = _SPECIAL_RE.sub(r"<¦\1¦>", q["evidence"])
    assert len(evidence) == len(q["evidence"])
    encoding = tokenizer(evidence, add_special_tokens=False, return_offsets_mapping=True)
    stop = item.enc["state_tokens"]
    assert encoding.input_ids == item.enc["ids"][1:stop]
    offsets = list(encoding.offset_mapping)
    assert len(offsets) == stop - 1 and all(0 <= a < b <= len(evidence) for a, b in offsets)
    assert not item.enc["state_truncated"]
    return dict(opaque_id=q["opaque_id"], token_ids=encoding.input_ids, offsets=offsets,
                stem_positions=list(range(1, stop)), uniform_positions=[end for _, end in item.spans],
                uniform_spans=item.spans, candidate_ids=item.order, candidate_positions=item.enc["opt_idx"][0],
                decision_position=item.enc["decide_idx"][0], encoded_tokens=len(item.enc["ids"]),
                token_ids_sha256=sha256(json.dumps(item.enc["ids"], separators=(",", ":")).encode()).hexdigest(),
                evidence_sha256=sha256(q["evidence"].encode()).hexdigest())


def collect(tok, kev, stack, questions):
    import torch

    reader = Online(tok, kev)

    def observe(module, args, kwargs):
        reader.calls.append(list(kwargs["input_ids"].shape))

    stack.callback(kev.lm.register_forward_pre_hook(observe, with_kwargs=True).remove)
    artifacts, records, calls = {}, [], []
    for q in questions:
        item = prepare(q, tok, kev)
        record = token_record(q, item, tok)
        positions = record["stem_positions"]
        # Only the passive hook's gather rows change. The model receives the original full encoding.
        all_tokens = replace(item, spans=[(i, i) for i in positions])
        reader.calls.clear()
        raw, = reader.tap([all_tokens])
        assert reader.calls == [[1, record["encoded_tokens"]]]
        decision, candidates, memory, native = raw
        assert len(memory) == 2 * len(positions) and memory.shape[1] == 2560
        stem16, stem24 = memory.split(len(positions))
        named = dict(stem16=stem16, stem24=stem24, decision=decision, candidates=candidates, native_logits=native)
        assert all(x.dtype == (torch.float32 if name == "native_logits" else torch.bfloat16)
                   for name, x in named.items())
        artifacts[q["opaque_id"]] = {name: x.detach().cpu().contiguous().clone() for name, x in named.items()}
        calls.append(reader.calls[0])
        records.append(record)
    assert len(calls) == len(artifacts) == len(questions)
    return artifacts, records, calls


def parity(questions, records, features, old_features, old_ids):
    import torch

    checks = []
    for q, meta in zip(questions, records, strict=True):
        saved = old_features[old_ids[signature(q)]]
        now = features[q["opaque_id"]]
        index = torch.tensor(meta["uniform_positions"], dtype=torch.long) - 1
        memory = torch.cat([now[layer].index_select(0, index) for layer in ("stem16", "stem24")])
        current = dict(memory=memory, **{k: now[k] for k in ("decision", "candidates", "native_logits")})
        diffs = {}
        for name, value in current.items():
            ref = saved[name]
            assert value.dtype == ref.dtype and value.shape == ref.shape
            byte_equal = torch.equal(value.view(torch.uint8), ref.view(torch.uint8))
            diffs[name] = dict(bitwise_equal=byte_equal, max_abs=(value.float() - ref.float()).abs().max().item())
        checks.append(dict(opaque_id=q["opaque_id"], previous_opaque_id=old_ids[signature(q)], fields=diffs))
    return checks


def run(path, digest, gpu, old_public, out):
    questions = public_inputs(path, digest)
    old_run = json.loads((OLD / "online/complete.json").read_bytes())
    old_rows = public_inputs(old_public, old_run["inputs_sha256"])
    previous_ids = {signature(q): q["opaque_id"] for q in old_rows}
    assert len(previous_ids) == len(old_rows) and len(questions) == 30
    assert len({signature(q) for q in questions}) == len(questions)
    assert all(signature(q) in previous_ids for q in questions)
    old_tensor_path = OLD / "online/features.pt"
    assert sha(old_tensor_path) == old_run["features_sha256"]
    sources = {n: sha(Path("scripts") / n) for n in old_run["frozen_source_sha256"]}
    assert sources == old_run["frozen_source_sha256"]
    assert sha(Path("scripts/system_one_fact_following_online.py")) == old_run["runner_sha256"]
    receipt = out / "complete.json"
    if receipt.exists():
        prior = json.loads(receipt.read_bytes())
        assert prior["inputs_sha256"] == digest and prior["code_sha256"] == sha(Path(__file__))
        assert prior["backbone_forwards"] == len(questions)
        assert all(sha(out / n) == h for n, h in prior["files"].items())
        print("Verified existing extraction", prior["files"]["features.pt"])
        return
    with ExitStack() as stack:
        tok, kev, identity = load(gpu, stack)
        for name in ("base", "base_revision", "kev_revision", "weights", "dtype", "head_dtype", "torch", "cuda"):
            assert identity[name] == old_run["identity"][name], name
        assert not any(p.requires_grad for p in kev.parameters())
        features, records, calls = collect(tok, kev, stack, questions)
    import torch
    out.mkdir(parents=True, exist_ok=True)
    save_rows(out / "tokens.jsonl", records)
    publish(out / "features.pt", "wb", lambda f: torch.save(features, f))
    old = torch.load(old_tensor_path, map_location="cpu", weights_only=True)
    checks = parity(questions, records, features, old, previous_ids)
    save_rows(out / "parity.jsonl", checks)
    perfect = sum(all(v["bitwise_equal"] for v in row["fields"].values()) for row in checks)
    immutable_json(receipt, dict(inputs_sha256=digest, old_archive_sha256=old_run["features_sha256"],
                   old_public_sha256=old_run["inputs_sha256"], source_sha256=sources, code_sha256=sha(Path(__file__)),
                   identity=identity, endpoints=len(questions), backbone_forwards=len(calls), physical_batches=calls,
                   exact_previous_features=perfect, no_new_readout_scores=True, files={
                       n: sha(out / n) for n in ("tokens.jsonl", "features.pt", "parity.jsonl")},
                   feature_schema=dict(stem16="[T,2560] BF16", stem24="[T,2560] BF16", decision="[2560] BF16",
                                       candidates="[C,2560] BF16", native_logits="[C] FP32"),
                   coordinates="Python stem row j corresponds to full KEV position j+1. Offsets index public "
                               "evidence Unicode characters, start inclusive and end exclusive."))
    print(f"Saved {len(questions)} endpoints from {len(calls)} full KEV forwards; {perfect} byte-exact replays.")
    assert perfect == len(questions)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--public", type=Path, required=True)
    parser.add_argument("--sha256", required=True)
    parser.add_argument("--gpu", type=int, required=True)
    parser.add_argument("--previous-public", type=Path, default=OLD / "design/public.jsonl")
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    run(args.public, args.sha256, args.gpu, args.previous_public, args.out)
