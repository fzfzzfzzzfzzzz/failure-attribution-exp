"""Blind six-choice native KEV run for the frozen quantitative development prompts."""
import argparse
from contextlib import ExitStack
from decimal import Decimal
from pathlib import Path
import json
import time

from system_one_d123_features import immutable_json, sha
from system_one_fact_following_online import public_inputs, save_rows
from system_one_recovery_native import native_question, serialize
from system_one_value_probe_features import digest_ids, frozen_model


INSTRUCTION = "Choose the value of the requested quantity from the available choices."
OUT = Path("results/system_one_native_value_choice_20261203/online")


def run(path, digest, gpu):
    rows = public_inputs(path, digest)
    assert len(rows) == 384
    for q in rows:
        assert q["instruction"] == INSTRUCTION and q["question_id"] == "answer"
        assert [c["id"] for c in q["candidates"]] == list("ABCDEF")
        values = [Decimal(c["text"]) for c in q["candidates"]]
        assert len(set(values)) == 6 and all(v.is_finite() for v in values)
    OUT.mkdir(parents=True, exist_ok=True)
    receipt = OUT / "complete.json"
    scores_path = OUT / "predictions.jsonl"
    if receipt.exists():
        saved = json.loads(receipt.read_bytes())
        assert saved["public_sha256"] == digest and saved["runner_sha256"] == sha(Path(__file__))
        assert saved["predictions_sha256"] == sha(scores_path)
        print("Verified existing completed blind run")
        return
    outputs = []
    with ExitStack() as stack:
        tok, model, ident = frozen_model(gpu, stack)
        import torch
        backbone_inputs, captured_logits = [], []

        def observe(module, args, kwargs):
            ids, = kwargs["input_ids"].tolist()
            assert kwargs["attention_mask"].tolist() == [[1] * len(ids)]
            assert kwargs["position_ids"].tolist() == [list(range(len(ids)))]
            backbone_inputs.append(ids)

        def capture(module, args, out):
            captured_logits.append(out.detach().flatten())

        stack.callback(model.lm.register_forward_pre_hook(observe, with_kwargs=True).remove)
        stack.callback(model.head.register_forward_hook(capture).remove)
        started = time.monotonic()
        for index, q in enumerate(rows):
            menu = {c["id"]: c["text"] for c in q["candidates"]}
            enc = serialize(tok, model, q, native_question(q, menu))
            assert len(enc["opt_idx"][0]) == 6 and enc["decide_idx"] == [len(enc["ids"])-1]
            backbone_inputs.clear()
            captured_logits.clear()
            results, = model.forward_batch([enc])
            logits, = results
            assert backbone_inputs == [enc["ids"]]
            traced, = captured_logits
            assert torch.equal(logits, traced) and logits.shape == (6,) and torch.isfinite(logits).all()
            assert logits.dtype == torch.float32
            logp = torch.log_softmax(logits.double(), dim=0)
            winner = int(logits.argmax())
            outputs.append(dict(opaque_id=q["opaque_id"],input_order=index,candidates=q["candidates"],
                                logits=logits.tolist(),logp=logp.tolist(),probabilities=logp.exp().tolist(),
                                prediction=list(menu)[winner],predicted_value=list(menu.values())[winner],
                                input_ids_sha256=digest_ids(enc["ids"]),tokens=len(enc["ids"]),
                                state_tokens=enc["state_tokens"],candidate_positions=enc["opt_idx"][0],
                                decision_position=enc["decide_idx"][0],backbone_calls=1,pointer_calls=1))
            if len(outputs) % 96 == 0:
                print("Scored",len(outputs),"of",len(rows),flush=True)
        elapsed = time.monotonic()-started
    save_rows(scores_path, outputs)
    immutable_json(receipt, dict(endpoints=len(rows),public_sha256=digest,predictions_sha256=sha(scores_path),
                   runner_sha256=sha(Path(__file__)),model_identity=ident,seconds=elapsed,
                   backbone_forwards=sum(r["backbone_calls"] for r in outputs),pointer_calls=sum(r["pointer_calls"] for r in outputs),
                   physical_batch=1,temperature=1,total_encoded_tokens=sum(r["tokens"] for r in outputs),
                   token_range=[min(r["tokens"] for r in outputs),max(r["tokens"] for r in outputs)],
                   output_rule="Native FP32 KEV pointer logits. First maximum in displayed order. "
                               "Probabilities and log probabilities computed from those logits in float64."))
    print("Completed blind export", sha(scores_path),flush=True)


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--public", required=True, type=Path)
    parser.add_argument("--sha256", required=True)
    parser.add_argument("--gpu", required=True,type=int)
    args=parser.parse_args()
    run(args.public,args.sha256,args.gpu)
