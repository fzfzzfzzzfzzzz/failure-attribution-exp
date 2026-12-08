"""Run paired answer-token scoring for an instruction-tuned Qwen3.5 checkpoint."""
import argparse
import hashlib
import json
from pathlib import Path
import string
import time

import torch
import transformers
from transformers import AutoTokenizer, Qwen3_5ForConditionalGeneration


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def score_case(row, tokenizer, model, letter_weights, device):
    menu = row["menu"]
    labels = list(menu)
    letters = string.ascii_uppercase[:len(labels)]
    assert len(labels) == len(letters)
    output = {}
    for mapping, alphabet in (("forward", letters), ("reverse", letters[::-1])):
        codes = dict(zip(labels, alphabet, strict=True))

        def score(retained):
            options = "\n".join(f"{codes[k]}. {k}: {menu[k]}" for k in retained)
            user = (row["state"] + "\n\n" + row["instruction"] + "\nChoices:\n" + options
                    + "\nRespond with the single uppercase letter of your chosen step.")
            prompt = tokenizer.apply_chat_template([{"role": "user", "content": user}],
                tokenize=False, add_generation_prompt=True, enable_thinking=False)
            ids = tokenizer.encode(prompt, add_special_tokens=False)
            assert len(ids) < model.config.text_config.max_position_embeddings
            letter_ids = [tokenizer.encode(codes[k], add_special_tokens=False)[0] for k in retained]
            assert tokenizer.encode(prompt + codes[retained[0]], add_special_tokens=False) == ids + [letter_ids[0]]
            hidden = model.model.language_model(input_ids=torch.tensor([ids], device=device),
                                                use_cache=False).last_hidden_state[0, -1]
            # Evaluate the original LM head on just the legal answer-token rows, in FP32.
            assert model.lm_head.bias is None
            indices = [string.ascii_uppercase.index(codes[k]) for k in retained]
            scores = (letter_weights[indices] @ hidden.to(letter_weights.device, torch.float32)).tolist()
            assert all(torch.isfinite(torch.tensor(scores)))
            logits = dict(zip(retained, scores, strict=True))
            return {"winner": max(retained, key=logits.get), "logits": logits, "tokens": len(ids),
                    "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest()}

        full = score(labels)
        eligible = [k for k in labels if k not in (full["winner"], row["gold"])]
        removed = {"highest": max(eligible, key=full["logits"].get),
                   "lowest": min(eligible, key=full["logits"].get)}
        reduced = {k: score([sid for sid in labels if sid != k]) for k in dict.fromkeys(removed.values())}
        output[mapping] = {"codes": codes, "full": full, "removed": removed,
                           **{arm: reduced[k] for arm, k in removed.items()}}
    return {"id": row["id"], "gold": row["gold"], "group_id": row["group_id"], "mappings": output}


def main(args):
    rows = [json.loads(s) for s in args.inputs.read_text(encoding="utf8").splitlines()]
    rows = [row for row in rows if row["dataset"] == "Who&When"]
    assert len(rows) == len({row["id"] for row in rows}) == 134
    # Hash ordering is fixed before scoring and independent of labels, length and outcomes.
    rows.sort(key=lambda row: hashlib.sha256(("qwen-who-v1/"+row["id"]).encode()).digest())
    rows = rows[args.index::args.shards]
    args.out.mkdir(exist_ok=True, parents=True)
    out = args.out / f"{args.name}_{args.index}of{args.shards}.jsonl"
    meta_path = out.with_suffix(".meta.json")
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    tokenizer = AutoTokenizer.from_pretrained(args.checkpoint, local_files_only=True)
    tokens = [tokenizer.encode(c, add_special_tokens=False) for c in string.ascii_uppercase]
    assert all(len(token) == 1 for token in tokens) and len({t[0] for t in tokens}) == 26
    cards = list(range(torch.cuda.device_count()))
    assert len(cards) == len(args.limits)
    for card, limit in zip(cards, args.limits, strict=True):
        free, total = torch.cuda.mem_get_info(card)
        allocation = (limit + args.activation_gib) * 2**30
        if free < allocation:
            raise RuntimeError(f"GPU {card} has only {free/2**30:.1f} GiB free")
        torch.cuda.set_per_process_memory_fraction(min(allocation / total, 1.0), card)
    model = Qwen3_5ForConditionalGeneration.from_pretrained(args.checkpoint,
        local_files_only=True, dtype=torch.bfloat16, attn_implementation="sdpa",
        device_map="auto" if len(cards)>1 else {"": 0},
        max_memory={**{i: f"{v}GiB" for i,v in enumerate(args.limits)}, "cpu": 0}).eval()
    assert all(p.is_cuda for p in model.parameters())
    device = model.get_input_embeddings().weight.device
    weights = model.lm_head.weight.detach()[[t[0] for t in tokens]].float()
    identity = dict(model=args.name, checkpoint=args.checkpoint.name, index=args.index, shards=args.shards,
                    sha256_inputs=digest(args.inputs), sha256_script=digest(Path(__file__)),
                    components={n:digest(args.checkpoint/n) for n in
                                ("config.json","chat_template.jinja","tokenizer.json","model.safetensors.index.json")},
                    dtype="bf16 backbone, fp32 answer-token projection", thinking=False,
                    torch=str(torch.__version__), transformers=transformers.__version__)
    if meta_path.exists():
        assert json.loads(meta_path.read_text()) == identity
    else:
        assert not out.exists()
        meta_path.write_text(json.dumps(identity, indent=2))
    done = [json.loads(s)["id"] for s in out.read_text().splitlines()] if out.exists() else []
    assert done == [r["id"] for r in rows[:len(done)]]
    started = time.monotonic()
    with torch.inference_mode(), out.open("a", encoding="utf8") as stream:
        for i, row in enumerate(rows[len(done):], len(done)+1):
            result = score_case(row, tokenizer, model, weights, device)
            stream.write(json.dumps(result, allow_nan=False) + "\n")
            stream.flush()
            print(i, len(rows), row["id"], round(time.monotonic()-started,1), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("inputs","out","checkpoint"):
        p.add_argument("--"+key, type=Path, required=True)
    p.add_argument("--name", required=True)
    p.add_argument("--limits", type=int, nargs="+", required=True)
    p.add_argument("--activation-gib", type=int, default=1)
    p.add_argument("--index", type=int, default=0)
    p.add_argument("--shards", type=int, default=1)
    main(p.parse_args())
