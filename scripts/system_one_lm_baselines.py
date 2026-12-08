"""Frozen Qwen single-step and greedy continuation readouts on an answer-blind panel."""

import argparse
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import re
import socket
import string
import subprocess
import sys
import time


BASE = "1001bb4d826a52d1f399e183466143f4da7b741b"
KEV = "6cfce5c2fa4b4bd64026336ab649c5ca78857d52"
DIRECT = "\nAnswer (one letter):"
COT = "\nReason through the question. End with a separate line giving 'Answer:' and the letter.\nSolution:"


def sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(8 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def codes(row):
    ids = [c["id"] for c in row["candidates"]]
    if len(ids) != len(set(ids)) or not 2 <= len(ids) <= len(string.ascii_uppercase):
        raise ValueError(f"Unsupported option count or repeated ID: {row['qid']}")
    return dict(zip(string.ascii_uppercase, ids))


def render(row, cot=False):
    labels = codes(row)
    options = "\n".join(f'{letter}. {candidate["text"]}' for letter, candidate in zip(labels, row["candidates"]))
    return (f'{row["instruction"]}\n\nQuestion: {row["evidence"]}\nChoices:\n{options}'
            + (COT if cot else DIRECT))


def parse_answer(raw, row):
    # Accept visible conclusions only; summaries of an unclosed <think> are not committed answers.
    body = raw.split("</think>")[-1] if "</think>" in raw else raw.split("<think>")[0]
    body = re.split(r"(?im)^\s*(?:question|problem|example)\s*(?:\d+\s*)?:\s*\S", body, maxsplit=1)[0]
    body = body.replace("**", "").replace("`", "").replace("$", "")
    body = re.sub(r"\\(?:boxed|text(?:bf)?|mathrm)\{([^{}]+)\}", r"\1", body)
    labels = codes(row)
    alpha = "[" + "".join(labels) + "]"
    cue = r"(?i:\b(?:the\s+)?(?:final\s+|correct\s+)?(?:answer(?:\s+choice)?|choice|option)\s*(?:is\b|would be\b|:|=)\s*(?:[:=]\s*)?(?:(?:option|choice)\s+)?)"
    found = list(re.finditer(cue + rf"\(?({alpha})\)?(?=\s*$|[.!,):\-]|\s*[(=–—])", body, re.MULTILINE))
    if found:
        return labels[found[-1][1]], "explicit_letter"
    for line in reversed(body.splitlines()):
        match = re.fullmatch(rf"\s*(?:(?i:option|choice)\s+)?\(?({alpha})\)?[.!]?\s*", line)
        if match:
            return labels[match[1]], "letter_line"
    text = body.strip()
    # A direct first line can contain the letter and a verbatim option explanation.
    if text:
        match = re.match(rf"^\(?({alpha})[.)]\s+([^\n]+)", text)
        if match:
            by_id = {c["id"]: c["text"].strip().casefold() for c in row["candidates"]}
            if match[2].strip().rstrip(".").casefold() == by_id[labels[match[1]]].rstrip("."):
                return labels[match[1]], "letter_and_option"
    return None, "invalid"


def lines(path):
    return [json.loads(line) for line in path.read_bytes().splitlines() if line.strip()]


def run(args):
    os.environ.update(CUDA_VISIBLE_DEVICES=str(args.gpu), HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
                      TOKENIZERS_PARALLELISM="false", OMP_NUM_THREADS="2")
    import torch
    from peft import PeftModel, get_peft_model_state_dict
    from safetensors import safe_open
    from transformers import AutoModelForCausalLM, AutoTokenizer

    root = args.root.resolve()
    hub = root / ".cache/huggingface/hub"
    base = hub / "models--Qwen--Qwen3.5-4B-Base/snapshots" / BASE
    kev = hub / "models--jaredpalmer--kev-4b/snapshots" / KEV
    expected = json.loads(args.weights.read_bytes())
    for path in [base, kev] if args.mode == "adapted" else [base]:
        for name, digest in expected[path.name].items():
            if sha(path / name) != digest:
                raise ValueError(f"Checkpoint digest mismatch: {name}")
    rows = lines(args.panel)
    keys = [(r["dataset"], r["qid"]) for r in rows]
    if not rows or len(keys) != len(set(keys)) or any(
        set(r) & {"gold", "gold_id", "answerKey", "rationale"} for r in rows
    ):
        raise ValueError("Expected a nonempty unique public panel with scoring labels held separately")
    for r in rows:
        codes(r)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    manifest_path = args.output.with_suffix(".meta.json")
    spec = dict(mode=args.mode, batch=args.batch, limit=args.limit, panel_sha256=sha(args.panel),
                script_sha256=sha(Path(__file__)), weights_sha256=sha(args.weights), seed=42,
                base=BASE, adapter=KEV if args.mode == "adapted" else None, attn="sdpa",
                dtype="bfloat16", padding_side="left", chat_template=False, do_sample=False,
                use_cache=True, num_beams=1, extractor="visible_conclusion_letter_v1",
                gpu=args.gpu, device=torch.cuda.get_device_name(), host=socket.gethostname(),
                packages={p:importlib.metadata.version(p) for p in ("torch","transformers","peft")},
                argv=sys.argv)
    if manifest_path.exists():
        if json.loads(manifest_path.read_bytes()) != spec:
            raise ValueError("Existing outputs belong to a different invocation")
    else:
        with manifest_path.open("x", encoding="utf8") as out:
            json.dump(spec, out, indent=2)
    existing = lines(args.output) if args.output.exists() else []
    done = {(r["dataset"], r["qid"], r["method"]) for r in existing}
    if len(existing) != len(done):
        raise ValueError("Duplicate existing responses")
    torch.set_num_threads(2)
    torch.manual_seed(42)
    tok = AutoTokenizer.from_pretrained(base, local_files_only=True, padding_side="left")
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(base, local_files_only=True, dtype=torch.bfloat16,
                                                 attn_implementation="sdpa").to("cuda").eval()
    if args.mode == "adapted":
        model.model = PeftModel.from_pretrained(model.model, str(kev), is_trainable=False)
        with safe_open(kev / "adapter_model.safetensors", framework="pt") as archive:
            if set(get_peft_model_state_dict(model.model)) != set(archive.keys()):
                raise ValueError("Released adapter tensor coverage does not match loaded backbone")
    model.eval()
    eos = model.generation_config.eos_token_id
    eos_ids = set(eos if isinstance(eos, list) else [eos])
    settings = dict(do_sample=False, num_beams=1, use_cache=True, pad_token_id=tok.pad_token_id)
    with torch.inference_mode(), args.output.open("a", encoding="utf8", newline="\n") as out:
        warm = tok("Warm-up. Answer:", return_tensors="pt", add_special_tokens=False).to("cuda")
        model.generate(**warm, max_new_tokens=3, **settings)
        torch.cuda.synchronize()
        stages = ("E1", "E2", "E2-CoT") if args.mode == "base" else ("E3", "E4")
        for method in stages:
            scoring = method in {"E1", "E3"}
            todo = [r for r in rows if (r["dataset"], r["qid"], method) not in done]
            todo.sort(key=lambda r: len(render(r)))
            # Batch of one for the first (shortest) prompt; all score timings are also single-query.
            chunks = [todo[:1]] if todo else []
            width = 1 if scoring else args.batch
            chunks.extend(todo[i:i+width] for i in range(1, len(todo), width))
            for group in chunks:
                prompts = [render(r, method == "E2-CoT") for r in group]
                torch.cuda.reset_peak_memory_stats()
                torch.cuda.synchronize()
                start = time.perf_counter()
                packed = tok(prompts, add_special_tokens=False, padding=True, return_tensors="pt").to("cuda")
                prefix_len = packed.input_ids.shape[1]
                lengths = packed.attention_mask.sum(-1).tolist()
                if scoring:
                    full_logits = model(**packed, logits_to_keep=1, use_cache=False).logits[0,-1].float()
                    letters = codes(group[0])
                    pids = packed.input_ids[0].tolist()
                    continuations = {}
                    for prefix in (" ", "", "\n"):
                        seqs = [tok.encode(prompts[0] + prefix + letter, add_special_tokens=False)
                                for letter in letters]
                        continuations[repr(prefix)] = [
                            seq[len(pids):] if seq[:len(pids)] == pids else None for seq in seqs]
                    selected = continuations[repr(" ")]
                    if any(ids is None or len(ids) != 1 for ids in selected):
                        raise ValueError("Letter is not a single validated next token")
                    tids = [ids[0] for ids in selected]
                    assert len(set(tids)) == len(tids)
                    logits = full_logits[tids]
                    values = logits.tolist()
                    logprobs = full_logits.log_softmax(-1)[tids]
                    records = [dict(prediction=list(letters.values())[logits.argmax().item()],
                        logits=dict(zip(letters.values(), values)), probabilities=dict(zip(letters.values(), logits.softmax(-1).tolist())),
                        vocabulary_logprobs=dict(zip(letters.values(), logprobs.tolist())), candidate_mass=logprobs.exp().sum().item(),
                        vocabulary_top_token=int(full_logits.argmax()), continuation_token_ids=continuations, output_tokens=0,
                        forwards=1)]
                    batch_forwards=1
                else:
                    generated = model.generate(**packed, max_new_tokens=args.limit, **settings)[:, prefix_len:].tolist()
                    batch_forwards=len(generated[0])
                    records=[]
                    for item, ids in zip(group, generated):
                        end = next((i for i,t in enumerate(ids) if t in eos_ids), None)
                        out_ids = ids[:end+1] if end is not None else ids
                        text = tok.decode(out_ids, skip_special_tokens=True)
                        pred, rule = parse_answer(text, item)
                        records.append(dict(prediction=pred, extraction=rule, completion=text, completion_ids=out_ids,
                            ended_with_eos=end is not None, output_tokens=len(out_ids), forwards=len(out_ids)))
                torch.cuda.synchronize()
                elapsed = time.perf_counter() - start
                for row, prompt, length, rec in zip(group, prompts, lengths, records):
                    rec.update(dataset=row["dataset"], qid=row["qid"], method=method, split=row["split"],
                               order=[c["id"] for c in row["candidates"]], letter_to_id=codes(row),
                               prompt=prompt, prompt_sha256=hashlib.sha256(prompt.encode()).hexdigest(),
                               input_tokens=length, seconds=elapsed/len(group), batch_seconds=elapsed,
                               batch_size=len(group), batch_forwards=batch_forwards, padded_input_width=prefix_len,
                               peak_cuda_allocated_bytes=torch.cuda.max_memory_allocated(), api_calls=1,
                               max_new_tokens=args.limit if not scoring else 0)
                    out.write(json.dumps(rec, ensure_ascii=False, allow_nan=False)+"\n")
                out.flush()
                print(method, len(group), group[0]["qid"], round(elapsed,2), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "panel", "weights", "output"):
        p.add_argument("--"+name, type=Path, required=True)
    p.add_argument("--gpu", type=int, required=True)
    p.add_argument("--mode", choices=("base", "adapted"), required=True)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--limit", type=int, default=640)
    run(p.parse_args())
