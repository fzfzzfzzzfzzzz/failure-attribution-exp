"""Run the same arithmetic item through the pretrained or post-trained checkpoint."""

import argparse
import hashlib
import json
import os
from pathlib import Path


def file_hash(path):
    digest = hashlib.sha256()
    with path.open("rb") as f:
        while block := f.read(8 * 1024 * 1024):
            digest.update(block)
    return digest.hexdigest()


def cases(item, mode):
    choices = item["choices"]
    menus = [("full_direct", choices)]
    if mode == "base":
        for drop in ["A", "B"]:
            menus.append(("drop_" + drop, [c for c in choices if c["id"] != drop]))
    for name, menu in menus + [("full_worked", choices)]:
        body = (item["instruction"] + "\n\nQuestion: " + item["question"]
                + "\nChoices:\n" + "\n".join(c["id"] + ". " + c["text"] for c in menu))
        if name == "full_worked":
            body += "\nShow your calculation and then give the final answer."
            yield name, body + ("\nSolution:" if mode == "base" else ""), [], 256
        else:
            body += "\nAnswer (one letter):" if mode == "base" else "\nAnswer with one letter."
            yield name, body, [c["id"] for c in menu], 32
    if mode == "base":
        yield ("number_worked", "Question: " + item["question"]
               + "\nShow your calculation and state the number.\nSolution:", [], 256)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("snapshot", "public", "weights", "output"):
        parser.add_argument("--" + arg, type=Path, required=True)
    parser.add_argument("--gpu", type=int, required=True)
    parser.add_argument("--mode", choices=["base", "chat"], default="base")
    parser.add_argument("--full-budget", type=int, help="Rerun the two original-menu prompts at this token budget")
    args = parser.parse_args()
    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    os.environ["HF_HUB_OFFLINE"] = "1"
    import torch
    import transformers
    from transformers import AutoTokenizer, Qwen3_5ForConditionalGeneration

    item = json.loads(args.public.read_text(encoding="utf-8"))
    metadata = json.loads(args.weights.read_text(encoding="utf-8"))
    if args.snapshot.name != metadata["revision"]:
        raise ValueError("Snapshot revision mismatch")
    actual = {k: file_hash(args.snapshot / k) for k in metadata["sha256"]}
    if actual != metadata["sha256"]:
        raise ValueError("Weight digest mismatch")
    tok = AutoTokenizer.from_pretrained(args.snapshot, local_files_only=True)
    model = Qwen3_5ForConditionalGeneration.from_pretrained(
        args.snapshot, dtype=torch.bfloat16, attn_implementation="sdpa", local_files_only=True
    ).eval().to("cuda:0")
    eos = model.generation_config.eos_token_id
    eos_ids = set(eos if isinstance(eos, list) else [eos])
    results = {"model": metadata["repo"], "revision": metadata["revision"], "weight_sha256": actual,
               "model_class": type(model).__name__, "mode": args.mode, "gpu": torch.cuda.get_device_name(),
               "physical_gpu": args.gpu, "transformers": transformers.__version__, "torch": str(torch.__version__),
               "dtype": "bfloat16", "do_sample": False, "input_sha256": file_hash(args.public),
               "qid": item["qid"], "cases": []}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with torch.inference_mode():
        for name, body, letters, limit in cases(item, args.mode):
            if args.full_budget is not None:
                if name not in {"full_direct", "full_worked"}:
                    continue
                limit = args.full_budget
            prompt = body
            if args.mode == "chat":
                prompt = tok.apply_chat_template([{"role": "user", "content": body}], tokenize=False,
                                                 add_generation_prompt=True, enable_thinking=False)
            ids = tok.encode(prompt, add_special_tokens=False)
            inputs = torch.tensor([ids], device="cuda:0")
            mask = torch.ones_like(inputs)
            row = {"name": name, "prompt": prompt, "prompt_ids": ids, "max_new_tokens": limit}
            if letters and args.mode == "base":
                letter_ids = []
                for letter in letters:
                    extended = tok.encode(prompt + " " + letter, add_special_tokens=False)
                    if extended[:-1] != ids:
                        raise ValueError("Expected single-token letter continuation: " + letter)
                    letter_ids.append(extended[-1])
                logits = model(input_ids=inputs, attention_mask=mask, logits_to_keep=1,
                               use_cache=False).logits[0, -1].float()
                probs = logits[letter_ids].softmax(dim=0).tolist()
                row["letter_continuations"] = dict(zip(letters, letter_ids))
                row["within_menu_probs"] = dict(zip(letters, probs))
                row["top_letter"] = letters[probs.index(max(probs))]
            out = model.generate(input_ids=inputs, attention_mask=mask, max_new_tokens=limit,
                                 do_sample=False, num_beams=1, use_cache=True, pad_token_id=tok.eos_token_id)
            new_ids = out[0, len(ids):].tolist()
            row.update(completion=tok.decode(new_ids, skip_special_tokens=True),
                       completion_ids=new_ids, ended_with_eos=bool(new_ids and new_ids[-1] in eos_ids))
            results["cases"].append(row)
            print(name, repr(row["completion"][:140]), flush=True)
    tmp = args.output.with_suffix(".tmp")
    tmp.write_text(json.dumps(results, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    tmp.replace(args.output)


if __name__ == "__main__":
    main()
