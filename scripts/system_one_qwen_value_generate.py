"""Frozen zero-shot, worked-generation arm on the blinded six-number KEV panel."""

import argparse
import hashlib
import json
import os
import re
import time
from collections import defaultdict
from pathlib import Path

from qwen_base_candidate_flip import REPO, REVISION, ROOT, SNAPSHOT, check_exclusive, file_hash, verify


PUBLIC = ROOT / "results/system_one_native_value_choice_20261203/design/public.jsonl"
PUBLIC_SHA = "762993b67d2097dd799ccd7373f1c955c5d735e3d00ba64aac0d65b29f513a52"
DEST = ROOT / "results/system_one_qwen_value_choice_20261203/online_generate"
SUFFIX = ('\nShow a brief calculation, then write the chosen letter on a separate line '
          'in the form "Final answer: X".\nSolution:')
LINE = re.compile(r"^[^\S\r\n]*Final answer:[^\S\r\n]*([A-F])\.?[^\S\r\n]*(?=\r?$)", re.I | re.M)
LIMIT = 256
N_SHARDS = 4
BATCH = 12


def parse_final_line(text):
    match = LINE.search(text)
    return match.group(1).upper() if match else None


def render(row):
    options = "\n".join(c["id"] + ". " + c["text"] for c in row["candidates"])
    return row["instruction"] + "\n\nQuestion: " + row["evidence"] + "\nChoices:\n" + options + SUFFIX


def rows(path):
    return [json.loads(line) for line in path.read_bytes().splitlines() if line]


def panel():
    if file_hash(PUBLIC) != PUBLIC_SHA:
        raise ValueError("Mismatch with the frozen public panel")
    data = rows(PUBLIC)
    if len(data) != 384 or len({r["opaque_id"] for r in data}) != len(data):
        raise ValueError("Incomplete or repeated panel")
    for row in data:
        if set(row) != {"opaque_id", "instruction", "evidence", "question_id", "candidates"}:
            raise ValueError("Unexpected public fields")
        if [c["id"] for c in row["candidates"]] != list("ABCDEF") or any(
            set(c) != {"id", "text"} for c in row["candidates"]
        ):
            raise ValueError("Changed public menu")
    return data


def write_json(path, obj):
    with path.open("x", encoding="utf8", newline="\n") as stream:
        json.dump(obj, stream, indent=2, ensure_ascii=False)
        stream.write("\n")


def jobs(data, tok):
    by_length = defaultdict(list)
    for row in data:
        ids = tok.encode(render(row), add_special_tokens=False)
        by_length[len(ids)].append((row, ids))
    groups = []
    for length in sorted(by_length):
        bucket = by_length[length]
        groups.extend(bucket[i:i+BATCH] for i in range(0, len(bucket), BATCH))
    return groups


def freeze():
    return dict(model=REPO, revision=REVISION, model_loader="AutoModelForCausalLM", adapter=None,
                dtype="bfloat16", attention="sdpa", chat_template=False, add_special_tokens=False,
                generation_suffix=SUFFIX, do_sample=False, num_beams=1, max_new_tokens=LIMIT,
                parser=LINE.pattern, parser_flags="IGNORECASE|MULTILINE",
                stop="First complete canonical answer line followed by LF, model EOS, or token limit.",
                cap_definition="n_generated_tokens == max_new_tokens, independent of stop reason.",
                batching="Group by exact input token count without padding; distribute batches round-robin.",
                maximum_batch_size=BATCH, shard_count=N_SHARDS, public_sha256=PUBLIC_SHA,
                script_sha256=file_hash(Path(__file__)))


def run(shard, gpu):
    if shard not in range(N_SHARDS):
        raise ValueError("Unknown shard")
    os.environ.update(CUDA_VISIBLE_DEVICES=str(gpu), HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
                      TOKENIZERS_PARALLELISM="false", OMP_NUM_THREADS="2")
    import torch
    import transformers
    from transformers import AutoModelForCausalLM, AutoTokenizer, StoppingCriteria, StoppingCriteriaList

    data = panel()
    DEST.mkdir(parents=True, exist_ok=True)
    check_exclusive(gpu, "start")
    digests = verify()
    torch.set_num_threads(2)
    torch.manual_seed(42)
    tok = AutoTokenizer.from_pretrained(SNAPSHOT, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        SNAPSHOT, dtype=torch.bfloat16, local_files_only=True, attn_implementation="sdpa"
    ).eval().to("cuda")
    if any("lora_" in name for name, _ in model.named_parameters()):
        raise ValueError("Unexpected adapter")
    eos = model.generation_config.eos_token_id
    eos_ids = set(eos if isinstance(eos, list) else [eos])
    pad = tok.pad_token_id if tok.pad_token_id is not None else min(eos_ids)
    groups = jobs(data, tok)[shard::N_SHARDS]
    expected = [row["opaque_id"] for group in groups for row, _ in group]
    info = dict(**freeze(), model_class=type(model).__name__, weights_sha256=digests, physical_gpu=gpu,
                gpu_name=torch.cuda.get_device_name(), shard=shard, expected_ids=expected,
                torch=str(torch.__version__), transformers=transformers.__version__, eos_ids=sorted(eos_ids),
                pad_id=pad, seed=42)
    meta = DEST / f"shard{shard}.json"
    if not meta.exists():
        write_json(meta, info)
    elif json.loads(meta.read_bytes()) != info:
        raise ValueError("Existing shard has a different protocol")
    output = DEST / f"shard{shard}.jsonl"
    prior = rows(output) if output.exists() else []
    done = {r["opaque_id"] for r in prior}
    if len(done) != len(prior) or not done.issubset(expected):
        raise ValueError("Inconsistent existing outputs")

    class AnswerLineStop(StoppingCriteria):
        def __init__(self, width, batch):
            self.width = width
            self.ends = [None] * batch

        def __call__(self, input_ids, scores, **kwargs):
            last_ids = input_ids[:, -1].tolist()
            for i, last_id in enumerate(last_ids):
                if self.ends[i] is not None:
                    continue
                if last_id in eos_ids:
                    self.ends[i] = ("eos", input_ids.shape[1] - self.width)
                    continue
                if last_id not in newline_token:
                    newline_token[last_id] = "\n" in tok.decode([last_id], clean_up_tokenization_spaces=False)
                if newline_token[last_id]:
                    text = tok.decode(input_ids[i, self.width:].tolist(), skip_special_tokens=True,
                                      clean_up_tokenization_spaces=False)
                    if parse_final_line(text.rsplit("\n", 1)[0]) is not None:
                        self.ends[i] = ("answer_line", input_ids.shape[1] - self.width)
            return torch.tensor([end is not None for end in self.ends], device=input_ids.device)

    newline_token = {}
    gen_args = dict(do_sample=False, num_beams=1, use_cache=True, pad_token_id=pad)
    with torch.inference_mode(), output.open("a", encoding="utf8", newline="\n") as stream:
        warm = tok("Warm-up. Answer:", return_tensors="pt", add_special_tokens=False).to("cuda")
        model.generate(**warm, max_new_tokens=2, **gen_args)
        for index, group in enumerate(groups):
            remaining = [(r, ids) for r, ids in group if r["opaque_id"] not in done]
            if not remaining:
                continue
            if len(remaining) != len(group):
                raise ValueError("Partially saved batch requires repair before resuming")
            input_ids = torch.tensor([ids for _, ids in group], device="cuda")
            width = input_ids.shape[1]
            stop = AnswerLineStop(width, len(group))
            torch.cuda.synchronize()
            start = time.perf_counter()
            generated = model.generate(input_ids=input_ids, attention_mask=torch.ones_like(input_ids),
                                       max_new_tokens=LIMIT, stopping_criteria=StoppingCriteriaList([stop]), **gen_args)
            torch.cuda.synchronize()
            seconds = time.perf_counter() - start
            output_ids = generated[:, width:].tolist()
            for i, (row, ids) in enumerate(group):
                reason, length = stop.ends[i] or ("length", len(output_ids[i]))
                tokens = output_ids[i][:length]
                completion = tok.decode(tokens, skip_special_tokens=True, clean_up_tokenization_spaces=False)
                rec = dict(opaque_id=row["opaque_id"], prompt=render(row), prompt_ids=ids,
                           prompt_sha256=hashlib.sha256(render(row).encode()).hexdigest(),
                           completion=completion, completion_ids=tokens,
                           predicted_option=parse_final_line(completion), n_generated_tokens=length,
                           stop_reason=reason, hit_length_cap=(length == LIMIT), input_tokens=width,
                           shard=shard, batch_index=index, batch_size=len(group),
                           batch_generated_steps=len(output_ids[i]), batch_seconds=seconds,
                           amortized_seconds=seconds / len(group))
                stream.write(json.dumps(rec, ensure_ascii=False) + "\n")
            stream.flush()
            print(f"shard={shard} batch={index+1}/{len(groups)} size={len(group)} seconds={seconds:.2f}", flush=True)


def collect():
    expected = {r["opaque_id"]: r for r in panel()}
    records, manifests = {}, []
    for shard in range(N_SHARDS):
        meta = json.loads((DEST / f"shard{shard}.json").read_bytes())
        if any(meta[key] != value for key, value in freeze().items()) or meta["shard"] != shard:
            raise ValueError("Inconsistent generation provenance")
        manifests.append(meta)
        part = rows(DEST / f"shard{shard}.jsonl")
        if [row["opaque_id"] for row in part] != meta["expected_ids"]:
            raise ValueError("Incomplete generation shard")
        for row in part:
            qid = row["opaque_id"]
            if (qid in records or row["prompt"] != render(expected[qid]) or row["predicted_option"] !=
                    parse_final_line(row["completion"]) or row["n_generated_tokens"] != len(row["completion_ids"]) or
                    row["n_generated_tokens"] > LIMIT):
                raise ValueError("Invalid generated endpoint")
            records[qid] = row
    if records.keys() != expected.keys():
        raise ValueError("Missing public endpoints")
    out = DEST / "predictions.jsonl"
    with out.open("x", encoding="utf8", newline="\n") as stream:
        for qid in expected:
            stream.write(json.dumps(records[qid], ensure_ascii=False) + "\n")
    meta = dict(**freeze(), records=len(records), predictions_sha256=file_hash(out),
                physical_gpus=[m["physical_gpu"] for m in manifests], model_class=manifests[0]["model_class"],
                weights_sha256=manifests[0]["weights_sha256"], packages={k: manifests[0][k] for k in ["torch", "transformers"]},
                shard_files={p.name:file_hash(p) for p in sorted(DEST.glob("shard*.json*"))})
    write_json(DEST / "manifest.json", meta)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--collect", action="store_true")
    parser.add_argument("--shard", type=int)
    parser.add_argument("--gpu", type=int)
    args = parser.parse_args()
    if args.collect:
        collect()
    elif args.shard is not None and args.gpu is not None:
        run(args.shard, args.gpu)
    else:
        parser.error("Provide --collect or both --shard and --gpu")
