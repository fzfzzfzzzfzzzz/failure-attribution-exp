"""Score frozen candidate-deletion pilot inputs with the released native Kev-4B."""

import argparse
from contextlib import ExitStack
import hashlib
from importlib.metadata import version
import json
import math
import os
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
REVISION = "6cfce5c2fa4b4bd64026336ab649c5ca78857d52"
BASE_REVISION = "1001bb4d826a52d1f399e183466143f4da7b741b"
WEIGHTS = {
    "head.pt": "dd633435998ecc751ac538717a3742e32149500fabf7d7276287dbf0693f347c",
    "adapter_model.safetensors": "90e817356246e7f18bfa7ca3d31794cd4fbeb3332a66a84cb51d9ceae925f2b2",
}
P_ARMS = ("P_blank", "P_unused")


def file_hash(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def atomic_write(path, text):
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("w", encoding="utf-8", newline="\n") as stream:
        stream.write(text)
        stream.flush()
        os.fsync(stream.fileno())
    tmp.replace(path)


def read_rows(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def check_input(item):
    menu, drops, placeholders = item["criteria"], item["drop_ids"], item["placeholders"]
    if (len(menu) < 2 or not drops or len(set(drops)) != len(drops) or not set(drops) <= menu.keys()
            or set(drops) != placeholders.keys() or type(item["repeat_full"]) is not bool):
        raise ValueError(f"Invalid menu or deletion plan for {item['dataset']}/{item['id']}")
    for drop in drops:
        alternatives = placeholders[drop]
        if set(alternatives) != set(P_ARMS) or len({menu[drop], *alternatives.values()}) != 3:
            raise ValueError(f"Expected two distinct placeholder descriptions for {drop}")


def expected_calls(item):
    last = next(reversed(item["criteria"]))
    return 1 + int(item["repeat_full"]) + sum(3 + int(drop != last) for drop in item["drop_ids"])


def score_item(item, evaluate):
    menu = item["criteria"]
    full, full_enc = evaluate(item, menu)
    deleted = {}
    calls = 1
    for drop in item["drop_ids"]:
        keep = {k: v for k, v in menu.items() if k != drop}
        d, d_enc = evaluate(item, keep)
        calls += 1
        arms = {"D": d}
        for family in P_ARMS:
            placeholder = dict(menu)
            placeholder[drop] = item["placeholders"][drop][family]
            scores, p_enc = evaluate(item, placeholder)
            # Check every surviving endpoint and the final decision position.
            if p_enc["opt_idx"] != full_enc["opt_idx"] or p_enc["decide_idx"] != full_enc["decide_idx"]:
                raise ValueError(f"Placeholder token lengths differ for {item['id']}/{drop}/{family}")
            arms[family] = scores
            calls += 1
        if drop == next(reversed(menu)):
            tail, tail_enc = full, full_enc
        else:
            tail, tail_enc = evaluate(item, {**keep, drop: menu[drop]})
            calls += 1
        prefix_length = d_enc["decide_idx"][0]
        if (tail_enc["ids"][:prefix_length] != d_enc["ids"][:prefix_length]
                or tail_enc["pos"][:prefix_length] != d_enc["pos"][:prefix_length]
                or tail_enc["decide_idx"] != full_enc["decide_idx"]):
            raise ValueError(f"Tail prefix or menu size changed for {item['id']}/{drop}")
        arms["T_full"] = tail
        deleted[drop] = arms
    repeat = None
    if item["repeat_full"]:
        repeat, _ = evaluate(item, menu)
        calls += 1
    assert calls == expected_calls(item)
    return dict(dataset=item["dataset"], id=item["id"], full=full, repeat=repeat, deleted=deleted, calls=calls)


def native_evaluator(tok, model, stack):
    import torch
    from kev.api import SystemOneRequest, to_record
    from kev.model import admit

    captured = []

    def capture(module, inputs, output):
        captured.append(output.detach().float().cpu().flatten())

    stack.callback(model.head.register_forward_hook(capture).remove)

    def evaluate(item, menu):
        question = dict(type="choice", instructions=item["instructions"], criteria=menu)
        req = SystemOneRequest(model="kev-4b", state=item["state"], questions={item["question_id"]: question})
        record, metadata = to_record(req)
        enc = admit(model, tok, record, truncate=False)
        if enc["state_truncated"] or enc["state_tokens"] != enc["seg"].count(0) or metadata[0]["keys"] != list(menu):
            raise ValueError("Native tokenizer changed the state or candidate mapping")
        captured.clear()
        with torch.inference_mode():
            probabilities, _ = model.probs_batch([enc], [None], [False])
        if len(captured) != 1:
            raise ValueError("Expected one native pointer-head forward per request")
        logits = captured.pop()
        probs = probabilities[0][0].flatten().float().cpu()
        if (logits.numel() != len(menu) or not logits.isfinite().all()
                or not torch.allclose(logits.softmax(0), probs, atol=1e-7, rtol=1e-6)):
            raise ValueError("Captured logits do not reproduce the native probabilities")
        return dict(zip(menu, logits.tolist(), strict=True)), enc

    return evaluate


def check_saved(row, item):
    menu = list(item["criteria"])
    if ((row["dataset"], row["id"]) != (item["dataset"], item["id"]) or row["calls"] != expected_calls(item)
            or list(row["deleted"]) != item["drop_ids"] or (row["repeat"] is not None) != item["repeat_full"]):
        raise ValueError("Archived result differs from the frozen input")
    maps = [(row["full"], menu)]
    if row["repeat"] is not None:
        maps.append((row["repeat"], menu))
    for drop, arms in row["deleted"].items():
        keep = [k for k in menu if k != drop]
        assert set(arms) == {"D", *P_ARMS, "T_full"}
        maps.extend(((arms["D"], keep), (arms["T_full"], keep + [drop])))
        maps.extend((arms[arm], menu) for arm in P_ARMS)
    if any(list(scores) != keys or not all(map(math.isfinite, scores.values())) for scores, keys in maps):
        raise ValueError("Archived logits differ from the planned candidate order")


def run(args):
    import fcntl

    if not 0 <= args.index < args.shards:
        raise ValueError("Use 0 <= index < shards")
    items = read_rows(args.input)
    if len({(r["dataset"], r["id"]) for r in items}) != len(items):
        raise ValueError("Duplicate dataset and item ID")
    selected = items[args.index::args.shards]
    for item in selected:
        check_input(item)
    cache = ROOT / ".cache/huggingface"
    os.environ.setdefault("HF_HOME", str(cache))
    os.environ.setdefault("HF_HUB_CACHE", str(Path(os.environ["HF_HOME"]) / "hub"))
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", KEV_DTYPE="bf16", KEV_BACKEND="torch",
                      KEV_FUSED="0", KEV_MERGE="0", KEV_CUDA_GRAPHS="0", KEV_TEMPERATURE="1.0",
                      KEV_PREFIX_CACHE="0", KEV_DATE_FACTS="0", KEV_MAX_BATCH="1", KEV_LORA_SCALE="1")
    sys.path.insert(0, str(ROOT / "vendor/kev"))
    import torch
    from kev import api, checkpoint, model as model_module

    weights = args.checkpoint or Path(os.environ["HF_HUB_CACHE"]) / "models--jaredpalmer--kev-4b/snapshots" / REVISION
    if {name: file_hash(weights / name) for name in WEIGHTS} != WEIGHTS:
        raise ValueError("Checkpoint differs from released Kev-4B")
    device = torch.device(args.device)
    if device.type != "cuda":
        raise ValueError("The frozen pilot uses CUDA BF16")
    if device.index is not None:
        torch.cuda.set_device(device)
    torch.set_num_threads(3)
    torch.manual_seed(42)
    identity = dict(input_sha256=file_hash(args.input), runner_sha256=file_hash(Path(__file__)),
                    model_revision=REVISION, base_revision=BASE_REVISION, weights_sha256=WEIGHTS,
                    kev_sha256={m.__name__: file_hash(Path(m.__file__)) for m in (api, checkpoint, model_module)},
                    device=torch.cuda.get_device_name(device), torch=torch.__version__, cuda=torch.version.cuda,
                    transformers=version("transformers"), peft=version("peft"), precision="BF16 backbone, FP32 pointer",
                    shards=args.shards, index=args.index, n_items=len(selected), expected_calls=sum(map(expected_calls, selected)))
    output = args.output
    output.parent.mkdir(parents=True, exist_ok=True)
    manifest = output.with_suffix(output.suffix + ".manifest.json")
    with ExitStack() as stack:
        lock = stack.enter_context(output.with_suffix(output.suffix + ".lock").open("a"))
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if manifest.exists():
            if json.loads(manifest.read_text(encoding="utf-8")) != identity:
                raise ValueError("The output manifest belongs to a different specification or runtime")
        elif output.exists():
            raise ValueError("Existing output has no matching run manifest")
        else:
            atomic_write(manifest, json.dumps(identity, indent=2) + "\n")
        saved = read_rows(output) if output.exists() else []
        if len(saved) > len(selected):
            raise ValueError("Output contains more rows than assigned to this shard")
        for row, item in zip(saved, selected):
            check_saved(row, item)
        if len(saved) == len(selected):
            if not output.exists():
                atomic_write(output, "")
            return
        ckpt = checkpoint.Checkpoint(str(weights))
        if ckpt.meta.base_revision != BASE_REVISION:
            raise ValueError("Unexpected base model revision")
        tok, model = ckpt.load(str(device), checkpoint.LoadOptions.from_env())
        if (model.training or not model.hybrid or model.option_isolation or model.head.temperature != 1
                or next(model.lm.parameters()).dtype != torch.bfloat16 or model.head.q.weight.dtype != torch.float32):
            raise ValueError("Unexpected native scoring configuration")
        evaluate = native_evaluator(tok, model, stack)
        lines = [json.dumps(r, ensure_ascii=False, allow_nan=False) for r in saved]
        for item in selected[len(saved):]:
            row = score_item(item, evaluate)
            check_saved(row, item)
            lines.append(json.dumps(row, ensure_ascii=False, allow_nan=False))
            atomic_write(output, "\n".join(lines) + "\n")
            print(f"{len(lines)}/{len(selected)} {row['dataset']}/{row['id']} {row['calls']} calls", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="Exclusive result JSONL path for this shard")
    parser.add_argument("--checkpoint", type=Path, help="Local snapshot of released Kev-4B")
    parser.add_argument("--device", default="cuda", help="Visible CUDA device, e.g. cuda:0")
    parser.add_argument("--shards", type=int, default=1)
    parser.add_argument("--index", type=int, default=0)
    run(parser.parse_args())
