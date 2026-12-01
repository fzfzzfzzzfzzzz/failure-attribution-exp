"""Check the cached hybrid scorer before running the 300-question benchmark."""
from contextlib import ExitStack
import fcntl
import json
import os
from pathlib import Path
import sys

from kev_mcq_deletion_run import INSTRUCTION, REVISION, Scorer, digest, read_jsonl


def main():
    root = Path(__file__).resolve().parents[1]
    gpu = int(sys.argv[1]) if len(sys.argv) > 1 else 7
    cache = root / ".cache/huggingface"
    os.environ.update(CUDA_VISIBLE_DEVICES=str(gpu), HF_HOME=str(cache), HF_HUB_CACHE=str(cache/"hub"),
                      TRANSFORMERS_OFFLINE="1", HF_HUB_OFFLINE="1", OMP_NUM_THREADS="2", KEV_DTYPE="fp32",
                      KEV_BACKEND="torch", KEV_FUSED="0", KEV_MERGE="0", KEV_CUDA_GRAPHS="0",
                      KEV_TEMPERATURE="1.0", KEV_PREFIX_CACHE="0", KEV_DATE_FACTS="0", KEV_MAX_BATCH="1")
    sys.path.insert(0, str(root/"vendor/kev"))
    import torch
    from kev.api import SystemOneRequest, to_record
    from kev.checkpoint import Checkpoint, LoadOptions
    from kev.model import admit
    from kev_liu_tree import Prepared, TreeScorer

    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    data = root/"data/processed/kev_mcq_deletion/validation_sample.jsonl"
    item = next(r for r in read_jsonl(data) if r["id"] == "7-41")
    menu = {c["label"]: c["text"] for c in item["choices"]}
    keys = list(menu)
    def delta(a, b):
        return (torch.as_tensor(a, device="cpu") - torch.as_tensor(b, device="cpu")).abs().max().item()
    with (root/f".cache/p2_gpu{gpu}.lock").open("a") as lock, ExitStack() as stack, torch.inference_mode():
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        ck = cache/"hub/models--jaredpalmer--kev-4b/snapshots"/REVISION
        tok, model = Checkpoint(str(ck)).load("cuda", LoadOptions.from_env())
        tree = TreeScorer(tok, model)
        native = Scorer(tok, model, stack)
        p = tree.prepare(item["question"], menu)
        reduced = [k for k in keys if k != "C"]
        trials = [keys, keys[::-1], reduced, [keys[0]]]
        full, reverse, drop, single = tree.evaluate(p, trials, diagnostics=True)
        single_ref, single_q, single_k = native.evaluate(item["question"], {keys[0]:menu[keys[0]]})
        serial_ref, serial_q, serial_k = native.evaluate(item["question"], menu)
        # One physical branch now contains every option in serial order, to compare
        # the optimized token-at-a-time readout against Kev's ordinary serial inference.
        request = SystemOneRequest(model="kev-4b", state=item["question"], questions={
            "answer": {"type":"choice", "instructions":INSTRUCTION, "criteria":menu}})
        enc = admit(model, tok, to_record(request)[0])
        tokens = torch.tensor([enc["ids"][:-1]], device=tree.device)
        output = model.lm(input_ids=tokens, use_cache=True)
        cache_obj = output.past_key_values
        serialized = []
        for i,layer in enumerate(tree.trunk.layers):
            if layer.block_type == "full_attention":
                serialized.append((cache_obj.layers[i].keys, cache_obj.layers[i].values))
            else:
                serialized.append((cache_obj.get_conv_state(i, state_idx=0), cache_obj.get_recurrent_state(i, state_idx=0)))
        options = output.last_hidden_state[0, enc["opt_idx"][0]]
        serial = Prepared(("all",), p.prefix_length, [range(p.prefix_length, len(enc["ids"])-1)],
                          p.decide_id, options[:1], serialized)
        row, = tree.evaluate(serial, [["all"]], diagnostics=True)
        serial_keys = model.head.k(options).cpu()
        serial_z = (serial_keys @ torch.tensor(row["q"])) * model.head.scale
        exact_full, = tree.evaluate(p, [keys], diagnostics=True)
        independently_reversed, = tree.evaluate(tree.prepare(item["question"], dict(reversed(menu.items()))),
                                                [keys[::-1]], diagnostics=True)
        rz = lambda entry, labels: [entry["logits"][k] for k in labels]
        rk = lambda entry, labels: [entry["k"][k] for k in labels]
        errors = dict(
            singleton_native_z_q_k=[delta(rz(single, keys[:1]), rz(single_ref, keys[:1])),
                                    delta(single["q"],single_q.cpu()), delta(rk(single,keys[:1]),single_k.cpu())],
            serial_native_z_q_k=[delta(serial_z, rz(serial_ref,keys)), delta(row["q"],serial_q.cpu()),
                                 delta(serial_keys,serial_k.cpu())],
            reverse_z_q_k=[delta(rz(full,keys),rz(reverse,keys)),delta(full["q"],reverse["q"]),
                           delta(rk(full,keys),rk(reverse,keys))],
            independent_reverse_z_q_k=[delta(rz(full,keys),rz(independently_reversed,keys)),
                                       delta(full["q"],independently_reversed["q"]),
                                       delta(rk(full,keys),rk(independently_reversed,keys))],
            batch_logit_delta=delta(rz(full,keys),rz(exact_full,keys)),
            deleted_retained_k_delta=delta(rk(full,reduced),rk(drop,reduced)),
            deleted_q_delta=delta(full["q"],drop["q"]))
        for name, val in errors.items():
            if name != "deleted_q_delta":
                assert max(val if isinstance(val,list) else [val]) < 0.005, (name,val)
        assert errors["deleted_q_delta"] > 0.001
        result = dict(case=item["id"],gold=item["answerKey"],removed="C", errors=errors,
                      source=digest(Path(__file__).with_name("kev_liu_tree.py")), inputs=digest(data),
                      native=serial_ref["logits"], tree=full["logits"], tree_reduced=drop["logits"])
        path = root/"results/kev_liu_tree_mcq/cached_preflight.json"
        path.parent.mkdir(parents=True,exist_ok=True)
        path.write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
        print(json.dumps(result),flush=True)


if __name__ == "__main__":
    main()
