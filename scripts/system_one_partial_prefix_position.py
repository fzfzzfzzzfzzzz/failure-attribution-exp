"""Move fixed, externally supplied token IDs across the menu on a single native KEV row."""
import argparse
from collections import Counter, defaultdict
from contextlib import ExitStack
import json
import os
from pathlib import Path
import random
import re
import sys
import time

from choice_response_models import open_model, sha
from system_one_partial_prefix_run import dump, ids_hash, key, lines, make_native, tensor_hash, validate


PROTOCOL = Path("configs/system_one_partial_prefix_position_20261203.json")
BASE = Path("results/system_one_partial_prefix_20261203")


def oracle_panel(tokenizer):
    path = Path("results/system_one_d123_20261202/oracle_dev/inputs.jsonl")
    groups = defaultdict(dict)
    for row in lines(path):
        assert not set(row) & {"gold", "answer", "answerKey", "state_values", "final_value"}
        arm = row["oracle_arm"]
        if arm in {"none", "true_late", "wrong_late"}:
            assert arm not in groups[key(row)]
            groups[key(row)][arm] = row
    assert len(groups) == 64
    panel = []
    for group in groups.values():
        original = group["none"]
        assert original["hint"] == "" and original["split"] == "dev"
        contents = {}
        for arm in ("true_late", "wrong_late"):
            row = group[arm]
            hint = row["hint"]
            assert re.fullmatch(r"\nIntermediate result: [A-Z] = [0-9]\.", hint)
            assert row["target_program_step"] in range(1, 8)
            assert row["evidence"] == original["evidence"] + hint
            assert row["candidates"] == original["candidates"] and row["instruction"] == original["instruction"]
            contents[arm] = tokenizer.encode(hint, add_special_tokens=False)
        assert group["true_late"]["target_program_step"] == group["wrong_late"]["target_program_step"]
        assert group["true_late"]["hint"][:-2] == group["wrong_late"]["hint"][:-2]
        assert contents["true_late"] != contents["wrong_late"]
        panel.append((original, contents, None))
    assert Counter(q["depth"] for q, _, _ in panel) == {4: 32, 8: 32}
    return panel, {"inputs": sha(path)}


def real_panel():
    folder = BASE / "blind/strict"
    old_protocol = Path("configs/system_one_partial_prefix_20261203.json")
    rows, index = validate(folder, json.loads(old_protocol.read_bytes()), "blind")
    panel = []
    for q in rows:
        r = index[key(q), 96]
        panel.append((q, {"own": r["own_ids"], "donor": r["donor_ids"]}, r["donor_qid"]))
    return panel, {"panel": sha(folder/"panel.jsonl"), "interventions": sha(folder/"interventions.jsonl")}


def insert_at(enc, site, extra, markers):
    from kev.model import OPT_NONE, SERVE_MAX_BRANCH

    opening, closing, decide = markers
    ids = enc["ids"]
    orig_d, = enc["decide_idx"]
    ends, = enc["opt_idx"]
    starts = [i for i, token in enumerate(ids) if token == opening]
    assert len(starts) == len(ends) and all(ids[e] == closing and s < e for s, e in zip(starts, ends))
    assert ids[orig_d] == decide and starts[0] > enc["state_tokens"]
    assert not enc["option_isolation"] and enc["pos"] == list(range(len(ids)))
    point = starts[0] if site == "pre_options" else orig_d
    assert site in ("native", "pre_options", "pre_decide") and (site != "native" or not extra)
    n = len(extra)
    def splice(old, middle):
        return old[:point] + middle + old[point:]
    physical = splice(ids, extra)
    assert len(physical) <= SERVE_MAX_BRANCH
    mapped = dict(enc, ids=physical, pos=list(range(len(physical))), seg=splice(enc["seg"], [1]*n),
                  opt=splice(enc["opt"], [OPT_NONE]*n), opt_idx=[[e+n if e >= point else e for e in ends]],
                  decide_idx=[orig_d+n])
    assert [physical[p] for p in mapped["opt_idx"][0]] == [closing] * len(ends)
    assert physical[mapped["decide_idx"][0]] == decide and physical[:point]+physical[point+n:] == ids
    mapped_start = starts[0]+(n if site == "pre_options" else 0)
    assert physical[mapped_start] == opening
    return mapped, point, starts[0], mapped_start


def run(args):
    import torch

    out = BASE / "position" / args.panel
    assert PROTOCOL.is_file()
    if out.exists():
        raise FileExistsError(out)
    with open_model("tree", root=Path.cwd(), gpu=args.gpu, dtype="bf16") as runner, ExitStack() as stack:
        from kev.model import SPECIAL

        model = runner.tree.model
        tok = runner.tok
        stack.enter_context(torch.inference_mode())
        assert not model.training and model.hybrid and not model.option_isolation
        panel, inputs = real_panel() if args.panel == "real" else oracle_panel(tok)
        markers = [tok.convert_tokens_to_ids(t) for t in SPECIAL[2:5]]
        specials = set(tok.all_special_ids) | set(tok.convert_tokens_to_ids(t) for t in SPECIAL)
        for _, contents, _ in panel:
            assert len(contents) == 2 and len({len(v) for v in contents.values()}) == 1
            assert all(isinstance(i, int) and 0 <= i < model.lm.config.vocab_size and i not in specials
                       for extra in contents.values() for i in extra)
        out.mkdir(parents=True, exist_ok=False)
        # These hooks retain references to the exact tensors used by native forward, without a second model call.
        taps = {}
        def observe_lm(mod, args, kwargs):
            assert "ids" not in taps and kwargs.get("past_key_values") is None
            taps["ids"] = kwargs["input_ids"]
            taps["positions"] = kwargs["position_ids"]
            taps["mask"] = kwargs["attention_mask"]
        def observe_keys(mod, args, result):
            assert "keys" not in taps
            taps["hidden"] = args[0]
            taps["keys"] = result
        stack.callback(model.lm.register_forward_pre_hook(observe_lm, with_kwargs=True).remove)
        stack.callback(model.head.k.register_forward_hook(observe_keys).remove)
        _, warm = make_native(panel[0][0], tok, model)
        model.forward(warm)
        torch.cuda.synchronize()
        dump(out/"settings.json", dict(protocol_sha=sha(PROTOCOL), protocol=json.loads(PROTOCOL.read_bytes()),
            inputs=inputs, code_sha=sha(Path(__file__)), args=sys.argv, model=runner.metadata,
            latency="Singleton serialization, insertion, official native full-row forward and CPU logits and softmax, after one warm-up, excludes teacher generation, hashing and persistence.",
            marker_ids=markers, sites=["native", "pre_options", "pre_decide"],
            keys="per-row projected native PointerHead keys, aligned to stable IDs in order, in candidate_keys.pt"))
        all_keys = {}
        dest = out/"predictions.jsonl"
        with dest.open("x", encoding="utf8") as f:
            for i, (q, contents, donor) in enumerate(panel):
                arms = [("native", "none")] + [(s, c) for s in ("pre_options", "pre_decide") for c in contents]
                random.Random(f"prefix-position-v1|{q['dataset']}|{q['qid']}").shuffle(arms)
                for site, condition in arms:
                    extra = contents.get(condition, [])
                    taps.clear()
                    torch.cuda.synchronize()
                    t0 = time.perf_counter()
                    order, original = make_native(q, tok, model)
                    enc, point, old_start, new_start = insert_at(original, site, extra, markers)
                    z, = model.forward(enc)
                    values = z.tolist()
                    probability = z.softmax(-1).tolist()
                    torch.cuda.synchronize()
                    seconds = time.perf_counter()-t0
                    assert taps["ids"].tolist() == [enc["ids"]] and taps["positions"].tolist() == [enc["pos"]]
                    assert taps["mask"].bool().all() and list(taps["keys"].shape) == [len(order), model.head.k.out_features]
                    pk = taps["keys"].cpu().contiguous()
                    k_id = f"{q['dataset']}|{q['qid']}|{site}|{condition}"
                    assert k_id not in all_keys
                    all_keys[k_id] = pk
                    row = dict(dataset=q["dataset"], qid=q["qid"], depth=q.get("depth"), condition=condition,
                        site=site, order=order, prediction=order[values.index(max(values))], donor_qid=donor,
                        logits=dict(zip(order, values, strict=True)), probabilities=dict(zip(order, probability, strict=True)),
                        native_ids=original["ids"], physical_ids=enc["ids"], extra_ids=extra,
                        native_ids_sha256=ids_hash(original["ids"]), physical_ids_sha256=ids_hash(enc["ids"]),
                        extra_ids_sha256=ids_hash(extra), original_first_option_position=old_start,
                        first_option_position=new_start, insertion_position=(point if site != "native" else None),
                        original_candidate_positions=original["opt_idx"][0], candidate_positions=enc["opt_idx"][0],
                        original_decision_position=original["decide_idx"][0], decision_position=enc["decide_idx"][0],
                        candidate_keys_id=k_id, candidate_keys_sha256=tensor_hash(pk), candidate_hidden_sha256=tensor_hash(taps["hidden"]),
                        input_tokens=len(enc["ids"]), realized_tokens=len(extra), forwards=1, seconds=seconds)
                    f.write(json.dumps(row, ensure_ascii=False, allow_nan=False)+"\n")
                f.flush()
                if i%16 == 0:
                    print("groups", i+1, len(panel), flush=True)
        keys_file = out/"candidate_keys.pt"
        torch.save(all_keys, keys_file)
        assert len(all_keys) == 5*len(panel)
        dump(out/"complete.json", dict(panel=args.panel,n=len(panel),rows=len(all_keys),reader_sha=sha(dest),
            keys_sha=sha(keys_file),inputs=inputs,settings_sha=sha(out/"settings.json"),protocol_sha=sha(PROTOCOL)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--panel", required=True, choices=("real", "oracle"))
    parser.add_argument("--gpu", required=True, type=int)
    args = parser.parse_args()
    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    run(args)
