"""Measure one versus two applications of the exact same frozen D3 M4 state update."""
import argparse
from collections import defaultdict
from contextlib import ExitStack
from copy import deepcopy
from dataclasses import replace
import hashlib
import json
import math
import os
from pathlib import Path
import random
import sys
import time

from system_one_d46_run import dump, key, sha


PUBLIC = "85b25260231f0eec3e4a7398f5df96315b7e480ce36ff716573f44d662dca2a7"
HEAD = "b99d722764ee6d9afc4d2ea65e0e7fdc698e2df883884076c5758b5975fdb054"


def write_new(path, value):
    with path.open("x", encoding="utf-8") as handle:
        handle.write(dump(value) + "\n")


def main(args):
    if sha(args.public) != PUBLIC or sha(args.head) != HEAD:
        raise ValueError("Frozen panel or deployed M4 seed 101 weights do not match")
    os.environ.update(CUDA_VISIBLE_DEVICES=str(args.gpu), OMP_NUM_THREADS="2")
    from system_one_d123_features import Extractor, load, prepare
    from system_one_d123_benchmark import padded
    from system_one_d123_model import load_deployment
    import torch

    public = list(map(json.loads, args.public.read_bytes().splitlines()))
    assert len(public) == len({key(q) for q in public}) == 780
    assert not any(set(q) & {"answer", "gold", "state_values", "final_value", "gold_id"} for q in public)
    # Both variants receive the same requests, shuffled jointly before seeing any outputs.
    plan = [(i, k) for i in range(len(public)) for k in (1, 2)]
    random.Random(20261203).shuffle(plan)
    args.out.mkdir(parents=True, exist_ok=True)
    with ExitStack() as stack:
        tok, model, identity = load(args.gpu, stack)
        full = load_deployment(args.head, "cuda")
        assert full.model.spec.shared and full.model.spec.iterations == 2 and len(full.model.updates) == 1
        truncated = deepcopy(full)
        truncated.model.spec = replace(full.model.spec, iterations=1)
        assert all(torch.equal(p, truncated.state_dict()[name]) for name, p in full.state_dict().items())
        head = {1: truncated, 2: full}
        extractor = Extractor(model)

        def forward(q, k):
            torch.cuda.synchronize()
            start = time.perf_counter()
            menu = {c["id"]: c["text"] for c in q["candidates"]}
            it = prepare(q, tok, model)
            original, features, calls = extractor.run([it], "last")
            logits = head[k](*padded(features))[0, :len(menu)]
            values = logits.float().tolist()
            choice = list(menu)[values.index(max(values))]
            torch.cuda.synchronize()
            seconds = time.perf_counter() - start
            assert calls == 1 and len(values) == len(menu) and all(map(math.isfinite, values))
            return dict(model="Kev-4B", method="d3_k1_truncated" if k == 1 else "d3_k2", seed=101,
                        qid=q["qid"], task=q["task"], depth=q["depth"], remaining_depth=q["remaining_depth"],
                        cut=q["cut"], condition=q["condition"], order=list(menu), logits=values, prediction=choice,
                        native_logits=original[0].float().tolist(), seconds=seconds, tokens=len(it.enc["ids"]),
                        input_ids_sha256=hashlib.sha256(json.dumps(it.enc["ids"]).encode()).hexdigest(),
                        candidate_positions=it.enc["opt_idx"][0], decision_position=it.enc["decide_idx"][0])

        # Count realized recurrence on warm-up only, leaving timed forwards free of audit hooks.
        check = []
        for k in (1, 2):
            calls = []
            handle = head[k].model.updates[0].register_forward_hook(lambda m, a, o: calls.append(1))
            try:
                for condition in ("none", "oracle", "irrelevant"):
                    forward(next(q for q in public if q["condition"] == condition), k)
                    assert len(calls) == k
                    check.append(dict(condition=condition, requested=k, observed_updates=len(calls)))
                    calls.clear()
            finally:
                handle.remove()
        setup = dict(identity=identity, public_sha256=PUBLIC, head_sha256=HEAD, runner_sha256=sha(__file__),
                     sources={s:sha(sys.modules[s].__file__) for s in ("system_one_d46_run", "system_one_d123_features",
                         "system_one_d123_benchmark", "system_one_d123_model", "system_one_recovery_native")},
                     trained_iterations=2, measured_iterations=[1, 2], same_individual_weight_tensors=True,
                     truncation="One state update then the usual final readout. M4 was trained and selected "
                                "historically with two updates. The one-update execution is inference-time truncation.",
                     timing="Warm fresh serialization plus full forward and CPU decision, synchronized. "
                            "No file I/O or model load. Singleton runs, K1 and K2 randomly interleaved on one GPU.",
                     physical_batch=1, schedule_seed=20261203, raw_rows=len(public), measured_requests=len(plan),
                     warmup_update_counts=check)
        setup_file = args.out/"setup.json"
        if setup_file.exists():
            prior = json.loads(setup_file.read_bytes())
            # Load metadata reports contemporaneous free memory as well as immutable model identity.
            old_id, new_id = prior["identity"].copy(), dict(identity)
            old_device, new_device = old_id.pop("gpu"), new_id.pop("gpu")
            assert old_device.split(",")[0] == new_device.split(",")[0] and old_id == new_id
            assert {**prior, "identity": identity} == setup
        else:
            write_new(setup_file, setup)
        final = args.out/"predictions.jsonl"
        if final.exists():
            raise FileExistsError(final)
        pending = args.out/"requests.partial.jsonl"
        cached = [json.loads(s) for s in pending.read_bytes().splitlines()] if pending.exists() else []
        assert [(key(r), r["method"]) for r in cached] == [
            (key(public[i]), "d3_k1_truncated" if k == 1 else "d3_k2") for i, k in plan[:len(cached)]]
        with pending.open("a", encoding="utf-8") as stream:
            for idx, (i, k) in enumerate(plan[len(cached):], len(cached) + 1):
                r = forward(public[i], k)
                stream.write(dump(r) + "\n")
                stream.flush()
                cached.append(r)
                if idx % 100 == 0:
                    print(f"{idx}/{len(plan)}", flush=True)
    by_row = defaultdict(dict)
    for r in cached:
        by_row[key(r)][r["method"]] = r
    positions = defaultdict(set)
    pair_file = args.out/"predictions.pending"
    with pair_file.open("w", encoding="utf-8") as stream:
        for q in public:
            one, two = (by_row[key(q)][mode] for mode in ("d3_k1_truncated", "d3_k2"))
            for field in ("native_logits", "order", "tokens", "input_ids_sha256", "candidate_positions", "decision_position"):
                assert one[field] == two[field], (key(q), field)
            if q["condition"] != "none":
                positions[q["qid"], q["cut"]].add((one["tokens"], tuple(one["candidate_positions"]), one["decision_position"]))
            stream.write(dump(dict(one, paired_k2={f:two[f] for f in ("logits", "prediction", "seconds")})) + "\n")
    assert len(positions) == 220 and all(len(v) == 1 for v in positions.values())
    pair_file.rename(final)
    write_new(args.out/"complete.json", dict(rows=len(public), measured_requests=len(cached), sha256=sha(final),
              public_sha256=PUBLIC, matched_hinted_positions=len(positions), setup_sha256=sha(setup_file),
              two_round_predictions="Per-row paired_k2, using the unmodified deployed checkpoint."))
    print("Completed", len(cached), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu", type=int, required=True)
    parser.add_argument("--head", type=Path, required=True)
    parser.add_argument("--public", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    main(parser.parse_args())
