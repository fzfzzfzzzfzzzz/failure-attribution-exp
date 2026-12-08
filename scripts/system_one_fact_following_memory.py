"""Swap the captured memory banks only, using each endpoint as a fixed anchor."""
from collections import defaultdict
import json
from pathlib import Path

import numpy as np
import torch

from system_one_candidate_reader_model import load_deployment
from system_one_fact_following_score import (
    BASE, ROOT, SEEDS, SLOTS, csv_bytes, draw_questions, frozen, interval,
    json_bytes, pair_score, rows, sha,
)


OLD = ROOT / "results/system_one_candidate_reader_20261203"
PROTOCOL = ROOT / "configs/system_one_fact_following_20261203.json"
BINARY = ("joint_logp", "joint_logit", "new_logp_rises", "old_logp_falls",
          "margin_rises", "answer_changed", "correct_switch")
CONTINUOUS = ("margin_change", "new_logp_change", "old_logp_change")
ANCHORS = ("original", "edited")


def vector(head, anchor, memory):
    native = anchor["native_logits"]
    if head is None:
        return native
    candidates = anchor["candidates"]
    cmask = torch.ones((1, len(candidates)), dtype=torch.bool)
    mmask = torch.ones((1, len(memory)), dtype=torch.bool)
    return head(anchor["decision"][None], candidates[None], memory[None],
                cmask, mmask, native[None])[0]


def as_prediction(logits, order):
    return {"logits": logits.tolist(), "candidate_ids": order,
            "prediction": order[int(logits.argmax())]}


def gap(a, b):
    return (a - b).abs().max().item()


def load_locked():
    protocol = json.loads(PROTOCOL.read_bytes())
    assert "edited memory vs original memory" in protocol["memory_intervention"]
    design = BASE / "design"
    online = BASE / "online"
    manifest = json.loads((design / "freeze.json").read_bytes())
    receipt = json.loads((online / "complete.json").read_bytes())
    for path, digest in manifest["sha256"].items():
        assert sha(ROOT / path) == digest, path
    paths = {key: online / name for key, name in (
        ("features_sha256", "features.pt"), ("predictions_sha256", "predictions.jsonl"))}
    for key, path in paths.items():
        assert sha(path) == receipt[key], key
    assert receipt["inputs_sha256"] == sha(design / "public.jsonl")
    previous = json.loads((OLD / "online/settings.json").read_bytes())
    heads = {("native", None): None}
    recorded = {}
    for method, seed in SLOTS[1:]:
        branch = "shared" if method == "decision" else method
        key = f"{branch}_s{seed}"
        path = OLD / f"fit/checkpoints/{key}.pt"
        recorded[key] = sha(path)
        heads[method, seed] = load_deployment(path, "cpu")
    assert recorded == receipt["checkpoint_sha256"] == previous["checkpoints"]
    feat = torch.load(paths["features_sha256"], map_location="cpu", weights_only=True)
    live = {}
    for r in rows(paths["predictions_sha256"]):
        method = "decision" if r["method"] == "shared" else r["method"]
        key = r["opaque_id"], method, r["seed"]
        assert key not in live
        live[key] = r
    pairs = rows(design / "pairs.jsonl")
    ids = {p[f"{anchor}_id"] for p in pairs for anchor in ANCHORS}
    assert ids == set(feat) and len(ids) == 2 * len(pairs) == manifest["endpoints"]
    assert set(live) == {(opaque, m, s) for opaque in ids for m, s in SLOTS}
    for opaque, tensors in feat.items():
        ref = live[opaque, "native", None]
        n = len(ref["candidate_ids"])
        assert set(tensors) == {"memory", "candidates", "decision", "native_logits"}
        assert tensors["decision"].shape == (2560,) and tensors["candidates"].shape == (n, 2560)
        assert tensors["memory"].shape == (2*len(ref["memory_positions"]), 2560)
        assert tensors["native_logits"].shape == (n,)
        for k, t in tensors.items():
            assert t.isfinite().all() and t.dtype == (torch.float32 if k == "native_logits" else torch.bfloat16)
    return pairs, feat, live, heads, dict(features=receipt["features_sha256"], predictions=receipt["predictions_sha256"],
                                         blind_inputs=receipt["inputs_sha256"], checkpoints=recorded,
                                         pairs=sha(design / "pairs.jsonl"), protocol=sha(PROTOCOL))


@torch.inference_mode()
def collect(pairs, feat, live, heads):
    out = []
    for p in pairs:
        meta = {k: p[k] for k in ("family", "panel", "dataset", "qid", "base_id", "original_id",
                                  "edited_id", "expected_up", "expected_down", "gold_original", "gold_edited")}
        order = [c["id"] for c in p["candidates"]]
        old, new = [feat[p[f"{a}_id"]]["memory"] for a in ANCHORS]
        for method, seed in SLOTS:
            head = heads[method, seed]
            for anchor in ANCHORS:
                opaque = p[f"{anchor}_id"]
                fixed = feat[opaque]
                baseline = live[opaque, method, seed]
                assert baseline["candidate_ids"] == order
                z_old, z_new = [vector(head, fixed, bank) for bank in (old, new)]
                same = z_old if anchor == "original" else z_new
                control = vector(head, fixed, fixed["memory"].clone())
                live_z = torch.tensor(baseline["logits"], dtype=torch.float32)
                replay_error = gap(same, live_z)
                assert replay_error <= .001 and torch.equal(control, same), (opaque, method, seed, replay_error)
                assert order[int(same.argmax())] == baseline["prediction"]
                if method == "native":
                    assert torch.equal(z_old, z_new) and torch.equal(same, live_z)
                details = pair_score(p, as_prediction(z_old, order), as_prediction(z_new, order))
                for i, c in enumerate(details["candidates"]):
                    c["anchor_live_logit"] = float(live_z[i])
                    c["anchor_replay_minus_live"] = float(same[i] - live_z[i])
                    c["self_replacement_delta_logit"] = float(control[i] - same[i])
                out.append(dict(**meta, method=method, seed=seed, anchor=anchor,
                                old_memory_slots=len(old), new_memory_slots=len(new),
                                self_replay_matches_live_top1=True, max_abs_self_replay_error=replay_error,
                                **details))
    return out


def stats(scored):
    scopes = defaultdict(dict)
    for r in scored:
        scopes[r["family"], r["panel"]][r["base_id"], r["method"], r["seed"], r["anchor"]] = r
    summary = []
    for (family, panel), data in scopes.items():
        keys = sorted({(panel, r["dataset"], r["base_id"]) for r in data.values()})
        indices = draw_questions(keys)
        for anchor in (*ANCHORS, "both"):
            # The 'both' criterion is a conjunction in each fixed seed on
            # the same base question, never two independent observations.
            metrics = BINARY if anchor == "both" else (*BINARY, *CONTINUOUS)
            for metric in metrics:
                samples = {}
                all_pass = {}
                for method in ("native", "decision", "candidate"):
                    seeds = [None] if method == "native" else SEEDS
                    vals = np.array([
                        [(all(data[q,method,s,a][metric] for a in ANCHORS) if anchor == "both"
                          else data[q,method,s,anchor][metric]) for s in seeds] for _,_,q in keys
                    ], dtype=float)
                    samples[method] = vals.mean(axis=1)
                    all_pass[method] = int(np.all(vals == 1, axis=1).sum()) if metric in BINARY else None
                for method, v in samples.items():
                    low, high = interval(v[indices].mean(axis=1))
                    record = dict(family=family, panel=panel, n_questions=len(keys), method=method,
                                  n_seeds=1 if method == "native" else 3, anchor=anchor, metric=metric,
                                  mean=float(v.mean()), ci_low=low, ci_high=high,
                                  mean_success_count=float(v.sum()) if metric in BINARY else None,
                                  all_seeds_success_count=all_pass[method])
                    for other in ("native", "decision"):
                        d = v - samples[other]
                        lo, hi = interval(d[indices].mean(axis=1))
                        record.update({f"paired_delta_vs_{other}": float(d.mean()), f"low_vs_{other}": lo,
                                       f"high_vs_{other}": hi})
                    summary.append(record)
    return summary


def main():
    torch.set_num_threads(2)
    pairs, feat, live, heads, hashes = load_locked()
    scored = collect(pairs, feat, live, heads)
    summary = stats(scored)
    assert len(scored) == 2 * len(pairs) * len(SLOTS)
    directory = BASE / "memory"
    directory.mkdir(exist_ok=True)
    detail, aggregate = directory / "scored.jsonl", directory / "summary.csv"
    frozen(detail, b"".join(map(json_bytes, scored)))
    frozen(aggregate, csv_bytes(summary))
    errors = {method: max(r["max_abs_self_replay_error"] for r in scored if r["method"] == method)
              for method in ("native", "decision", "candidate")}
    verification = dict(protocol="Replace only the memory bank derived from the one-fact edit; full candidate/decision/native fixed per anchor.",
                        direction="All deltas = score with edited memory minus score with original memory even for the edited anchor.",
                        controls="Identical-memory clones replayed exactly on CPU. Native logits invariant for every candidate. Self-context top1 matched live GPU.",
                        n_pairs=len(pairs), n_endpoints=len(feat), n_anchored_arm_seed_records=len(scored),
                        n_option_rows=sum(len(r["candidates"]) for r in scored),
                        max_abs_self_replay_error_vs_live=errors, tolerance=.001,
                        source=hashes, program=sha(Path(__file__)), torch_version=str(torch.__version__),
                        summary_sha256=sha(aggregate), scored_sha256=sha(detail))
    frozen(directory / "verification.json", json_bytes(verification))
    print(len(scored), "anchored rows,", verification["n_option_rows"], "option records. Replay:", errors)


if __name__ == "__main__":
    main()
