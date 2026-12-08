"""Audit D4/D6 same-device timing and replay, using public inputs and predictions only."""
from collections import Counter
from hashlib import sha256
import json
from math import isfinite
from pathlib import Path
from statistics import mean, median, quantiles

from system_one_d46_run import key


ROOT = Path(__file__).resolve().parents[1] / "results/system_one_d46_20261203"
INPUT_FIELDS = ("order", "tokens", "input_ids_sha256", "candidate_positions", "decision_position")


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def compare(left, right, fields):
    assert set(left) == set(right)
    return {f:sum(left[k][f] == right[k][f] for k in left) for f in fields}


def scores(left, right, field):
    assert set(left) == set(right)
    error = [abs(a - b) for k in left for a, b in zip(left[k][field], right[k][field], strict=True)]
    assert all(isfinite(x) for x in error)
    return dict(values=len(error), equal=sum(x == 0 for x in error), max_abs_error=max(error),
                mean_abs_error=mean(error))


def latency(group):
    t = [r["seconds"] * 1000 for r in group.values()]
    assert all(isfinite(x) and x > 0 for x in t)
    return dict(requests=len(t), mean_ms=mean(t), p50_ms=median(t), p95_ms=quantiles(t, n=100, method="inclusive")[94])


def main():
    public_path = ROOT/"public.jsonl"
    public_sha = digest(public_path)
    keys = {key(json.loads(s)) for s in public_path.read_bytes().splitlines()}
    assert len(keys) == 780
    setups, hashes, runs = {}, {}, {}
    for run in ("kev4", "kev9", "d3_ablate", "kev4_same_gpu"):
        source = ROOT/run
        config, done = (json.loads((source/name).read_bytes()) for name in ("setup.json", "complete.json"))
        out = source/"predictions.jsonl"
        hashes[run] = {p.name:digest(p) for p in (out, source/"setup.json", source/"complete.json")}
        assert config["public_sha256"] == done["public_sha256"] == public_sha
        assert hashes[run]["predictions.jsonl"] == done["sha256"]
        setups[run] = config
        records = list(map(json.loads, out.read_bytes().splitlines()))
        assert len(records) == done["rows"]
        for mode in sorted({r["method"] for r in records}):
            selected = [r for r in records if r["method"] == mode]
            group = {key(r):r for r in selected}
            assert group.keys() == keys and len(selected) == len(keys)
            runs[run, mode] = group
    base = setups["kev4"]["identity"]
    replay = setups["kev4_same_gpu"]["identity"]
    bigger = setups["kev9"]["identity"]
    ab = setups["d3_ablate"]["identity"]
    hardware = ("host", "gpu_uuid", "gpu")
    assert all(replay[f] == bigger[f] for f in hardware)
    identity_fields = ("base", "base_revision", "revision", "files", "d3_sha256", "versions", "precision",
                       "head_dtype", "cuda", "attn", "temperature", "merge")
    assert all(base[f] == replay[f] for f in identity_fields)
    assert setups["kev4"]["runner_sha256"] == setups["kev4_same_gpu"]["runner_sha256"]
    assert setups["kev4"]["sources"] == setups["kev4_same_gpu"]["sources"]
    stability = {}
    for mode in ("native", "d3_k2"):
        primary, repeated = runs["kev4",mode], runs["kev4_same_gpu",mode]
        checks = compare(primary, repeated, (*INPUT_FIELDS, "prediction"))
        assert all(checks[f] == len(keys) for f in INPUT_FIELDS)
        stability[mode] = dict(questions=120, rows=len(keys), matching=checks, logits=scores(primary, repeated, "logits"),
                               prediction_mismatches_by_condition=dict(Counter(k[2] for k in keys
                                   if primary[k]["prediction"] != repeated[k]["prediction"])))
        if mode == "d3_k2":
            stability[mode]["native_logits"] = scores(primary, repeated, "native_logits")
    k1 = runs["d3_ablate", "d3_k1_truncated"]
    paired_k2 = {k:{**r, **r["paired_k2"]} for k, r in k1.items()}
    primary_k2 = runs["kev4", "d3_k2"]
    ab_inputs = compare(k1, primary_k2, INPUT_FIELDS)
    assert all(x == len(keys) for x in ab_inputs.values())
    flips = Counter(k[2] for k in keys if k1[k]["prediction"] != paired_k2[k]["prediction"])
    cross_ids = compare(runs["kev4_same_gpu","native"], runs["kev9","native"], INPUT_FIELDS)
    assert all(x == len(keys) for x in cross_ids.values())
    methods = {"Kev-4B native": runs["kev4_same_gpu","native"], "Kev-4B D3 K2": runs["kev4_same_gpu","d3_k2"],
               "Kev-9B native": runs["kev9","native"]}
    costs = {m:latency(g) for m,g in methods.items()}
    result = dict(public_sha256=public_sha, sources=hashes, auditor_sha256=digest(Path(__file__)),
                  measurement="Milliseconds per warm singleton request including fresh tokenization, forward, "
                  "CPU selection and CUDA synchronization. Mean across 780 rows, median and linear-interpolated "
                  "P95. Replays are repeated measurements of the same 120 base programs.",
                  primary_4b={f:base[f] for f in hardware}, replay_4b_identity_and_software_match=list(identity_fields),
                  replay_vs_primary=stability, same_gpu_scale=dict(device={f:replay[f] for f in hardware},
                      common_encoded_input_checks=cross_ids, costs=costs,
                      mean_ratio_9b_native_to_4b_native=costs["Kev-9B native"]["mean_ms"]/costs["Kev-4B native"]["mean_ms"],
                      mean_ratio_4b_d3_to_4b_native=costs["Kev-4B D3 K2"]["mean_ms"]/costs["Kev-4B native"]["mean_ms"]),
                  same_gpu_truncation=dict(host=ab["host"], gpu_uuid=ab["gpu"].split(",")[0], checkpoint=base["d3_sha256"],
                      scope="M4 shared weights, trained K2, evaluated K1 or K2 at singleton batch. "
                      "Randomly interleaved on one GPU. K1 uses the usual readout immediately after the first update.",
                      inputs_matching_main_4b=ab_inputs, main_k2_predictions_reproduced=compare(primary_k2, paired_k2, ["prediction"]),
                      main_k2_logits_replay=scores(primary_k2, paired_k2, "logits"), predictions_flipped=sum(flips.values()),
                      flips_by_condition={c:flips[c] for c in ("none","oracle","wrong","irrelevant")},
                      latency={"K1":latency(k1), "K2":latency(paired_k2)}))
    target = ROOT/"replay_timing.json"
    raw = (json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False, sort_keys=True) + "\n").encode()
    if target.exists():
        assert target.read_bytes() == raw
    else:
        with target.open("xb") as f:
            f.write(raw)
    print(json.dumps(dict(stability=stability, timing=costs, truncation_flips=sum(flips.values())), indent=2))


if __name__ == "__main__":
    main()
