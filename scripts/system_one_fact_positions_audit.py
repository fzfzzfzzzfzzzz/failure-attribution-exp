"""Independent question-level verification from saved candidate logits. Runs entirely on CPU."""
import csv
import hashlib
import io
import itertools
import json
import math
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / "results/system_one_fact_positions_20261203"
OLD = ROOT / "results/system_one_fact_following_20261203"
SEEDS = (101, 211, 307)
STRATEGIES = ("equal", "fact", "near")
ANCHORS = ("original", "edited", "natural")


def read(path):
    return [json.loads(s) for s in path.read_bytes().splitlines()]


def file_hash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(path, content):
    if path.exists():
        if path.read_bytes() != content:
            raise FileExistsError(path)
        return
    with path.open("xb") as stream:
        stream.write(content)


def log_probability(scores, index):
    """Keep changes distinguishable even when the winning candidate has probability near one."""
    others = (math.exp(z - scores[index]) for j, z in enumerate(scores) if j != index)
    return -math.log1p(math.fsum(others))


def verify():
    design_file = RUN / "design/pairs.jsonl"
    score_file = RUN / "scores/scored.jsonl"
    previous_file = OLD / "memory/scored.jsonl"
    pairs = {r["qid"]: r for r in read(design_file)}
    old = {(r["qid"], r["method"], r["seed"], r["anchor"]): r
           for r in read(previous_file) if r["family"] == "explicit_intermediate"}
    primary = sorted(k for k, r in pairs.items() if r["panel"] == "primary")
    assert len(primary) == 12 and len(pairs) == 15
    records, native, tiny = {}, {}, []
    max_equal, compared, max_logp_discrepancy = 0.0, 0, 0.0
    for r in read(score_file):
        k, t, m, s, a = (r[x] for x in ("qid", "strategy", "method", "seed", "anchor"))
        p = pairs[k]
        ids = [x["id"] for x in p["candidates"]]
        options = r["candidates"]
        assert ids == [x["id"] for x in options]
        old_index, new_index = ids.index(p["gold_original"]), ids.index(p["gold_edited"])
        assert p["expected_up"] == [ids[new_index]] and p["expected_down"] == [ids[old_index]]
        before, after = ([c[f"{stage}_logit"] for c in options] for stage in ("original", "edited"))
        assert all(math.isfinite(z) for z in before + after)
        predictions = [ids[z.index(max(z))] for z in (before, after)]
        assert predictions == [r["prediction_original"], r["prediction_edited"]]
        correct = predictions == [ids[old_index], ids[new_index]]
        assert correct == r["correct_switch"]
        logits = np.asarray([before, after], dtype=np.float64)
        protocol = logits - np.logaddexp.reduce(logits, axis=1, keepdims=True)
        difference = protocol[1] - protocol[0]
        up, down = difference[new_index], difference[old_index]
        hit = bool(up > 0 and down < 0)
        assert hit == r["joint_logp"]
        for i, c in enumerate(options):
            assert abs(difference[i] - c["delta_logp"]) < 1e-12
        stable_up, stable_down = (log_probability(after, i) - log_probability(before, i)
                                  for i in (new_index, old_index))
        max_logp_discrepancy = max(max_logp_discrepancy, abs(stable_up - up), abs(stable_down - down))
        precise = stable_up > 0 and stable_down < 0
        if precise != hit:
            tiny.append(dict(qid=k, strategy=t, method=m, seed=s, anchor=a, stable_up=stable_up,
                             stable_down=stable_down, protocol_up=up, protocol_down=down))
        assert (k, t, m, s, a) not in records
        records[k, t, m, s, a] = dict(hit=hit, precise=precise, correct=correct, prediction=predictions,
                                      up=up, down=down)
        if m == "native":
            if a != "natural":
                assert before == after
            same = native.setdefault((k, a), (before, after))
            assert (before, after) == same
        if t == "equal" and a != "natural":
            reference = old[k, m, s, a]["candidates"]
            assert [c["id"] for c in reference] == ids
            for field in ("original_logit", "edited_logit"):
                errors = [abs(x[field] - y[field]) for x, y in zip(options, reference, strict=True)]
                max_equal = max(max_equal, max(errors))
                compared += len(errors)
    assert max_equal == 0 and len(records) == 15 * 3 * 7 * 3 and len(native) == 15 * 3
    primary_rows, overview, contrasts = [], [], []
    group_pass = {}
    for k, t, m in itertools.product(primary, STRATEGIES, ("decision", "candidate")):
        n_hits = n_switch = natural_switch = 0
        seed_hits, seed_correct = {}, {}
        for s in SEEDS:
            vals = [records[k, t, m, s, a] for a in ANCHORS]
            is_hit = vals[0]["hit"] and vals[1]["hit"]
            assert is_hit == (vals[0]["precise"] and vals[1]["precise"])
            is_switch = vals[0]["correct"] and vals[1]["correct"]
            n_hits += is_hit
            n_switch += is_switch
            natural_switch += vals[2]["correct"]
            seed_hits[f"hit_s{s}"] = int(is_hit)
            seed_correct[f"both_correct_switch_s{s}"] = int(is_switch)
        primary_rows.append(dict(qid=k, strategy=t, method=m, **seed_hits, **seed_correct,
                                 hits_three_seeds=n_hits, correct_switch_three_seeds=n_switch,
                                 natural_switch_three_seeds=natural_switch))
        group_pass[k, t, m] = n_hits
    for t, m in itertools.product(STRATEGIES, ("decision", "candidate")):
        sub = [r for r in primary_rows if r["strategy"] == t and r["method"] == m]
        overview.append(dict(strategy=t, method=m, seed_order=list(SEEDS), two_anchor_successes_by_seed=[
            sum(r[f"hit_s{s}"] for r in sub) for s in SEEDS], stable_3_of_3=[
                r["qid"] for r in sub if r["hits_three_seeds"] == 3],
            both_anchor_correct_switches_by_seed=[sum(r[f"both_correct_switch_s{s}"] for r in sub) for s in SEEDS],
            correct_switches_by_anchor={a: [sum(records[k, t, m, s, a]["correct"] for k in primary)
                                            for s in SEEDS] for a in ANCHORS}))
    draws = np.random.default_rng(20261203).integers(0, len(primary), size=(10000, len(primary)))
    for t in STRATEGIES:
        diff = np.asarray([int(group_pass[k, t, "candidate"] == 3) - int(group_pass[k, t, "decision"] == 3)
                           for k in primary])
        lower, upper = np.quantile(diff[draws].mean(1), [.025, .975])
        contrasts.append(dict(strategy=t, candidate_minus_decision_three_seed_fraction=float(np.mean(diff)),
                              paired_bootstrap_95=[lower, upper], positive_ids=[k for k, v in zip(primary, diff) if v > 0],
                              negative_ids=[k for k, v in zip(primary, diff) if v < 0]))
    examples = []
    for qid in ("train:78574", "train:3540"):
        p = pairs[qid]
        summaries = []
        for t, m in (("fact", "candidate"), ("fact", "decision"), ("near", "candidate")):
            summaries.append(dict(strategy=t, method=m, two_anchor_hit_seeds=group_pass[qid, t, m], seed=101,
                                  anchors={a: records[qid, t, m, 101, a] for a in ANCHORS[:2]}))
        examples.append(dict(qid=qid, menu=p["candidates"], original_as_given=p["evidence_original"],
                             old_fact=p["original_fact"], new_fact=p["replacement_fact"],
                             expected_up=p["expected_up"], expected_down=p["expected_down"], summaries=summaries))
    report = dict(primary_source_questions=len(primary), verified_rows=len(records), source_hashes={
                      p.name: file_hash(p) for p in [design_file, score_file]},
                  previous_memory_sha256=file_hash(previous_file), scalar_endpoint_logits_compared_to_old_equal=compared,
                  equal_to_previous_max_abs=max_equal, native_unchanged_all_layouts_and_fixed_anchor_crossed_memory=True,
                  stable_log1p_single_anchor_disagreements=tiny, max_abs_log1p_delta_difference=max_logp_discrepancy,
                  strict_double_anchor_primary_hit_decisions_changed_with_stable_log1p=0, primary=overview,
                  primary_stability_contrasts=contrasts,
                  paired_bootstrap="10000 draws of 12 paired source questions with replacement, seed 20261203; 95% percentile intervals",
                  examples=examples)
    out = RUN / "audit"
    out.mkdir(exist_ok=True)
    text = io.StringIO(newline="")
    writer = csv.DictWriter(text, fieldnames=primary_rows[0], lineterminator="\n")
    writer.writeheader()
    writer.writerows(primary_rows)
    save(out / "stability_by_question.csv", text.getvalue().encode("utf8"))
    save(out / "verification.json", (json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode("utf8"))
    print(json.dumps(dict(overview=overview, contrasts=contrasts, compared=compared), indent=2))


if __name__ == "__main__":
    verify()
