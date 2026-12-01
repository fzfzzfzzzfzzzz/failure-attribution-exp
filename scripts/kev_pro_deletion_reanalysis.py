"""Rescore sealed Who&When-Pro test ballots for a single non-gold deletion."""

import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean, quantiles

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / "results/kev_zs_wrong_option_deletions_test_20261128"
sys.path.insert(0, str(ROOT / "src"))
from fa_exp.io import digest, read_json, read_jsonl, sha256_file


def unique_winner(scores):
    if not all(0 <= value <= 1 and round(value, 4) == value for value in scores.values()):
        raise ValueError("Expected native API probabilities rounded to four decimals")
    maximum = max(scores.values())
    winners = [key for key, value in scores.items() if value == maximum]
    if len(winners) != 1:
        raise ValueError(f"Archived precision leaves an unresolved top tie: {winners}")
    return winners[0]


def group_ci(group_effects, seed=42, draws=10000):
    # Resample whole task groups. The statistic within each draw weights traces equally.
    rng = random.Random(seed)
    groups = [(sum(effects), len(effects)) for _, effects in sorted(group_effects.items())]
    estimates = []
    for _ in range(draws):
        sample = rng.choices(groups, k=len(groups))
        estimates.append(100 * sum(total for total, _ in sample) / sum(n for _, n in sample))
    cutoffs = quantiles(estimates, n=1000, method="inclusive")
    return {"draws": draws, "seed": seed, "percentile_95_pp": [cutoffs[24], cutoffs[974]]}


def main():
    seal = read_json(RUN / "seal.json")
    for key, filename in (("ballots", "ballots.jsonl"), ("native", "native.jsonl"), ("protocol", "protocol.json")):
        if sha256_file(RUN / filename) != seal[key]:
            raise ValueError(f"Source seal mismatch: {filename}")
    archive = list(read_jsonl(RUN / "ballots.jsonl"))
    protocol = read_json(RUN / "protocol.json")
    assert len(archive) == seal["count"]
    assert Counter(str(len(row["deleted"])) for row in archive) == protocol["counts"]
    frozen = read_json(ROOT / "data/splits/p3_formal_v1_freeze.json")
    audit = list(read_jsonl(ROOT / "results/p3_formal_v1/input_audit.jsonl"))
    assert digest(audit) == frozen["input_audit_hash"]
    groups = {row["trace_id"]: row["group_id"] for row in audit if row["split"] == "test"}

    full = {row["trace_id"]: row for row in archive if not row["deleted"]}
    assert set(full) == set(groups) == set(frozen["splits"]["test"])
    assert len(full) == protocol["test_count"] == protocol["counts"]["0"]
    single = defaultdict(dict)
    for row in archive:
        if len(row["deleted"]) == 1:
            drop = row["deleted"][0]
            options = single[row["trace_id"]]
            assert drop not in options
            options[drop] = row
    assert set(single) == set(full)

    pair_correct = Counter(F=0, M=0, D=0)
    by_trace = defaultdict(list)
    transitions = Counter()
    grouped_effects = defaultdict(list)
    harmed_from_F = Counter()
    for tid, baseline in full.items():
        gold = set(baseline["gold"])
        scores = baseline["probabilities"]
        assert gold and gold <= scores.keys()
        assert set(single[tid]) == scores.keys() - gold
        top_f = unique_winner(scores)
        assert top_f == baseline["choice"] and baseline["correct"] == (top_f in gold)
        local = Counter(F=0, M=0, D=0)
        local_harms = 0
        for drop, deletion in single[tid].items():
            keep = {k: v for k, v in scores.items() if k != drop}
            assert list(keep) == list(deletion["probabilities"]) and gold == set(deletion["gold"])
            top_m, top_d = unique_winner(keep), unique_winner(deletion["probabilities"])
            assert top_d == deletion["choice"] and deletion["correct"] == (top_d in gold)
            assert top_f == drop or top_m == top_f
            local.update(F=int(top_f in gold), M=int(top_m in gold), D=int(top_d in gold))
            if top_m != top_d:
                key = ("correct" if top_m in gold else "wrong") + "_to_" + ("correct" if top_d in gold else "wrong")
                transitions[key] += 1
            local_harms += int(top_f in gold and top_d not in gold)
        n = len(single[tid])
        pair_correct.update(local)
        for arm, count in local.items():
            by_trace[arm].append(count / n)
        grouped_effects[groups[tid]].append((local["D"] - local["M"]) / n)
        harmed_from_F.update(events=local_harms, affected_traces=int(local_harms > 0),
                             eligible_events=n * int(top_f in gold), eligible_traces=int(top_f in gold))

    n_pairs = sum(len(rows) for rows in single.values())
    assert n_pairs == protocol["counts"]["1"]
    return {
        "source": "Who&When-Pro formal test, archived native API probabilities (4 decimals)",
        "ballots_sha256": seal["ballots"], "traces": len(full), "task_groups": len(grouped_effects),
        "single_non_gold_deletions": n_pairs, "unresolved_top_ties_F_M_D": 0,
        "F_correct_traces": sum(row["correct"] for row in full.values()),
        "correct_counts_per_deletion": dict(pair_correct),
        "per_deletion_delta_D_minus_M_pp": 100 * (pair_correct["D"] - pair_correct["M"]) / n_pairs,
        "M_to_D_choice_changes": {"total": sum(transitions.values()), **transitions},
        "F_correct_to_D_wrong": dict(harmed_from_F),
        "trace_weighted_accuracy_pct": {arm: 100 * mean(values) for arm, values in by_trace.items()},
        "trace_weighted_delta_D_minus_M_pp": 100 * mean(x for effects in grouped_effects.values() for x in effects),
        "trace_weighted_delta_D_minus_M_cluster_bootstrap": group_ci(grouped_effects),
    }


if __name__ == "__main__":
    print(json.dumps(main(), indent=2))
