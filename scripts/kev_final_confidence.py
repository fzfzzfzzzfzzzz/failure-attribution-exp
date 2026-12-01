"""Evaluate an initial-confidence-only veto on the frozen dependency revisions."""
import argparse
import hashlib
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from fa_exp.io import read_jsonl, sha256_file, write_json, write_jsonl

PUBLIC = ROOT / "results/kev_recursive_train_20261127/public_inputs.jsonl"
NATIVE = ROOT / "results/kev_recursive_full_context_20261128/native/results.jsonl"
LABELS = ROOT / "results/kev_recursive_train_20261127/evaluation/train_labels.jsonl"
DEFAULT_OUTPUT = ROOT / "results/kev_final_evidence_20261128/confidence"


def indexed(records):
    by_id = {}
    for row in records:
        tid = row["trace_id"]
        if tid in by_id:
            raise ValueError(f"Duplicate trace {tid}")
        by_id[tid] = row
    return by_id


def predictions():
    routes = indexed(read_jsonl(NATIVE))
    cases = indexed(read_jsonl(PUBLIC))
    if cases.keys() != routes.keys() or len(cases) != 1181:
        raise ValueError("Public and frozen route populations differ from the original training batch")
    decisions = {}
    for tid, case in cases.items():
        initial = case["baseline_choice"]
        route = routes[tid]
        if initial != case["baseline_ranked"][0] or initial != route["baseline"]:
            raise ValueError(f"Initial step differs across records for {tid}")
        search = route["predictions"]["dependency"]
        probs = case["baseline_probs"]
        p_initial = probs[initial]
        if p_initial != max(probs.values()) or search not in probs or not 0 <= p_initial <= 1:
            raise ValueError(f"Invalid archived candidates or probability for {tid}")
        decisions[tid] = dict(trace_id=tid, initial=initial, search=search, p_initial=p_initial,
                              accept_p_lt_half=(initial != search and p_initial < 0.5))
    return decisions


def ranked_disagreements(decisions):
    disagreements = [r for r in decisions.values() if r["initial"] != r["search"]]
    # Break identical archived probabilities without using source, label or downstream outcome.
    return sorted(disagreements, key=lambda r: (r["p_initial"], hashlib.sha256(r["trace_id"].encode()).hexdigest()))


def evaluate(decisions, gold, accepted):
    count = dict(total=len(decisions), disagreed=0, accepted=0, baseline_correct=0, correct=0,
                 retained_gain=0, lost_gain=0, blocked_harm=0, incurred_harm=0)
    for tid, row in decisions.items():
        initial, search = row["initial"], row["search"]
        changed = tid in accepted
        if changed and initial == search:
            raise ValueError(f"Unexpected accepted change on agreement trace {tid}")
        initial_correct = initial in gold[tid]
        search_correct = search in gold[tid]
        count["disagreed"] += initial != search
        count["accepted"] += changed
        count["baseline_correct"] += initial_correct
        count["correct"] += search_correct if changed else initial_correct
        if initial_correct and not search_correct:
            count["incurred_harm" if changed else "blocked_harm"] += 1
        if search_correct and not initial_correct:
            count["retained_gain" if changed else "lost_gain"] += 1
    count["net"] = count["correct"] - count["baseline_correct"]
    if count["net"] != count["retained_gain"] - count["incurred_harm"]:
        raise ValueError("Incorrect paired accounting")
    return count


def main(output):
    decisions = predictions()
    ranking = ranked_disagreements(decisions)
    accepted = {r["trace_id"] for r in ranking if r["accept_p_lt_half"]}
    # Only join the strict reference after all scores, acceptance decisions and ranks are fixed.
    gold = {tid: set(row["gold_steps"]) for tid, row in indexed(read_jsonl(LABELS)).items()}
    if gold.keys() != decisions.keys():
        raise ValueError("Gold population differs from the fixed decision population")
    primary = evaluate(decisions, gold, accepted)
    rank_ids = [r["trace_id"] for r in ranking]
    curve = {str(k): evaluate(decisions, gold, set(rank_ids[:k])) for k in range(len(ranking) + 1)}
    original = curve[str(len(ranking))]
    if (len(ranking), original["baseline_correct"], original["retained_gain"], original["incurred_harm"]) != (71, 1028, 17, 16):
        raise ValueError("Original frozen pair counts do not match the published audit")
    if curve[str(len(accepted))] != primary:
        raise ValueError("Threshold and coverage accounting disagree")
    write_json(output / "primary.json", dict(
        rule="On initial/search disagreement, accept the search choice iff global P(initial) < 0.5.",
        coverage_control="Accept k lowest P(initial) disagreements. Ties use SHA-256 of trace ID, ascending.",
        scoring="Any strictly positive-weight step in frozen gold_steps. Gold used only after prediction.",
        input_sha256={path.name: sha256_file(path) for path in (PUBLIC, NATIVE, LABELS)},
        metrics=primary))
    write_json(output / "matched_curve.json", curve)
    write_jsonl(output / "disagreements.jsonl", (
        dict(row, rank=i, initial_correct=row["initial"] in gold[row["trace_id"]],
             search_correct=row["search"] in gold[row["trace_id"]]) for i, row in enumerate(ranking, 1)))
    print(primary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    main(parser.parse_args().output)
