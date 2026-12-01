"""Score paired, single-distractor deletions from the native Kev multiple-choice run."""
import hashlib
import json
import math
from collections import Counter, defaultdict
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/processed/kev_mcq_deletion/validation_sample.jsonl"
OUT = ROOT / "results/kev_mcq_deletion"
ARMS = ("stem_only", "full_options_in_state")


def read_lines(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def to_json(obj):
    return json.dumps(obj, ensure_ascii=False, allow_nan=False)


def winners(values):
    best = max(values.values())
    return [key for key, value in values.items() if value == best]


def inspect_native(raw, labels):
    scores = raw["logits"]
    probs = raw["probs"]
    assert list(scores) == list(probs) == labels
    assert all(math.isfinite(x) for x in scores.values())
    peak = max(scores.values())
    denom = sum(math.exp(x - peak) for x in scores.values())
    assert all(abs(math.exp(scores[k] - peak) / denom - probs[k]) < 1e-5 for k in labels)
    return scores


def score_item(row, item):
    labels = [c["label"] for c in item["choices"]]
    gold = item["answerKey"]
    assert len(set(labels)) == len(labels) and gold in labels
    assert row["answerKey"] == gold and set(row["deleted"]) == set(labels)
    full = inspect_native(row["full"], labels)
    repeat = inspect_native(row["repeat"], labels)
    initial = winners(full)
    initially_correct = initial == [gold]
    gap = full[gold] - max(v for k, v in full.items() if k != gold)
    events, deletion_ties = [], 0
    opportunities_if_wrong_winner_kept, rescued_with_wrong_winner_kept = 0, 0
    rescued_by_removing_wrong_winner = 0
    for drop, deletion in row["deleted"].items():
        kept = [label for label in labels if label != drop]
        reduced = inspect_native(deletion, kept)
        cross = deletion["common_logits"]
        for k in kept:
            assert abs(full[k] - cross["full_full"][k]) < 1e-4
            assert abs(reduced[k] - cross["reduced_reduced"][k]) < 1e-4
        if drop == gold:
            continue
        if not initially_correct:
            if len(initial) == 1 and drop != initial[0]:
                opportunities_if_wrong_winner_kept += 1
                rescued_with_wrong_winner_kept += winners(reduced) == [gold]
            elif len(initial) == 1 and drop == initial[0]:
                rescued_by_removing_wrong_winner += winners(reduced) == [gold]
            continue
        assert winners({k:full[k] for k in kept}) == [gold]
        changed = winners(reduced)
        if len(changed) > 1:
            deletion_ties += 1
            continue
        rival = changed[0]
        if rival == gold:
            continue
        margins = {name: values[gold] - values[rival] for name, values in cross.items()}
        assert margins["full_full"] > 0 > margins["reduced_reduced"]
        q_enough = margins["reduced_full"] < 0
        k_enough = margins["full_reduced"] < 0
        mechanism = {(True, True):"either", (True, False):"q_only",
                     (False, True):"k_only", (False, False):"neither"}[q_enough, k_enough]
        position = labels.index(drop)
        target_positions = [labels.index(gold), labels.index(rival)]
        relative = "before_both" if position < min(target_positions) else (
            "after_both" if position > max(target_positions) else "between")
        events.append(dict(removed=drop, rival=rival, margins=margins, sufficient=mechanism,
                           rival_original_rank=1+sum(v > full[rival] for v in full.values()),
                           removed_original_rank=1+sum(v > full[drop] for v in full.values()),
                           position=relative, p_removed=row["full"]["probs"][drop],
                           p_full=row["full"]["probs"], p_reduced=deletion["probs"]))
    return dict(dataset=row["dataset"], id=row["id"], arm=row["arm"], gold=gold, initial=initial,
                correct=initially_correct, margin=gap, deletion_ties=deletion_ties,
                eligible_deletions=(len(labels)-1) if initially_correct else 0, events=events,
                opportunities_if_wrong_winner_kept=opportunities_if_wrong_winner_kept,
                rescued_with_wrong_winner_kept=rescued_with_wrong_winner_kept,
                rescued_by_removing_wrong_winner=rescued_by_removing_wrong_winner,
                repeat_winners_changed=winners(repeat)!=initial,
                repeat_max_logit_diff=max(abs(full[k]-repeat[k]) for k in labels))


def summarize(rows):
    correct = [r for r in rows if r["correct"]]
    events = [event for r in correct for event in r["events"]]
    margin_bins = defaultdict(Counter)
    for row in correct:
        margin = row["margin"]
        bin_name = next((f"under_{threshold}" for threshold in (0.5, 1, 2, 4)
                         if margin < threshold), "4_or_higher")
        margin_bins[bin_name].update(questions=1, flips=bool(row["events"]))
    return dict(n=len(rows), initial_unique_correct=len(correct),
                initially_tied=sum(len(r["initial"])>1 for r in rows),
                harmed_questions=sum(bool(r["events"]) for r in correct),
                harmful_deletions=len(events), eligible_deletions=sum(r["eligible_deletions"] for r in correct),
                masked_only_harmful_deletions=0,
                wrong_to_correct_keeping_original_winner=sum(r["rescued_with_wrong_winner_kept"] for r in rows),
                wrong_to_correct_removing_original_winner=sum(r["rescued_by_removing_wrong_winner"] for r in rows),
                wrong_keeping_original_winner_opportunities=sum(r["opportunities_if_wrong_winner_kept"] for r in rows),
                reduced_ties_among_eligible=sum(r["deletion_ties"] for r in correct),
                uniform_within_question_harm_rate=(sum(len(r["events"])/r["eligible_deletions"] for r in correct)
                                                   / len(correct) if correct else None),
                repeat_winner_changes=sum(r["repeat_winners_changed"] for r in rows),
                repeat_max_logit_diff=max(r["repeat_max_logit_diff"] for r in rows),
                harm_by_sufficient_swap=Counter(e["sufficient"] for e in events),
                harm_by_removed_position=Counter(e["position"] for e in events),
                harm_with_removed_p_below_1pct=sum(e["p_removed"] < 0.01 for e in events),
                harm_where_original_runner_up_wins=sum(e["rival_original_rank"] == 2 for e in events),
                margin_bins=margin_bins)


def compare_arms(rows):
    by_question = defaultdict(dict)
    for row in rows:
        by_question[row["dataset"], row["id"]][row["arm"]] = row
    counts = Counter()
    for pair in by_question.values():
        main, context = [pair[key] for key in ARMS]
        if not (main["correct"] and context["correct"]):
            continue
        counts["correct_under_both"] += 1
        m = {e["removed"] for e in main["events"]}
        c = {e["removed"] for e in context["events"]}
        counts["eligible_deletions"] += main["eligible_deletions"]
        counts["questions_harmed_in_stem"] += bool(m)
        counts["questions_harmed_in_context"] += bool(c)
        counts["same_deletion_harm_in_both"] += len(m & c)
        counts["same_deletion_harm_stem_only"] += len(m - c)
        counts["same_deletion_harm_context_only"] += len(c - m)
    return counts


def main():
    def sha(path):
        return hashlib.sha256(path.read_bytes()).hexdigest()

    sample_manifest = json.loads(DATA.with_name("manifest.json").read_text(encoding="utf-8"))
    inference_manifest = json.loads((OUT/"inference_manifest.json").read_text(encoding="utf-8"))
    assert sha(DATA) == inference_manifest["inputs_sha256"] == sample_manifest["sample_sha256"]
    assert sha(OUT/"predictions.jsonl") == inference_manifest["predictions_sha256"]
    items = {(q["dataset"], q["id"]):q for q in read_lines(DATA)}
    predictions = read_lines(OUT / "predictions.jsonl")
    assert len(predictions) == len(items)*len(ARMS)
    assert {(r["dataset"],r["id"],r["arm"]) for r in predictions} == {
        (d, i, arm) for d, i in items for arm in ARMS}
    rows = [score_item(r,items[r["dataset"], r["id"]]) for r in predictions]
    summary = {}
    for arm in ARMS:
        selection = [r for r in rows if r["arm"] == arm]
        datasets = sorted({r["dataset"] for r in selection})
        summary[arm] = {d:summarize([r for r in selection if r["dataset"]==d]) for d in datasets}
        summary[arm]["pooled"] = summarize(selection)
    summary["matched"] = compare_arms(rows)
    (OUT/"scored_questions.jsonl").write_text("".join(to_json(r)+"\n" for r in rows), encoding="utf-8")
    (OUT/"summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False)+"\n", encoding="utf-8")
    print(to_json(summary))


if __name__ == "__main__":
    main()
