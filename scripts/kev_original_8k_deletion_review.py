"""Verify the original Who&When results and list every sampled deletion of an F-correct trace."""

from collections import defaultdict
import csv
import json
from pathlib import Path
from statistics import mean

from kev_deletion_pilot_infer import atomic_write, check_saved, file_hash, read_rows


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/kev_original_8k_deletion"
FIELDS = ["trace_id", "subset", "group_id", "correct_step", "deleted_step", "D_selected_step",
          "changed_to_wrong", "M", "P_blank", "P_unused", "T_full", "M_T", "drop_full_rank",
          "D_selected_full_rank", "drop_position_1based", "candidate_count", "gold_text", "drop_text",
          "D_selected_text"]


def aggregate(questions):
    events = [event for q in questions for event in q["events"]]
    correct = [q for q in questions if q["correct"]]
    at_risk = [event for q in correct for event in q["events"]]
    arms = list(events[0]["votes"])
    accuracy = {arm: mean(mean(ev["hits"][arm] for ev in q["events"]) for q in questions) for arm in arms}
    rates = {arm: sum(ev["votes"][arm] != ev["votes"]["M"] for ev in events)
             for arm in ("D", "P_blank", "P_unused")}
    tail = [ev for ev in events if not ev["last"]]
    return dict(traces=len(questions), groups=len({q["group"] for q in questions}), pairs=len(events),
                F_correct=len(correct), F_correct_pairs=len(at_risk),
                harmed_traces=sum(any(not ev["hits"]["D"] for ev in q["events"]) for q in correct),
                harmful_pairs=sum(not ev["hits"]["D"] for ev in at_risk),
                accuracy=accuracy, changed_vs_M=rates, nonlast_pairs=len(tail),
                nonlast_D_vs_M=sum(ev["votes"]["M"] != ev["votes"]["D"] for ev in tail),
                nonlast_D_vs_MT=sum(ev["votes"]["M_T"] != ev["votes"]["D"] for ev in tail))


def main():
    completed = json.loads((OUT / "completed.json").read_bytes())
    assert file_hash(OUT / "predictions.jsonl") == completed["predictions_sha256"]
    inputs, labels, predictions = (read_rows(OUT / name) for name in
                                  ("pilot_inputs.jsonl", "pilot_labels.jsonl", "predictions.jsonl"))
    baseline_path = ROOT / "results/p3_formal_v1/evaluation/zs_unmerged/ww_locked/scored_predictions.jsonl"
    historical = {r["trace_id"]: r for r in read_rows(baseline_path)}
    sample = {r["id"]: r for r in read_rows(OUT / "sample.jsonl")}
    official = json.loads((OUT / "summary.json").read_bytes())["datasets"]["Who&When"]
    questions, all_correct_rows, baseline_changes = [], [], []
    subsets = defaultdict(list)
    for item, key, pred in zip(inputs, labels, predictions, strict=True):
        tid = item["id"]
        assert tid == pred["id"] == key["id"]
        check_saved(pred, item)
        menu, full = item["criteria"], pred["full"]
        ids = list(menu)
        ranked = sorted(ids, key=full.__getitem__, reverse=True)
        gold = set(key["gold_ids"])
        hist = historical[tid]
        assert (hist["valid_output"] and gold == set(hist["gold_step_ids"])
                and hist["public_request_sha256"] == sample[tid]["base_request_sha256"]
                and hist["response"]["provenance"]["checkpoint_identity"]["tag"] == "zs_unmerged")
        f = ranked[0]
        if f != historical[tid]["pred_step_id"]:
            baseline_changes.append(dict(trace_id=tid, archived=historical[tid]["pred_step_id"], current=f))
        events = []
        for b in item["drop_ids"]:
            kept = [k for k in ids if k != b]
            probe = pred["deleted"][b]
            votes = {arm: max(kept, key=probe[arm].__getitem__) for arm in ("D", "P_blank", "P_unused")}
            votes.update(F=f, M=max(kept, key=full.__getitem__), T_full=max(ids, key=probe["T_full"].__getitem__),
                         M_T=max(kept, key=probe["T_full"].__getitem__))
            events.append(dict(last=(b == ids[-1]), votes=votes, hits={a: k in gold for a, k in votes.items()}))
            if f in gold:
                d = votes["D"]
                all_correct_rows.append(dict(trace_id=tid, subset=key["subset"], group_id=key["group_id"],
                    correct_step=f, deleted_step=b, D_selected_step=d, changed_to_wrong=(d not in gold),
                    M=votes["M"], P_blank=votes["P_blank"], P_unused=votes["P_unused"], T_full=votes["T_full"],
                    M_T=votes["M_T"], drop_full_rank=ranked.index(b)+1, D_selected_full_rank=ranked.index(d)+1,
                    drop_position_1based=ids.index(b)+1, candidate_count=len(ids),
                    gold_text=menu[f], drop_text=menu[b], D_selected_text=menu[d]))
        q = dict(group=key["group_id"], correct=(f in gold), events=events)
        questions.append(q)
        subsets[key["subset"]].append(q)
    all_stats = aggregate(questions)
    assert all(abs(p-official["accuracy"][arm]) < 1e-12 for arm, p in all_stats["accuracy"].items())
    assert len(all_correct_rows) == official["F_correct"]["pairs"]
    true_cases = {(r["trace_id"], r["deleted_step"], r["D_selected_step"]) for r in all_correct_rows
                  if r["changed_to_wrong"]}
    with (OUT / "harmful_deletions.csv").open(encoding="utf-8-sig", newline="") as fp:
        assert true_cases == {(r["id"], r["drop_id"], r["D_winner"]) for r in csv.DictReader(fp)}
    assert all_stats["harmed_traces"] == official["F_correct"]["harmed_questions"]
    csv_path = OUT / "originally_correct_deletions.csv"
    with csv_path.with_suffix(".csv.pending").open("w", encoding="utf-8-sig", newline="") as fp:
        writer = csv.DictWriter(fp, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(all_correct_rows)
    csv_path.with_suffix(".csv.pending").replace(csv_path)
    result = dict(all=all_stats, subsets={k: aggregate(v) for k, v in subsets.items()},
                  historical_baseline_file=baseline_path.relative_to(ROOT).as_posix(),
                  historical_baseline_matches=len(questions)-len(baseline_changes),
                  historical_baseline_changes=baseline_changes)
    atomic_write(OUT / "original_review.json", json.dumps(result, indent=2) + "\n")
    print(json.dumps(result))


if __name__ == "__main__":
    main()
