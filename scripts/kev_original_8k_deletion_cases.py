"""Export every harmful scheduled deletion in the original Who&When 8k cohort."""

import argparse
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from kev_deletion_pilot_harm_profile import indexed
from kev_deletion_pilot_score import score_question
from kev_mcq_deletion_run import digest


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/kev_original_8k_deletion"
PUBLIC = ROOT / "data/processed/traces.jsonl"
VOTES = ("M_winner", "P_blank_winner", "P_unused_winner", "T_full_winner", "M_T_winner")
BASE_FIELDS = ("dataset", "subset", "trace_id", "group_id", "task_query", "gold_ids",
               "n_candidates", "n_scheduled_deletions")
STEP_FIELDS = ("step_id", "step_position_1based", "menu_position_1based", "agent_id", "F_rank",
               "F_logit", "candidate_description", "public_content")
SCORE_FIELDS = ("F_top2_margin", "F_gold_margin", "M_gold_margin", "D_gold_margin",
                "F_winner_minus_D_winner_in_F", "F_winner_minus_D_winner_in_D")
ROLES = ("full_winner", "deleted_step", "new_winner")
CSV_FIELDS = [*BASE_FIELDS, *(f"{role}_{field}" for role in ROLES for field in STEP_FIELDS),
              *SCORE_FIELDS, *VOTES, "tied_top_conditions", "public_trace_line"]
COUNTS = ("traces", "scheduled_deletions", "F_correct_traces", "F_correct_deletions",
          "harmed_traces", "harmful_deletions")


def public_traces(path, trace_ids):
    records = {}
    with path.open(encoding="utf-8") as reader:
        for line_no, line in enumerate(reader, 1):
            row = json.loads(line)
            trace_id = row["trace_id"]
            if trace_id not in trace_ids:
                continue
            if row["dataset"] != "who_when" or trace_id in records:
                raise ValueError(f"Invalid original Who&When trace {trace_id} on public line {line_no}")
            records[trace_id] = (line_no, row)
    if records.keys() != trace_ids:
        raise ValueError(f"Missing public trace(s): {sorted(trace_ids - records.keys())}")
    return records


def neighbor(steps, pos):
    if pos < 0 or pos >= len(steps):
        return None
    step = steps[pos]
    text = " ".join(step["content"].split())
    return dict(step_id=step["step_id"], agent_id=step["agent_id"], step_position_1based=pos + 1,
                excerpt=text[:350], excerpt_truncated=len(text) > 350)


def case_rows(item, label, pred, q, harms, public, lines):
    steps, menu = public["steps"], item["criteria"]
    positions = {s["step_id"]: i for i, s in enumerate(steps)}
    if len(positions) != len(steps) or any(k not in positions or not steps[positions[k]]["candidate"] for k in menu):
        raise ValueError(f"{public['trace_id']}: candidate IDs do not map uniquely to public steps")
    base = dict(dataset=item["dataset"], subset=public["subset"], trace_id=item["id"], group_id=label["group_id"],
                task_query=public["task_query"], gold_ids=label["gold_ids"], n_candidates=len(menu),
                n_scheduled_deletions=len(item["drop_ids"]))
    ranked = q["full"]["order"]
    full = pred["full"]
    menu_positions = {k: i for i, k in enumerate(menu, 1)}
    gold = set(label["gold_ids"])
    f = ranked[0]
    f_margin = full[f] - max(full[k] for k in menu if k not in gold)
    used = set(gold)
    detail, csv_rows = [], []

    def public_step(sid):
        pos = positions[sid]
        step = steps[pos]
        return dict(step_id=sid, step_position_1based=pos + 1, menu_position_1based=menu_positions[sid],
                    agent_id=step["agent_id"], F_rank=ranked.index(sid)+1, F_logit=full[sid],
                    candidate_description=menu[sid], public_content=step["content"])

    for event in harms:
        drop, rival = event["drop_id"], event["D_winner"]
        roles = dict(zip(ROLES, (f, drop, rival), strict=True))
        logits = pred["deleted"][drop]["D"]
        margins = dict(F_top2_margin=q["full"]["top2_margin"], F_gold_margin=f_margin,
                       M_gold_margin=event["M_gold_margin"], D_gold_margin=event["D_gold_margin"],
                       F_winner_minus_D_winner_in_F=full[f]-full[rival],
                       F_winner_minus_D_winner_in_D=logits[f]-logits[rival])
        votes = {arm: event[arm] for arm in VOTES}
        used.update((*roles.values(), *votes.values()))
        detail.append(dict(**roles, **votes, **margins, tied_top_conditions=event["tied_top_conditions"]))
        row = {**base, "gold_ids": json.dumps(base["gold_ids"], ensure_ascii=False)}
        for role, sid in roles.items():
            row.update({f"{role}_{k}": v for k, v in public_step(sid).items()})
        csv_rows.append(dict(**row, **margins, **votes, tied_top_conditions=event["tied_top_conditions"],
                             public_trace_line=lines["public"]))

    evidence = []
    for sid in sorted(used, key=positions.__getitem__):
        pos = positions[sid]
        evidence.append(dict(**public_step(sid), preceding_step=neighbor(steps, pos-1), following_step=neighbor(steps, pos+1)))
    trace = dict(**base, source_lines=lines, candidate_ids=list(menu), scheduled_drop_ids=item["drop_ids"],
                 full_winner=f, F_candidate_order_by_score=ranked, harmful_deletions=detail, step_evidence=evidence)
    return trace, csv_rows


def run(directory, traces_file):
    names = ("pilot_inputs.jsonl", "pilot_labels.jsonl", "predictions.jsonl")
    inputs, labels, predictions = [indexed(directory / name) for name in names]
    if not inputs or inputs.keys() != labels.keys() or inputs.keys() != predictions.keys():
        raise ValueError("Frozen inputs, labels and predictions must cover the same nonempty cohort")
    ids = {key[1] for key in inputs}
    if len(ids) != len(inputs):
        raise ValueError("A trace appears under multiple datasets")
    records = public_traces(traces_file, ids)
    counts, cases, rows = defaultdict(Counter), [], []
    for key, (input_line, item) in inputs.items():
        label_line, label = labels[key]
        pred_line, pred = predictions[key]
        public_line, public = records[key[1]]
        if "subset" in label and label["subset"] != public["subset"]:
            raise ValueError(f"{key}: frozen subset differs from public trace")
        if list(item["criteria"]) != [s["step_id"] for s in public["steps"] if s["candidate"]]:
            raise ValueError(f"{key}: frozen menu differs from the public candidate order")
        q, harms = score_question(item, label, pred)
        n = len(item["drop_ids"])
        correct = int(q["full"]["correct"])
        counts[public["subset"]].update(traces=1, scheduled_deletions=n, F_correct_traces=correct,
                                        F_correct_deletions=n*correct, harmed_traces=int(bool(harms)),
                                        harmful_deletions=len(harms))
        if harms:
            lines = dict(inputs=input_line, labels=label_line, predictions=pred_line, public=public_line)
            trace, events = case_rows(item, label, pred, q, harms, public, lines)
            cases.append(trace)
            rows.extend(events)
    totals = {name: sum(c[name] for c in counts.values()) for name in COUNTS}
    if totals["harmed_traces"] != len(cases) or totals["harmful_deletions"] != len(rows):
        raise ValueError("Inconsistent case count")
    result = dict(cohort="Original Who&When only; frozen 8k-token experiment cohort.",
                  selection="F winner is an accepted step and D winner is outside the full accepted set. "
                            "Each event removes one scheduled non-gold menu entry; its step remains in the trace.",
                  scoring="Raw logits; tied maxima use original menu order. P and M_T mask the treated option. "
                          "F_gold_margin compares best accepted to best nonaccepted step. "
                          "F_top2_margin uses the two top-ranked candidates.",
                  evidence="public_content is the complete published step. Neighbor excerpts are bounded to 350 "
                           "characters after whitespace normalization. All positions and JSONL line numbers start at one.",
                  source_hashes={**{name: digest(directory/name) for name in names}, "public_traces": digest(traces_file)},
                  totals=totals, by_subset=dict(counts), harmed_traces=cases)
    with TemporaryDirectory(dir=directory) as staging:
        csv_path = Path(staging) / "harmed_steps.csv"
        with csv_path.open("w", newline="", encoding="utf-8-sig") as writer_file:
            writer = csv.DictWriter(writer_file, fieldnames=CSV_FIELDS)
            writer.writeheader()
            writer.writerows(rows)
        json_path = Path(staging) / "harmed_traces.json"
        result["harmed_steps_csv_sha256"] = digest(csv_path)
        json_path.write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False)+"\n", encoding="utf-8")
        csv_path.replace(directory/csv_path.name)
        json_path.replace(directory/json_path.name)
    print(json.dumps(dict(totals=totals, by_subset=dict(counts)), ensure_ascii=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dir", type=Path, default=OUT)
    parser.add_argument("--traces", type=Path, default=PUBLIC)
    args = parser.parse_args()
    run(args.dir, args.traces)
