"""Describe deletions that overturn a correct full-menu choice in the frozen pilot."""

import json
from pathlib import Path

from kev_deletion_pilot_infer import P_ARMS, atomic_write, check_saved


OUT = Path(__file__).resolve().parents[1] / "results/kev_deletion_pilot_v1"
STRATA = {
    "drop_relative_to_F_winner": ("before", "after"),
    "drop_original_slot": ("last", "nonlast"),
    "drop_F_rank": ("second", "other"),
    "F_margin_vs_highest_non_gold": ("<1", "1_to_<2", ">=2"),
}


def indexed(path):
    result = {}
    with path.open(encoding="utf-8") as stream:
        for line_no, line in enumerate(stream, 1):
            row = json.loads(line)
            key = row["dataset"], row["id"]
            if key in result:
                raise ValueError(f"Duplicate {key} in {path.name}")
            result[key] = (line_no, row)
    return result


def excerpt(text, limit):
    compact = " ".join(text.split())
    return compact if len(compact) <= limit else compact[:limit - 1] + "…"


def empty_profile():
    return dict(full_correct_questions=0, eligible_deletions=0, harmful_deletions=0,
                affected_questions=0, affected_task_groups=0,
                strata={key: {v: dict(harms=0, opportunities=0) for v in values}
                        for key, values in STRATA.items()})


def question_profile(item, key, pred, locations, summary):
    menu = item["criteria"]
    gold = set(key["gold_ids"])
    if not gold or not gold <= menu.keys() or gold.intersection(item["drop_ids"]):
        raise ValueError(f"Unusable key for {item['dataset']}/{item['id']}")
    full = pred["full"]
    order = list(menu)
    # Stable descending sort leaves exact ties in the original candidate order.
    ranked = sorted(order, key=full.__getitem__, reverse=True)
    first = ranked[0]
    if first not in gold:
        return []
    summary["full_correct_questions"] += 1
    position = {k: i for i, k in enumerate(order)}
    margin = full[first] - max(full[k] for k in order if k not in gold)
    margin_bin = "<1" if margin < 1 else ("1_to_<2" if margin < 2 else ">=2")
    cases = []
    for drop in item["drop_ids"]:
        survivors = [k for k in order if k != drop]
        arms = pred["deleted"][drop]
        rival = max(survivors, key=arms["D"].__getitem__)
        harmful = rival not in gold
        summary["eligible_deletions"] += 1
        summary["harmful_deletions"] += int(harmful)
        strata = dict(drop_relative_to_F_winner="before" if position[drop] < position[first] else "after",
                      drop_original_slot="last" if drop == order[-1] else "nonlast",
                      drop_F_rank="second" if drop == ranked[1] else "other",
                      F_margin_vs_highest_non_gold=margin_bin)
        for name, level in strata.items():
            bucket = summary["strata"][name][level]
            bucket["opportunities"] += 1
            bucket["harms"] += int(harmful)
        if not harmful:
            continue
        lo, hi = sorted([position[first], position[rival]])
        relation = "before_both" if position[drop] < lo else ("after_both" if position[drop] > hi else "between")
        # P and M_T share D's surviving choices. Unmasked T may instead select the moved slot.
        votes = {tag: max(survivors, key=arms[tag].__getitem__) for tag in P_ARMS}
        votes["M_T"] = max(survivors, key=arms["T_full"].__getitem__)
        votes["T_full_unmasked"] = max(order, key=arms["T_full"].__getitem__)
        task = item["state"].split("\n\nFailed execution, in chronological order:\n", 1)[0].removeprefix("Task:\n")
        cases.append(dict(dataset=item["dataset"], id=item["id"], group_id=key["group_id"], jsonl_lines=locations,
                          task_excerpt=excerpt(task, 290), gold_ids=key["gold_ids"], F_winner=first, D_winner=rival,
                          drop=drop, description_excerpts={k: excerpt(menu[k], 180) for k in (first, drop, rival)},
                          position_1based={k: position[k] + 1 for k in (first, drop, rival)}, strata=strata,
                          drop_relative_to_F_winner_and_D_winner=relation, drop_F_rank=ranked.index(drop) + 1,
                          D_winner_F_rank=ranked.index(rival) + 1, D_winner_was_F_second=(rival == ranked[1]),
                          F_margin_vs_highest_non_gold=margin,
                          F_winner_minus_D_winner_logit=dict(F=full[first] - full[rival],
                                                            D=arms["D"][first] - arms["D"][rival]),
                          alternative_winners=votes, chooses_same_D_error={a: k == rival for a, k in votes.items()}))
    return cases


def main():
    inputs, keys, predictions = [indexed(OUT / name) for name in
                                 ("pilot_inputs.jsonl", "pilot_labels.jsonl", "predictions.jsonl")]
    if not inputs or inputs.keys() != keys.keys() or inputs.keys() != predictions.keys():
        raise ValueError("Pilot predictions, frozen schedules and evaluation keys must cover identical questions")
    datasets, cases, groups = {}, [], {}
    for ident, (input_line, item) in inputs.items():
        key_line, key = keys[ident]
        pred_line, pred = predictions[ident]
        check_saved(pred, item)
        ds = item["dataset"]
        if ds not in datasets:
            datasets[ds], groups[ds] = empty_profile(), set()
        found = question_profile(item, key, pred, dict(inputs=input_line, labels=key_line, predictions=pred_line),
                                 datasets[ds])
        if found:
            datasets[ds]["affected_questions"] += 1
            groups[ds].add(key["group_id"])
            cases.extend(found)
    for ds, profile in datasets.items():
        profile["affected_task_groups"] = len(groups[ds])
        for levels in profile["strata"].values():
            if (sum(v["opportunities"] for v in levels.values()) != profile["eligible_deletions"] or
                    sum(v["harms"] for v in levels.values()) != profile["harmful_deletions"]):
                raise ValueError(f"Stratum partition mismatch in {ds}")
    result = dict(estimand="Exploratory deletion-pair counts among F-correct questions. Each eligible "
                           "scheduled deletion contributes one opportunity to each partition. Multiple deletions "
                           "from a question and trajectories from a task group may be correlated.",
                  definition="Harm means D selects an ID outside the complete accepted gold set. References to "
                             "the gold position use the actual F winner, including on multi-gold questions. "
                             "All exact score ties use original candidate order. P and M_T mask the removed ID.",
                  datasets=datasets, harmed_cases=cases)
    atomic_write(OUT / "harm_profile.json", json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({ds: [p["harmful_deletions"], p["eligible_deletions"]] for ds, p in datasets.items()}))


if __name__ == "__main__":
    main()
