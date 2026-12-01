"""Score frozen Kev deletion pilot predictions by dataset and export F-correct harms."""

import argparse
from collections import Counter, defaultdict
import csv
from itertools import combinations
import json
import math
from pathlib import Path
import random
from statistics import mean, quantiles

from kev_mcq_deletion_run import digest, read_jsonl
from kev_deletion_paired_reanalysis import indexed, require


ROOT = Path(__file__).resolve().parents[1]
CONTRASTS = {
    "M-F": ("F", "M"), "D-M": ("M", "D"), "P_blank-M": ("M", "P_blank"),
    "P_unused-M": ("M", "P_unused"), "P_blank-D": ("D", "P_blank"),
    "P_unused-D": ("D", "P_unused"), "P_unused-P_blank": ("P_blank", "P_unused"),
    "D-M_T": ("M_T", "D"), "T_full-F": ("F", "T_full"),
}
CSV_FIELDS = [
    "dataset", "id", "group_id", "gold_ids", "drop_id", "drop_text", "drop_position_1based",
    "n_candidates", "gold_positions_1based", "F_winner", "F_winner_score", "F_top2_margin",
    "drop_F_score", "drop_F_rank", "M_winner", "D_winner", "D_winner_text", "D_winner_F_rank",
    "M_gold_margin", "D_gold_margin", "P_blank_winner", "P_unused_winner", "T_full_winner", "M_T_winner",
    "tied_top_conditions",
]


def check_logits(logits, expected, condition):
    require(isinstance(logits, dict) and list(logits) == expected, f"{condition}: candidate IDs/order mismatch")
    require(all(isinstance(v, (int, float)) and math.isfinite(v) for v in logits.values()),
            f"{condition}: invalid logit")


def view(logits, eligible, gold):
    # Python's stable sort breaks exact ties in original menu order, including for T_full.
    order = sorted(eligible, key=logits.__getitem__, reverse=True)
    gap = logits[order[0]] - logits[order[1]]
    return dict(winner=order[0], top_tie=(gap == 0), correct=(order[0] in gold), top2_margin=gap,
                gold_best_rank=next(i for i, k in enumerate(order, 1) if k in gold), order=order)


def gold_margin(logits, kept, gold):
    return max(logits[k] for k in kept if k in gold) - max(logits[k] for k in kept if k not in gold)


def score_question(item, label, pred):
    menu = item["criteria"]
    ids, drops = list(menu), item["drop_ids"]
    gold = set(label["gold_ids"])
    require(isinstance(menu, dict) and len(ids) >= 3 and gold and gold <= set(ids), "Invalid menu/gold set")
    require(drops and len(drops) == len(set(drops)) and set(drops) <= set(ids) - gold, "Invalid or gold drop")
    require(set(pred["deleted"]) == set(drops), "Incomplete deletion records")
    full = pred["full"]
    check_logits(full, ids, "F")
    original = view(full, ids, gold)
    replay = pred["repeat"]
    require(bool(item["repeat_full"]) == (replay is not None), "Missing or unexpected full replay")
    replay_error = None
    if replay is not None:
        check_logits(replay, ids, "F repeat")
        replay_error = max(abs(full[k] - replay[k]) for k in ids)
        require(view(replay, ids, gold)["winner"] == original["winner"], "Full replay changed winner")
    expected_calls = 1 + int(replay is not None) + 3 * len(drops) + sum(k != ids[-1] for k in drops)
    require(pred["calls"] == expected_calls, "Forward count mismatch")
    events, cases = [], []
    for drop in drops:
        raw = pred["deleted"][drop]
        kept = [k for k in ids if k != drop]
        for arm, expected in (("D", kept), ("P_blank", ids), ("P_unused", ids), ("T_full", kept + [drop])):
            check_logits(raw[arm], expected, arm)
        if drop == ids[-1]:
            require(raw["T_full"] == full, "Last-slot T_full must reuse F")
        arms = dict(F=original, M=view(full, kept, gold), D=view(raw["D"], kept, gold),
                    P_blank=view(raw["P_blank"], kept, gold), P_unused=view(raw["P_unused"], kept, gold),
                    T_full=view(raw["T_full"], ids, gold), M_T=view(raw["T_full"], kept, gold))
        require(original["winner"] == drop or original["winner"] == arms["M"]["winner"],
                "Output mask changed a surviving winner")
        events.append(dict(arms=arms, nonlast=(drop != ids[-1])))
        if original["correct"] and not arms["D"]["correct"]:
            rival = arms["D"]["winner"]
            cases.append(dict(dataset=item["dataset"], id=item["id"], group_id=label["group_id"],
                              gold_ids=json.dumps([k for k in ids if k in gold], ensure_ascii=False),
                              drop_id=drop, drop_text=menu[drop], drop_position_1based=ids.index(drop)+1,
                              n_candidates=len(ids), gold_positions_1based=json.dumps(
                                  [i for i, k in enumerate(ids, 1) if k in gold]),
                              F_winner=original["winner"], F_winner_score=full[original["winner"]],
                              F_top2_margin=original["top2_margin"], drop_F_score=full[drop],
                              drop_F_rank=original["order"].index(drop)+1, M_winner=arms["M"]["winner"],
                              D_winner=rival, D_winner_text=menu[rival], D_winner_F_rank=original["order"].index(rival)+1,
                              M_gold_margin=gold_margin(full, kept, gold), D_gold_margin=gold_margin(raw["D"], kept, gold),
                              P_blank_winner=arms["P_blank"]["winner"], P_unused_winner=arms["P_unused"]["winner"],
                              T_full_winner=arms["T_full"]["winner"], M_T_winner=arms["M_T"]["winner"],
                              tied_top_conditions=",".join(a for a, v in arms.items() if v["top_tie"])))
    return dict(group=label["group_id"], full=original, events=events, calls=expected_calls, replay_error=replay_error), cases


def transition(before, after):
    if before["winner"] == after["winner"]:
        return "unchanged"
    if before["correct"]:
        return "correct_to_other_correct" if after["correct"] else "harm"
    return "rescue" if after["correct"] else "wrong_to_other_wrong"


def inversions(before, after):
    """Discordant pairs in two rankings of the same surviving IDs, with stable ties."""
    positions = {k: i for i, k in enumerate(after["order"])}
    pairs = list(combinations(before["order"], 2))
    return sum(positions[a] > positions[b] for a, b in pairs) / len(pairs)


def estimate(vectors, reps, seed):
    """Compute two question-weighted means and percentile intervals resampling whole source groups."""
    if not vectors:
        return [None, None]
    clusters = defaultdict(list)
    for group, x, y in vectors:
        clusters[group].append((x, y))
    totals = [(len(rows), sum(x for x, y in rows), sum(y for x, y in rows)) for rows in clusters.values()]
    draws_x, draws_y = [], []
    rng = random.Random(seed)
    for _ in range(reps):
        sample = rng.choices(totals, k=len(totals))
        sizes, xs, ys = zip(*sample)
        n = sum(sizes)
        draws_x.append(sum(xs)/n)
        draws_y.append(sum(ys)/n)
    result = []
    for i, draws in ((1, draws_x), (2, draws_y)):
        cuts = quantiles(draws, n=40, method="inclusive")
        result.append(dict(estimate=mean(row[i] for row in vectors), ci95=[cuts[0], cuts[-1]]))
    return result


def compare(rows, base, arm, reps, seed):
    counts = Counter()
    flips = []
    for group, events in rows:
        local = Counter(transition(e["arms"][base], e["arms"][arm]) for e in events)
        n = len(events)
        counts.update(local)
        flips.append((group, (local["rescue"]-local["harm"])/n, 1 - local["unchanged"]/n))
    delta, flip = estimate(flips, reps, seed)
    pairs = sum(counts.values())
    return dict(questions=len(rows), groups=len({g for g, _ in rows}), pairs=pairs,
                counts={k: counts[k] for k in ("unchanged", "harm", "rescue", "wrong_to_other_wrong",
                                                "correct_to_other_correct")},
                delta_accuracy=delta, flip_rate=flip)


def summarizeset(questions, reps, seed):
    rows = [(q["group"], q["events"]) for q in questions]
    n_pairs = sum(len(e) for _, e in rows)
    rates, ties = {}, {}
    for arm in questions[0]["events"][0]["arms"]:
        rates[arm] = mean(mean(e["arms"][arm]["correct"] for e in evs) for _, evs in rows)
        ties[arm] = sum(e["arms"][arm]["top_tie"] for _, evs in rows for e in evs)
    ties["F_questions"] = sum(q["full"]["top_tie"] for q in questions)
    comparison = {key: compare(rows, left, right, reps, seed) for key, (left, right) in CONTRASTS.items()}
    # All paired outputs below are evaluated on the same surviving IDs.
    rankings = {}
    for arm in ("M", "D", "P_blank", "P_unused", "M_T"):
        rankings[arm] = {
            metric: mean(mean(e["arms"][arm][metric] for e in evs) for _, evs in rows)
            for metric in ("top2_margin", "gold_best_rank")}
        rankings[arm]["inversion_fraction_vs_M"] = mean(
            mean(inversions(e["arms"]["M"], e["arms"][arm]) for e in evs) for _, evs in rows)

    f_rows = [(q["group"], q["events"]) for q in questions if q["full"]["correct"]]
    harmed = [(group, sum(not e["arms"]["D"]["correct"] for e in evs), len(evs)) for group, evs in f_rows]
    conditional = estimate([(group, n / k, float(n > 0)) for group, n, k in harmed], reps, seed)
    tail = {}
    for name, nonlast in (("nonlast", True), ("already_last", False)):
        selected = [(g, [e for e in evs if e["nonlast"] == nonlast]) for g, evs in rows]
        selected = [(g, evs) for g, evs in selected if evs]
        paired = []
        for g, evs in selected:
            def change_rate(base):
                return mean(e["arms"][base]["winner"] != e["arms"]["D"]["winner"] for e in evs)
            paired.append((g, change_rate("M_T") - change_rate("M"), 0))
        tail[name] = {"D-M": compare(selected, "M", "D", reps, seed),
                      "D-M_T": compare(selected, "M_T", "D", reps, seed),
                      "tail_minus_original_flip_rate": estimate(paired, reps, seed)[0]}
    repeat_errors = [q["replay_error"] for q in questions if q["replay_error"] is not None]
    p_diff = comparison["P_unused-P_blank"]["flip_rate"]
    return dict(questions=len(rows), groups=len({g for g, _ in rows}), pairs=n_pairs,
                calls=sum(q["calls"] for q in questions), repeat_questions=len(repeat_errors),
                max_abs_replay_logit_diff=max(repeat_errors, default=None), accuracy=rates, top_ties=ties,
                contrasts=comparison, tail_by_position=tail, surviving_rankings=rankings,
                placeholder_agreement=dict(estimate=1-p_diff["estimate"], ci95=[1-v for v in reversed(p_diff["ci95"])]),
                F_correct=dict(questions=len(f_rows), harmed_questions=sum(n > 0 for _, n, _ in harmed),
                               pairs=sum(k for _, _, k in harmed), harmful_pairs=sum(n for _, n, _ in harmed),
                               harm_rate_question_weighted=conditional[0], any_harm_rate=conditional[1]))


def run(directory, reps, seed):
    filenames = ("pilot_inputs.jsonl", "pilot_labels.jsonl", "predictions.jsonl")
    inputs, labels, predictions = [indexed(read_jsonl(directory / name), ("dataset", "id")) for name in filenames]
    require(inputs and inputs.keys() == labels.keys() == predictions.keys(), "Incomplete question coverage")
    groups = defaultdict(list)
    cases = []
    for key in sorted(inputs):
        try:
            q, harms = score_question(inputs[key], labels[key], predictions[key])
        except (ValueError, TypeError, KeyError, IndexError) as exc:
            raise ValueError(f"{key}: {exc}") from exc
        groups[key[0]].append(q)
        cases.extend(harms)
    summary = dict(inputs_sha256={name: digest(directory/name) for name in filenames},
                   bootstrap_replicates=reps, bootstrap_seed=seed,
                   method="Means weight questions equally. Resample group_id clusters within each dataset. "
                          "Exact ties follow the original candidate order. Rates are fractions.",
                   datasets={ds: summarizeset(qs, reps, seed) for ds, qs in groups.items()})
    require(sum(r["F_correct"]["harmful_pairs"] for r in summary["datasets"].values()) == len(cases), "CSV count mismatch")
    path = directory / "harmful_deletions.csv"
    with path.with_suffix(".csv.pending").open("w", encoding="utf-8-sig", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=CSV_FIELDS)
        writer.writeheader()
        writer.writerows(cases)
    path.with_suffix(".csv.pending").replace(path)
    path = directory / "summary.json"
    path.with_suffix(".json.pending").write_text(json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False)+"\n",
                                                 encoding="utf-8")
    path.with_suffix(".json.pending").replace(path)
    print("Dataset | Q/pairs | F-correct harmed Q / Q | F-correct harmful drops / drops | M->D H/R | "
          "D-M delta pp [95%] | D:M / Pblank:M / Punused:M / D:M_T flips")
    for ds, row in summary["datasets"].items():
        f, c = row["F_correct"], row["contrasts"]
        dm = c["D-M"]
        d = dm["delta_accuracy"]
        changes = [str(c[k]["pairs"] - c[k]["counts"]["unchanged"]) for k in ("D-M","P_blank-M","P_unused-M","D-M_T")]
        print(f"{ds} | {row['questions']}/{row['pairs']} | {f['harmed_questions']}/{f['questions']} | "
              f"{f['harmful_pairs']}/{f['pairs']} | {dm['counts']['harm']}/{dm['counts']['rescue']} | "
              f"{100*d['estimate']:.2f} [{100*d['ci95'][0]:.2f}, {100*d['ci95'][1]:.2f}] | {' / '.join(changes)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dir", type=Path, default=ROOT / "results/kev_deletion_pilot_v1")
    parser.add_argument("--bootstrap", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=20261128)
    args = parser.parse_args()
    if args.bootstrap < 2:
        parser.error("--bootstrap must be at least 2")
    run(args.dir, args.bootstrap, args.seed)
