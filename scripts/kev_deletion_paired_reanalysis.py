"""Re-score archived stem-only MCQ predictions with paired output masks."""

import argparse
from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path
import random
from statistics import mean, quantiles

from kev_mcq_deletion_run import ARMS, REVISION, WEIGHTS, digest, read_jsonl
from kev_mcq_deletion_score import inspect_native


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/processed/kev_mcq_deletion"
RESULTS = ROOT / "results/kev_mcq_deletion"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def indexed(rows, fields):
    by_key = {tuple(row[k] for k in fields): row for row in rows}
    require(len(by_key) == len(rows), f"Duplicate rows by {fields}")
    return by_key


def load_pairs():
    sample_path = DATA / "validation_sample.jsonl"
    pred_path = RESULTS / "predictions.jsonl"
    move_path = RESULTS / "move_last.jsonl"
    sample_meta, pred_meta, move_meta = [
        json.loads(p.read_text(encoding="utf-8")) for p in
        (DATA / "manifest.json", RESULTS / "inference_manifest.json", RESULTS / "move_last_metadata.json")
    ]
    sample_hash, pred_hash = digest(sample_path), digest(pred_path)
    require(sample_meta["split"] == "validation", "Unexpected split")
    require(sample_hash == sample_meta["sample_sha256"] == pred_meta["inputs_sha256"], "Sample hash mismatch")
    require(pred_hash == pred_meta["predictions_sha256"] == move_meta["reference_sha256"], "Prediction hash mismatch")
    require(digest(move_path) == move_meta["outputs_sha256"], "Move-last hash mismatch")
    scorer_hash = digest(ROOT / "scripts/kev_mcq_deletion_run.py")
    move_hash = digest(ROOT / "scripts/kev_mcq_move_last.py")
    for manifest, idx in ((pred_meta, "shard_index"), (move_meta, "shard")):
        shards = manifest["shards"]
        require(shards and sorted(s[idx] for s in shards) == list(range(len(shards))), "Incomplete shard list")
        for shard in shards:
            require(shard["shards"] == len(shards) and shard["weights_sha256"] == WEIGHTS
                    and shard["model_revision"] == REVISION, "Shard model or count mismatch")
    require(all(s["source_sha256"] == scorer_hash and s["inputs_sha256"] == sample_hash
                for s in pred_meta["shards"]), "Inference scorer or input mismatch")
    require(all(s["source_sha256"] == move_hash and s["scorer_sha256"] == scorer_hash
                and s["data_sha256"] == sample_hash for s in move_meta["shards"]), "Move-last provenance mismatch")

    samples = indexed(read_jsonl(sample_path), ("dataset", "id"))
    preds = indexed(read_jsonl(pred_path), ("dataset", "id", "arm"))
    moves = indexed(read_jsonl(move_path), ("dataset", "id"))
    require(set(samples) == set(moves) and set(preds) == {(*q, arm) for q in samples for arm in ARMS},
            "Incomplete question/arm pairing")
    require(len(samples) == pred_meta["n_items"] and len(preds) == pred_meta["n_rows"], "Manifest count mismatch")
    for key in sorted(samples):
        yield samples[key], preds[(*key, "stem_only")], moves[key]


def winner(scores, eligible):
    """Use the first original surviving label to break an exact maximum tie."""
    top = max(scores[k] for k in eligible)
    tied = [k for k in eligible if scores[k] == top]
    return tied[0], len(tied) > 1


def score_question(item, pred, move):
    labels = [c["label"] for c in item["choices"]]
    gold = item["answerKey"]
    require(len(set(labels)) == len(labels) >= 3 and gold in labels, "Invalid choices or key")
    require(gold == pred["answerKey"] == move["gold"] and labels == pred["labels"], "Label mismatch")
    require(pred["state_sha256"] == hashlib.sha256(item["question"].encode()).hexdigest(), "Stem mismatch")
    require(list(pred["deleted"]) == labels and list(move["moved"]) == labels[:-1], "Intervention coverage mismatch")
    full = inspect_native(pred["full"], labels)
    f, f_tie = winner(full, labels)
    for probe in (pred["repeat"], move["anchor"]):
        anchor = inspect_native(probe, labels)
        require(winner(anchor, labels) == (f, f_tie) and max(abs(anchor[k] - full[k]) for k in labels) <= 1e-5,
                "Full-menu replay mismatch")

    question = defaultdict(Counter)
    for drop in labels:
        if drop == gold:
            continue
        kept = [k for k in labels if k != drop]
        reduced = pred["deleted"][drop]
        d, d_tie = winner(inspect_native(reduced, kept), kept)
        nonlast = drop != labels[-1]
        t_full = move["moved"][drop] if nonlast else move["anchor"]
        t_logits = inspect_native(t_full, kept + [drop])
        require(t_full["input_tokens"] == pred["full"]["input_tokens"] > reduced["input_tokens"]
                and t_full["state_tokens"] == pred["full"]["state_tokens"] == reduced["state_tokens"], "Token mismatch")
        for contrast, scores in (("D-M", full), ("D-M_T", t_logits)):
            base, base_tie = winner(scores, kept)
            if contrast == "D-M" and f != drop:
                require(base == f, "Output mask changed surviving winner")
            for scope in (("all", "nonlast") if nonlast else ("all",)):
                counts = question[contrast, scope]
                counts.update(pairs=1, base_correct=int(base == gold), d_correct=int(d == gold),
                              harm=int(base == gold and d != gold), rescue=int(base != gold and d == gold),
                              wrong_switch=int(base != d and gold not in (base, d)),
                              f_ok_pairs=int(f == gold), f_ok_d_wrong=int(f == gold and d != gold),
                              base_ties=int(base_tie), d_ties=int(d_tie))
    for counts in question.values():
        counts.update(f_ok_questions=int(f == gold), f_tied_questions=int(f_tie))
    return question


def effects(counts):
    n = counts["pairs"]
    delta = (counts["rescue"] - counts["harm"]) / n
    flip = (counts["harm"] + counts["rescue"] + counts["wrong_switch"]) / n
    return delta, flip


def summarize(by_dataset, reps, seed):
    """Resample whole questions within dataset, keeping the three sample sizes fixed."""
    rng = random.Random(seed)
    intervals = defaultdict(lambda: ([], []))
    effects_by_set = {ds: [effects(row) for row in rows] for ds, rows in sorted(by_dataset.items())}
    n_all = sum(map(len, by_dataset.values()))
    for _ in range(reps):
        total_delta = total_flip = 0
        for ds, values in effects_by_set.items():
            sample = rng.choices(values, k=len(values))
            delta = sum(x[0] for x in sample)
            flip = sum(x[1] for x in sample)
            intervals[ds][0].append(delta / len(values))
            intervals[ds][1].append(flip / len(values))
            total_delta += delta
            total_flip += flip
        intervals["pooled"][0].append(total_delta / n_all)
        intervals["pooled"][1].append(total_flip / n_all)

    for ds, rows in [*sorted(by_dataset.items()), ("pooled", sum(by_dataset.values(), []))]:
        counts = sum(rows, Counter())
        base = mean(row["base_correct"] / row["pairs"] for row in rows)
        d = mean(row["d_correct"] / row["pairs"] for row in rows)
        estimates = []
        for values, draws in zip(zip(*map(effects, rows)), intervals[ds], strict=True):
            cuts = quantiles(draws, n=40, method="inclusive")
            estimates.append(f"{100*mean(values):.2f} [{100*cuts[0]:.2f}, {100*cuts[-1]:.2f}]")
        require(math.isclose(d - base, mean(effects(row)[0] for row in rows), abs_tol=1e-10), "Unbalanced transitions")
        print(f"| {ds} | {len(rows)} | {counts['pairs']} | {100*base:.2f}/{100*d:.2f} | "
              f"{estimates[0]} | {estimates[1]} | {counts['harm']}/{counts['rescue']}/{counts['wrong_switch']} | "
              f"{counts['f_ok_questions']} | {counts['f_ok_d_wrong']}/{counts['f_ok_pairs']} | "
              f"{counts['f_tied_questions']}/{counts['base_ties']}/{counts['d_ties']} |")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bootstrap", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=20261128)
    args = parser.parse_args()
    if args.bootstrap < 2:
        parser.error("--bootstrap must be at least 2")
    groups = defaultdict(lambda: defaultdict(list))
    for item, pred, move in load_pairs():
        for group, counts in score_question(item, pred, move).items():
            groups[group][item["dataset"]].append(counts)
    print(f"Stem only. Question-weighted accuracy (%), D minus masked baseline (percentage points), and flip (%). "
          f"95% percentile intervals from {args.bootstrap} within-dataset question bootstraps, seed {args.seed}.")
    print("Nonlast excludes a drop already at the tail. Tie-break uses original label order. "
          "F subset uses the original full menu for both contrasts. H/R/W are raw harmed/rescued/wrong-switch counts.")
    for (contrast, scope), rows in sorted(groups.items()):
        print(f"\n{contrast}, {scope}\n")
        print("| Dataset | Questions | Pairs | Base/D acc | Delta [CI] | Flip [CI] | H/R/W | "
              "F-correct Q | D errors/F-correct pairs | Ties F-Q/base-pairs/D-pairs |")
        print("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        summarize(rows, args.bootstrap, args.seed)


if __name__ == "__main__":
    main()
