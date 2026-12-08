"""Run grouped out-of-fold Who&When and frozen cross-task MCQ evaluations."""

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path

from choice_response_analysis import (BLOCKS, SIMPLE, agent_result, average_cost, digest,
                                      features, fit, interval, lines, score, table,
                                      transition, winner, write_json, write_line)


WHO = "Who&When"
MCQ = ("CommonsenseQA", "AQuA-RAT")
FOLD_SEED = "choice-response-who-sourcegroup-crossval-v1"
FOLDS = 5


def fold_assignments(rows):
    groups = sorted({r["group"] for r in rows},
                    key=lambda g: hashlib.sha256((FOLD_SEED + "|" + g).encode()).digest())
    if len(groups) < FOLDS:
        raise ValueError("Who&When needs at least five distinct source groups")
    return {g: i % FOLDS for i, g in enumerate(groups)}


def answer(row, method, models):
    if method in BLOCKS:
        names = [g + "." + k for g in BLOCKS[method] for k in row["blocks"][g]]
        if models[method]["names"] != names:
            raise ValueError(f"Feature schema differs from frozen {method} scorer")
    scores = score(row, method, models)
    return winner(scores, row["pool"]), scores


def summary(records, seed, draws):
    return {**transition(records), **interval(records, seed, draws)}


def run_cv(rows, gold, metadata, l2, seed, draws, details):
    folds = fold_assignments(rows)
    summaries, checkpoints = [], []
    records = defaultdict(list)
    methods = [*SIMPLE, *BLOCKS]
    agent_counts, joint_counts = defaultdict(int), defaultdict(int)
    for fold in range(FOLDS):
        train = [r for r in rows if folds[r["group"]] != fold]
        val = [r for r in rows if folds[r["group"]] == fold]
        training_gold = {(WHO, r["qid"]):gold[WHO, r["qid"]] for r in train}
        models = {name:fit(train, name, training_gold, l2) for name in BLOCKS}
        checkpoints.append(dict(fold=fold + 1, train_groups=sorted({r["group"] for r in train}),
                                heldout_groups=sorted({r["group"] for r in val}), models=models))
        for r in val:
            old, _ = answer(r, "single", {})
            label = metadata[WHO, r["qid"]]
            accepted = gold[WHO, r["qid"]]
            if not accepted.issubset(r["pool"]):
                raise ValueError("Full Who&When pool omits accepted step")
            chosen = {}
            for m in methods:
                pred, scores = answer(r, m, models)
                chosen[m] = pred
                agent_ok = agent_result(label, pred)
                if agent_ok is None:
                    raise ValueError("Missing official agent labels")
                agent_counts[m] += int(agent_ok)
                joint_counts[m] += int(agent_ok and pred in accepted)
                write_line(details, dict(experiment="who_group_cv", model=r["model"], dataset=WHO,
                    qid=r["qid"], group=r["group"], fold=fold + 1, original_split=r["split"], method=m,
                    pool=r["pool"], scores=scores, prediction=pred, single=old, gold=sorted(accepted),
                    agent=label["candidate_agents"][pred], accepted_agents=label["gold_agents"],
                    agent_correct=agent_ok, step_correct=pred in accepted, cost=r["costs"][m]))
            for m in methods:
                refs = ["single"]
                if m in ("B3", "B4"):
                    refs += ["B2", "full_only"]
                if m == "delete_mean":
                    refs += ["mask_mean"]
                for ref in refs:
                    records[ref, m].append((r["qid"], r["group"], chosen[ref], chosen[m], accepted))
    for (ref, method), rec in records.items():
        summaries.append(dict(dataset=WHO, model=rows[0]["model"], method=method, reference=ref,
                              folds=FOLDS, **summary(rec, seed, draws), agent_accuracy=agent_counts[method]/len(rec),
                              joint_accuracy=joint_counts[method]/len(rec), **average_cost([r["costs"][method] for r in rows])))
    return summaries, checkpoints


def run_transfer(source, target, model, test, source_fit, target_fit, gold, seed, draws, details):
    results = []
    for method in BLOCKS:
        records = defaultdict(list)
        for r in test:
            y = gold[target, r["qid"]]
            if not y.issubset(r["pool"]):
                raise ValueError("Full target MCQ pool omits an accepted answer")
            new, scores = answer(r, method, source_fit["models"])
            single, _ = answer(r, "single", {})
            own, own_scores = answer(r, method, target_fit["models"])
            refs = {"single": single, "target_trained_same_method": own}
            if method in ("B3", "B4"):
                refs["source_trained_B2"], _ = answer(r, "B2", source_fit["models"])
            for name, old in refs.items():
                records[name].append((r["qid"], r["group"], old, new, y))
            write_line(details, dict(experiment="mcq_cross_task", model=model, source=source, target=target,
                qid=r["qid"], group=r["group"], split="test", method=method, pool=r["pool"], scores=scores,
                prediction=new, references=refs, target_trained_scores=own_scores, gold=sorted(y),
                cost=r["costs"][method]))
        for name, rec in records.items():
            results.append(dict(source=source, target=target, model=model, method=method, reference=name,
                                train_n=source_fit["train_n"], **summary(rec, seed, draws),
                                **average_cost([r["costs"][method] for r in test])))
    return results


def main(args):
    frozen = json.loads(args.frozen.read_text(encoding="utf8"))
    if frozen["format"] != 1:
        raise ValueError("Unrecognized validation freeze")
    seed, draws = frozen["bootstrap_seed"], frozen["bootstrap_draws"]
    fits = {(r["dataset"], r["model"]):r for r in frozen["runs"]}
    inputs = lines(args.inputs or args.labels.with_name("inputs.jsonl"))
    expected = {(r["dataset"], r["qid"]):(r["group"], r["split"]) for r in inputs}
    label_rows = lines(args.labels)
    labels = {(r["dataset"], r["qid"]):r for r in label_rows}
    if len(labels) != len(label_rows) or len(expected) != len(inputs) or set(labels) != set(expected):
        raise ValueError("Input and label identity coverage differs or has duplicates")
    gold = {k:set(v["gold"]) for k, v in labels.items()}
    runs = defaultdict(list)
    for b in lines(args.responses):
        if b["condition"] != "full":
            continue
        key = (b["dataset"], b["qid"])
        if expected[key] != (b["group"], b["split"]):
            raise ValueError("Response split or group disagrees with public input")
        if b["dataset"] == WHO or b["split"] == "test":
            runs[b["dataset"], b["model"]].append(features(b, None))
    models = sorted({model for _, model in fits})
    for model in models:
        for ds in (*MCQ, WHO):
            if set(fits[ds,model]["models"]) != set(BLOCKS):
                raise ValueError(f"Incomplete frozen methods for {ds}/{model}")
            rows = runs[ds,model]
            want = {q for (d,q),(_,s) in expected.items() if d == ds and (ds == WHO or s == "test")}
            if {r["qid"] for r in rows} != want or not rows or len(rows) != len(want):
                raise ValueError(f"Missing or duplicate full-menu responses for {ds}/{model}")
            rows.sort(key=lambda r:r["qid"])
            if ds != WHO and any(r["group"] in fits[ds,model]["train_validation_groups"] for r in rows):
                raise ValueError("Target test source group occurred in target fitting/validation")
    args.out.mkdir(parents=True, exist_ok=True)
    manifest = dict(frozen_sha256=digest(args.frozen), responses_sha256=digest(args.responses),
                    labels_sha256=digest(args.labels), script_sha256=digest(Path(__file__)),
                    feature_implementation_sha256=digest(Path(__file__).with_name("choice_response_analysis.py")),
                    cv_fold_seed=FOLD_SEED, cv_folds=FOLDS, cv_l2=frozen["l2"], bootstrap_seed=seed,
                    bootstrap_draws=draws, cv_methods=[*SIMPLE, *BLOCKS],
                    cv_scope="Five group-balanced folds on the previously studied 40-item original cohort. Compare fixed methods only.",
                    intervals="Paired group percentile bootstrap of realized held-out predictions. CV intervals condition on fitted folds and do not measure retraining variability.",
                    transfer_scope="Direct reuse of source training weights and preprocessing for B0-B4. Fixed target tests; same-method in-task reference reuses target training fit.",
                    cv_runs={})
    cv, transfer = [], []
    with (args.out / "supplement_predictions.jsonl").open("w", encoding="utf8") as details:
        for model in models:
            rows, checkpoints = run_cv(runs[WHO,model], gold, labels, frozen["l2"], seed, draws, details)
            cv.extend(rows)
            manifest["cv_runs"][model] = checkpoints
            for source, target in (MCQ, MCQ[::-1]):
                src, tgt = fits[source,model], fits[target,model]
                transfer.extend(run_transfer(source, target, model, runs[target,model], src, tgt,
                                             gold, seed, draws, details))
    table(args.out / "cv.csv", cv)
    table(args.out / "transfer.csv", transfer)
    write_json(args.out / "supplement_manifest.json", manifest)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--responses", type=Path, required=True, help="Merged responses for all splits")
    p.add_argument("--labels", type=Path, required=True)
    p.add_argument("--inputs", type=Path, help="Defaults to inputs.jsonl beside labels")
    p.add_argument("--frozen", type=Path, required=True, help="Original train/validation frozen.json")
    p.add_argument("--out", type=Path, required=True)
    main(p.parse_args())
