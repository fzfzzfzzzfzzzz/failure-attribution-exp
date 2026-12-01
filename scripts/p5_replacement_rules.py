"""Replay replacement rules on sealed Kev path-review responses."""

import argparse
from collections import Counter
import csv
from decimal import Decimal
import json
from pathlib import Path

from p3f_common import OUT, ROOT
from fa_exp.eval.score import score_pair
from fa_exp.io import read_json, read_jsonl, sha256_file, write_json, write_jsonl
from p2_common import body_hash, public_actor
from p5_context_pilot import sealed_run
from p5_path_evidence_pilot import TAG, validate
from p5_union_pilot import MARGIN, PROTECT, SWITCH, choose_review


RULES = {
    "original": f"review top probability >= {SWITCH} and review top-two margin >= {MARGIN}",
    "margin_only": f"review top-two margin >= {MARGIN}",
    "combined_confidence": f"review top-two margin >= {MARGIN} and the product of the two "
                           "challenger-to-base odds is strictly greater than one",
}
BASELINES = ("p3_kev", "excerpt_review", "original")
METHODS = (*BASELINES, "margin_only", "combined_confidence")
GATE = "Step strictly higher and Joint not lower than all three baselines"


def replacements(base_answer, review_answer):
    base, challenger = base_answer["choice"], review_answer["choice"]
    base_probs, review_probs = base_answer["probabilities"], review_answer["probabilities"]
    top, second = sorted(review_probs.values(), reverse=True)[:2]
    if review_probs[challenger] != top or base_probs[base] != max(base_probs.values()):
        raise ValueError("recorded winner does not match the probability vector")
    margin = top - second
    has_margin = challenger != base and margin >= MARGIN
    # Compare the same two steps in each response. Cross multiplication avoids zero denominators.
    product_challenger = Decimal(str(base_probs[challenger])) * Decimal(str(review_probs[challenger]))
    product_base = Decimal(str(base_probs[base])) * Decimal(str(review_probs[base]))
    selections = dict(original=choose_review(base, review_answer),
                      margin_only=challenger if has_margin else base,
                      combined_confidence=challenger if has_margin and product_challenger > product_base else base)
    details = dict(challenger=challenger, review_top_p=top, review_runner_up_p=second,
                   review_margin=round(margin, 8), base_top_p=base_probs[base], base_challenger_p=base_probs[challenger],
                   review_base_p=review_probs[base], product_challenger=float(product_challenger),
                   product_base=float(product_base))
    return selections, details


def replay(case, row):
    if (row["trace_id"], row["request_sha256"], row["candidate_pools"], row["route"]) != (
            case["trace_id"], case["sha256"], case["fixed_pools"], case["fixed_route"]):
        raise ValueError("archived candidates, route or base input changed")
    base_answer = row["response"]["answers"]["decisive_step"]
    base = row["methods"]["p3_kev"]["pred_step_id"]
    if base != base_answer["choice"] or case["fixed_pools"]["kev_top1"] != [base]:
        raise ValueError("archived base predictions disagree")
    decisions, details = dict.fromkeys(RULES, base), None
    if row["route"] == "review":
        source = row["review_call_source"]["path_review"]
        call = row["review_calls"][source]
        answer = call["response"]["answers"]["decisive_step"]
        if (set(answer["probabilities"]) != set(case["fixed_pools"]["union"])
                or body_hash(call["request"]) != case["path_sha256"]
                or call["response"]["usage"]["input_tokens"] > case["budget"]):
            raise ValueError("archived review evidence, candidates or budget changed")
        decisions, details = replacements(base_answer, answer)
    if decisions["original"] != row["methods"]["path_review"]["pred_step_id"]:
        raise ValueError("original rule failed to reproduce the recorded live decision")
    return dict(p3_kev=base, excerpt_review=row["methods"]["excerpt_review"]["pred_step_id"], **decisions), details


def score(plan_path, run, output):
    plan = read_json(plan_path)
    validate(plan)
    status, archived = sealed_run(run)
    ids = [case["trace_id"] for case in plan["cases"]]
    if status["plan_sha256"] != sha256_file(plan_path) or status["split"] != plan["split"] or list(archived) != ids:
        raise ValueError("prediction archive does not match the frozen plan")
    # Compute all replacement decisions before opening the scoring labels.
    replayed = {case["trace_id"]: replay({**case, "budget": plan["budget"]}, archived[case["trace_id"]])
                for case in plan["cases"]}
    wanted = set(ids)
    labels = {row["trace_id"]: {key: row[key] for key in ("gold_step_ids", "gold_agent_ids")}
              for row in read_jsonl(OUT / "evaluation" / TAG / plan["split"] / "scored_predictions.jsonl")
              if row["trace_id"] in wanted}
    rows = []
    for case in plan["cases"]:
        key = case["trace_id"]
        decisions, details = replayed[key]
        actors = {step["step_id"]: public_actor(step["agent_id"]) for step in case["headers"]}
        row = dict(trace_id=key, route=case["fixed_route"], **labels[key], evidence_probability=details, methods={})
        for method, step in decisions.items():
            pred = dict(pred_step_id=step, pred_agent_id=actors[step], valid_output=True)
            row["methods"][method] = dict(**pred, **score_pair(pred, labels[key]), switched=step != decisions["p3_kev"])
        rows.append(row)

    metrics = {}
    for method in METHODS:
        counts = Counter()
        for row in rows:
            pred, base = row["methods"][method], row["methods"]["p3_kev"]
            counts["replacements"] += pred["switched"]
            counts["wrong_replacements"] += pred["switched"] and not pred["step_correct"]
            for axis in ("step", "joint"):
                field = f"{axis}_correct"
                counts[field] += pred[field]
                counts[f"{axis}_rescued"] += pred[field] and not base[field]
                counts[f"{axis}_harmed"] += base[field] and not pred[field]
        metrics[method] = dict(n=len(rows), **counts,
                               step=counts["step_correct"] / len(rows), joint=counts["joint_correct"] / len(rows))

    eligible = [rule for rule in RULES if rule not in BASELINES and all(
        metrics[rule]["step"] > metrics[baseline]["step"] and metrics[rule]["joint"] >= metrics[baseline]["joint"]
        for baseline in BASELINES)]
    summary = dict(split=plan["split"], new_model_calls=0, gate_rule=GATE, rules=RULES, review_protect=PROTECT,
                   routes=dict(Counter(row["route"] for row in rows)), metrics=metrics,
                   heldout_eligible=eligible if plan["split"] == "dev" else [],
                   plan_sha256=status["plan_sha256"], prediction_sha256=status["prediction_sha256"],
                   protocol_hash=plan["p3_protocol_hash"], analysis_sha256=sha256_file(Path(__file__)))
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / "metrics.json", summary)
    write_jsonl(output / "decisions.jsonl", rows)
    with (output / "metrics.csv").open("x", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=["method", *metrics["original"]])
        writer.writeheader()
        writer.writerows(dict(method=name, **results) for name, results in metrics.items())
    print(json.dumps({key: summary[key] for key in ("split", "metrics", "heldout_eligible")}, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    score(args.plan, args.run, args.output)
