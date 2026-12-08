"""Offline dev-only test of whether a channel substitution moves the final arithmetic decision in the implied direction."""
import csv
import hashlib
import json
import re
from collections import defaultdict
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
PHASE = REPO / "results/system_one_parent_20261203"
DEV = REPO / "results/system_one_d123_20261202/dev.jsonl"


def read_rows(path):
    return [json.loads(line) for line in path.read_bytes().splitlines()]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def unique_argmax(distribution):
    if len(distribution) != 10 or abs(sum(distribution) - 1) > 1e-5:
        raise ValueError("Expected ten normalized digit probabilities")
    largest = max(distribution)
    return distribution.index(largest) if distribution.count(largest) == 1 else None


def implied_answers(question):
    expr = re.fullmatch(r"[A-Z] = \([A-Z] ([-+*]) (\d)\) mod 10\.", question["operation_lines"][-1])
    if not expr:
        raise ValueError(question["qid"])
    op, n = expr[1], int(expr[2])
    return [({"+": d+n, "-": d-n, "*": d*n}[op]) % 10 for d in range(10)]


def contrast(question, row, condition, seed, arm):
    options = {int(c["text"]): c["id"] for c in question["candidates"]}
    own = row["conditions"]["own"]
    alt = row["conditions"][condition]
    own_digit = unique_argmax(own["channel_probability"])
    alt_digit = unique_argmax(alt["channel_probability"])
    implied = implied_answers(question)
    old_option = options.get(implied[own_digit]) if own_digit is not None else None
    new_option = options.get(implied[alt_digit]) if alt_digit is not None else None
    result = dict(qid=row["qid"], depth=question["depth"], arm=arm, seed=seed,
                  condition=condition, own_parent=own_digit, other_parent=alt_digit,
                  old_implied_candidate=old_option, new_implied_candidate=new_option,
                  own_prediction=own["prediction"], other_prediction=alt["prediction"])
    if own_digit is None or alt_digit is None:
        return dict(result, eligible=False, reason="tied_channel")
    if implied[own_digit] == implied[alt_digit]:
        return dict(result, eligible=False, reason="same_implied_digit")
    if old_option is None or new_option is None:
        return dict(result, eligible=False, reason="one_or_both_digits_absent")
    i, j = row["order"].index(old_option), row["order"].index(new_option)
    change = (alt["logits"][j] - alt["logits"][i]) - (own["logits"][j] - own["logits"][i])
    a, b = own["prediction"], alt["prediction"]
    return dict(result, eligible=True, reason=None, logit_margin_change=change,
                old_to_new=(a == old_option and b == new_option),
                new_to_old=(a == new_option and b == old_option),
                gained_new=(a != new_option and b == new_option),
                lost_new=(a == new_option and b != new_option))


def summarize(rows):
    valid = [r for r in rows if r["eligible"]]
    out = dict(total=len(rows), eligible=len(valid), positive_margin=sum(r["logit_margin_change"] > 0 for r in valid),
               mean_margin_change=(sum(r["logit_margin_change"] for r in valid)/len(valid) if valid else None))
    for key in ("old_to_new", "new_to_old", "gained_new", "lost_new"):
        out[key] = sum(r[key] for r in valid)
    return out


def main():
    public = {q["qid"]: q for q in read_rows(DEV)}
    assert len(public) == 128
    hashes = {DEV.name: sha(DEV)}
    records, grouped = [], defaultdict(list)
    for arm in ("answer", "fixed", "parent"):
        for seed in (101, 211, 307):
            path = PHASE / "run/predictions/dev" / f"{arm}_s{seed}.jsonl"
            rows = read_rows(path)
            assert set(public) == {r["qid"] for r in rows} and len(rows) == len(public)
            hashes[path.name] = sha(path)
            for row in rows:
                for name in ("same_depth_donor", "self_argmax_shift"):
                    result = contrast(public[row["qid"]], row, name, seed, arm)
                    records.append(result)
                    for depth in ("all", str(result["depth"])):
                        grouped[arm, seed, name, depth].append(result)
    dest = PHASE / "semantics"
    dest.mkdir(exist_ok=True)
    with (dest/"items.jsonl").open("x", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, allow_nan=False) + "\n")
    summary = [dict(arm=k[0], seed=k[1], condition=k[2], depth=k[3], **summarize(v))
               for k, v in grouped.items()]
    with (dest/"summary.csv").open("x", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=summary[0].keys())
        writer.writeheader()
        writer.writerows(summary)
    with (dest/"verification.json").open("x", encoding="utf-8") as f:
        json.dump(dict(input_sha256=hashes, rows=len(records), code_sha256=sha(Path(__file__))), f, indent=2)


if __name__ == "__main__":
    main()
