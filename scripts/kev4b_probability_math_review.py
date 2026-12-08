"""Score every switched AQuA raw/ring decision against the key and blinded math review."""
import argparse
from collections import Counter
import json
from pathlib import Path

from kev4b_probability_design import OUT, dump, read, sha


OPTIONS = "ABCDE"
STATUSES = ("unique", "invalid", "ambiguous", "unresolved")
CONVENTION = "train:22956"


def index(rows):
    result = {}
    for row in rows:
        qid = row["qid"]
        if qid in result:
            raise ValueError(f"Duplicate question {qid}")
        result[qid] = row
    return result


def outcome(raw, ring, key):
    if ring == key:
        return "rescued"
    if raw == key:
        return "harmed"
    return "neither"


def counts(outcomes):
    c = Counter(outcomes)
    return dict(n=c.total(), rescued=c["rescued"], harmed=c["harmed"], neither=c["neither"],
                net=c["rescued"] - c["harmed"])


def scenario(rows, status_field, outcome_field):
    groups = {s: [q for q in rows if q[status_field] == s] for s in STATUSES}
    unique = counts(q[outcome_field] for q in groups["unique"])
    uncertain = len(groups["ambiguous"]) + len(groups["unresolved"])
    return {
        "counts_by_status": {s: len(group) for s, group in groups.items()},
        "unique_only": unique,
        "official_by_review_status": {
            s: counts(q["official_outcome"] for q in group) for s, group in groups.items()
        },
        "unique_official_key_disagreements": [
            q["qid"] for q in groups["unique"]
            if (q["conventional_answer"] if outcome_field == "conventional_outcome" else q["answer"]) != q["official_key"]
        ],
        "net_bounds_invalid_neutral_ambiguous_unrestricted": [
            unique["net"] - uncertain, unique["net"] + uncertain
        ],
    }


def summarize(rows):
    return {
        "switched": len(rows),
        "official": counts(q["official_outcome"] for q in rows),
        "as_reviewed": scenario(rows, "status", "review_outcome"),
        "remainder_conservative": scenario(rows, "conservative_status", "review_outcome"),
        "remainder_conventional_D": scenario(rows, "conventional_status", "conventional_outcome"),
    }


def audit(directory):
    dest = directory / "math_review"
    pred_path = directory / "binary/blind.jsonl"
    label_path = directory / "labels.jsonl"
    input_path = directory / "inputs.jsonl"
    if sha(pred_path) != (directory / "binary/blind.sha256").read_text().strip():
        raise ValueError("Frozen binary prediction hash mismatch")
    source_paths = [pred_path, label_path, input_path]
    predictions, labels, inputs = [
        index(q for q in read(path) if q["dataset"] == "AQuA-RAT") for path in source_paths
    ]
    if predictions.keys() != labels.keys() or predictions.keys() != inputs.keys():
        raise ValueError("AQuA prediction, label and input identifiers disagree")
    if Counter(q["split"] for q in predictions.values()) != {"confirm": 64, "reserve": 64, "external": 22}:
        raise ValueError("Wrong AQuA panel sizes")

    reviews = {}
    for i in range(3):
        qpath, spath = (dest / f"{prefix}_{i}.jsonl" for prefix in ("questions", "solutions"))
        source_paths.extend([qpath, spath])
        questions, solutions = index(read(qpath)), index(read(spath))
        if len(questions) != 17 or questions.keys() != solutions.keys() or reviews.keys() & solutions.keys():
            raise ValueError(f"Missing or repeated question in review partition {i}")
        for qid, q in questions.items():
            if q != {k: inputs[qid][k] for k in ("qid", "evidence", "candidates")}:
                raise ValueError(f"Blinded question differs from canonical input: {qid}")
            s = solutions[qid]
            valid_answer = s["answer"] in list(OPTIONS) if s["status"] == "unique" else s["answer"] is None
            if s["status"] not in STATUSES or not valid_answer or not s["reason"].strip():
                raise ValueError(f"Invalid blinded review row: {qid}")
            reviews[qid] = dict(s, review_partition=i)

    adjudicated = []
    for qid, p in predictions.items():
        ids = [c["id"] for c in inputs[qid]["candidates"]]
        if ids != list(OPTIONS) or p["split"] != inputs[qid]["split"]:
            raise ValueError(f"Unexpected answer order or split: {qid}")
        raw, ring = [ids[max(range(5), key=p["probs"][m].__getitem__)] for m in ("raw", "ring")]
        if raw != ids[p["a"]]:
            raise ValueError(f"Raw winner disagrees with saved original: {qid}")
        if raw == ring:
            continue
        if qid not in reviews:
            raise ValueError(f"Missing independent math review for switched question {qid}")
        s = reviews[qid]
        key, = labels[qid]["gold"]
        if key not in ids:
            raise ValueError(f"Invalid official answer: {qid}")
        convention = qid == CONVENTION
        answer = "D" if convention else s["answer"]
        adjudicated.append(dict(
            **s, split=p["split"], raw=raw, ring=ring, official_key=key,
            official_outcome=outcome(raw, ring, key),
            review_outcome=outcome(raw, ring, s["answer"]) if s["status"] == "unique" else None,
            conservative_status="ambiguous" if convention else s["status"],
            conventional_status="unique" if convention else s["status"], conventional_answer=answer,
            conventional_outcome=outcome(raw, ring, answer) if answer else None,
        ))
    if set(reviews) != {q["qid"] for q in adjudicated} or CONVENTION not in reviews:
        raise ValueError("Review identifiers do not match switched identifiers")
    main = [q for q in adjudicated if q["split"] in ("confirm", "reserve")]
    external = [q for q in adjudicated if q["split"] == "external"]
    if (len(main), len(external)) != (40, 11):
        raise ValueError("Expected 40 main and 11 external switches")

    summary = {
        "scope": "All fresh AQuA-RAT questions where the raw and ring winners differ. Each received one blinded question-only review across three disjoint batches.",
        "outcomes": "A rescue means ring alone matches the key. A harm means raw alone matches. Neither means both missed.",
        "sensitivity": "As reviewed uses the literal least nonnegative solution on train:22956. The conservative scenario calls it ambiguous. The conventional scenario requires positive quotients and uses 548 (D). Each net bound assigns zero to invalid items and allows every ambiguous or unresolved switch to range from one harm to one rescue. Bounds are worst cases, not confidence intervals.",
        "total_questions_before_switch_selection": dict(main=128, external=22),
        "panels": {name: summarize(rows) for name, rows in (
            ("main", main), ("external", external), ("all", adjudicated),
            ("confirm", [q for q in main if q["split"] == "confirm"]),
            ("reserve", [q for q in main if q["split"] == "reserve"]),
        )},
        "input_sha256": {path.relative_to(directory).as_posix(): sha(path) for path in source_paths},
    }
    (dest / "adjudicated.jsonl").write_bytes(dump(adjudicated))
    (dest / "summary.json").write_bytes((json.dumps(summary, ensure_ascii=False, indent=2) + "\n").encode("utf-8"))
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=OUT)
    result = audit(parser.parse_args().directory)
    for panel in ("main", "external"):
        data = result["panels"][panel]
        print(panel, data["official"], data["as_reviewed"]["unique_only"])
