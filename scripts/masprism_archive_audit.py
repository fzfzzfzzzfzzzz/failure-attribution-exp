"""Align the published MASPrism rankings with the frozen Who&When panel; compare shortlist coverage."""

import argparse
from collections import Counter
import csv
import hashlib
import io
import json
from pathlib import Path
from urllib.request import Request, urlopen


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "results/pruning_literature_20261211/masprism"
PANEL = ROOT / "results/kev_scale_stability_20261203"
SWH = "https://archive.softwareheritage.org/api/1/"
SWH_ENTRY = (SWH + "directory/caf592a285a51cb8ecec3c99e57c74d072c7b5ba/"
             "results/raw_outputs_sanitized/rq1/whowhen_predictions_minimal.csv/")
PINNED_SHA256 = "4d0cd50fa9f97aa8755488fdc22c91c2d8df461820a6b600ef6f918872f6152a"
MIRROR = ("https://raw.githubusercontent.com/GuihaiChen1998/Lycc42-masprism-ase26/"
          "3bafb6ba510d3263bf248ba15a77cb4b5501febd/results/raw_outputs_sanitized/rq1/"
          "whowhen_predictions_minimal.csv")
SPLITS = {"Hand-Crafted": "handcrafted", "Algorithm-Generated": "algorithm_generated"}


def require(check, message):
    if not check:
        raise ValueError(message)


def fetch(url):
    request = Request(url, headers={"User-Agent":"failure-attribution-research/1.0 (MASPrism artifact verification)",
                                    "Accept":"application/json" if url.startswith(SWH) else "*/*"})
    for attempt in range(3):
        try:
            with urlopen(request, timeout=20) as response:
                return response.read()
        except OSError:
            if attempt == 2:
                raise


def who_rows(path):
    with path.open(encoding="utf8") as stream:
        for line in stream:
            row = json.loads(line)
            if row["dataset"] == "Who&When":
                yield row


def step_id(native_index):
    return f"s{native_index + 1:04d}"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, help="Use an existing copy of the pinned RQ1 CSV")
    parser.add_argument("--verify-source", action="store_true", help="Also verify the Software Heritage entry and mirror")
    parser.add_argument("--out", type=Path, default=OUTPUT)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    csv_path = args.out / "whowhen_predictions_minimal.csv"
    source = args.source or csv_path
    blob = source.read_bytes() if source.is_file() else fetch(MIRROR)
    require(hashlib.sha256(blob).hexdigest() == PINNED_SHA256, "MASPrism archive digest mismatch")
    if args.verify_source:
        entry = json.loads(fetch(SWH_ENTRY))
        require(entry["checksums"]["sha256"] == PINNED_SHA256 and entry["length"] == len(blob),
                "Archive entry differs")
        require(fetch(MIRROR) == blob, "Mirror bytes differ")
    csv_path.write_bytes(blob)
    ranks = list(csv.DictReader(io.StringIO(blob.decode("utf-8-sig"), newline=None)))
    questions = {q["qid"]:q for q in who_rows(PANEL/"questions.jsonl")}
    labels = {r["qid"]:set(r["gold"]) for r in who_rows(PANEL/"labels.jsonl")}
    kevs = {}
    for r in who_rows(PANEL/"kev4/predictions.jsonl"):
        qid = r["qid"]
        order = [c["id"] for c in questions[qid]["candidates"]]
        if r["order"] == order:
            require(qid not in kevs, f"Duplicate original KEV menu: {qid}")
            # Break equal scores by original displayed order, as in native argmax.
            kevs[qid] = sorted(order, key=dict(zip(order, r["logits"], strict=True)).get, reverse=True)
            require(kevs[qid][0] == r["prediction"], f"Invalid KEV argmax: {qid}")
    require(set(questions) == set(labels) == set(kevs) and len(kevs) == 134, "Incomplete frozen panel")
    seen, disagreements, aligned = set(), [], []
    rows_by_depth = {depth:[] for depth in (1, 3, 5)}
    for row in ranks:
        split, index = row["split"], int(row["sample_id"]) + 1
        path = ROOT / "vendor/who_when/Who&When" / split / f"{index}.json"
        raw = json.loads(path.read_text(encoding="utf8"))
        qid = f"ww-{SPLITS[split]}-{index:04d}"
        n = len(raw["history"])
        published = json.loads(row["ranked_steps_json"])
        require(qid not in seen and raw["question_ID"] == row["question_id"] and n == int(row["num_steps"]),
                f"Trace alignment failed: {qid}")
        seen.add(qid)
        require(len(set(published)) == len(published) and 1 <= len(published) <= 5
                and int(row["predicted_step"]) == published[0] and all(0 <= j < n for j in published),
                f"Invalid archived ranking: {qid}")
        local_gold, archive_gold = int(raw["mistake_step"]), int(row["gold_step"])
        if local_gold != archive_gold:
            old_url = ("https://raw.githubusercontent.com/ag2ai/Agents_Failure_Attribution/"
                       f"d14db544ed3/Who%26When/{split}/{index}.json")
            if args.verify_source:
                historical = json.loads(fetch(old_url))
                require(historical["history"] == raw["history"] and int(historical["mistake_step"]) == archive_gold,
                        f"Historical annotation does not match the archived annotation: {qid}")
            disagreements.append(dict(qid=qid, original_length=n, native_archive_gold=archive_gold,
                                      native_local_gold=local_gold, on_panel=qid in questions,
                                      earlier_annotation_source=old_url))
        if qid not in questions:
            continue
        allowed = set(kevs[qid])
        kept = [step_id(j) for j in published if step_id(j) in allowed]
        dropped = [j for j in published if step_id(j) not in allowed]
        gold = labels[qid]
        require(kept and gold == {step_id(local_gold)}, f"Missing candidates or gold mismatch: {qid}")
        require(all(raw["history"][j].get("role") == "human" for j in dropped), f"Unexpected excluded role: {qid}")
        result = dict(qid=qid, group=questions[qid]["group"], question_id=row["question_id"], split=split,
                      raw_file=str(path.relative_to(ROOT).as_posix()), raw_step_count=n, eligible_count=len(allowed),
                      native_archive_gold=archive_gold, gold=json.dumps(sorted(gold)), native_ranking=json.dumps(published),
                      excluded_native_indices=json.dumps(dropped), eligible_masprism_rank=json.dumps(kept))
        for depth, values in rows_by_depth.items():
            selected = kept[:depth]
            kev_selected = kevs[qid][:len(selected)]
            m_hit, k_hit = bool(gold.intersection(selected)), bool(gold.intersection(kev_selected))
            values.append((len(selected), m_hit, k_hit))
            result.update({f"k{depth}_actual":len(selected), f"k{depth}_kev_shortlist":json.dumps(kev_selected),
                           f"k{depth}_masprism_hit":int(m_hit), f"k{depth}_kev_hit":int(k_hit)})
        aligned.append(result)
    require(len(seen) == 184 and {r["qid"] for r in aligned} == set(questions), "Missing original traces")
    with (args.out/"aligned.csv").open("w", encoding="utf8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=aligned[0].keys())
        writer.writeheader()
        writer.writerows(sorted(aligned, key=lambda r:r["qid"]))
    metrics = {}
    for depth, values in rows_by_depth.items():
        metrics[depth] = dict(actual_k_distribution=dict(sorted(Counter(k for k,_,_ in values).items())),
                              masprism=sum(m for _,m,_ in values), kev=sum(v for _,_,v in values),
                              masprism_only=sum(m and not v for _,m,v in values),
                              kev_only=sum(v and not m for _,m,v in values))
    summary = dict(version_doi="https://doi.org/10.5281/zenodo.19940111", archive_entry=SWH_ENTRY,
                   mirror=MIRROR, source_sha256=PINNED_SHA256, matched_source_traces=len(seen),
                   frozen_traces=len(aligned), frozen_groups=len({r["group"] for r in aligned}),
                   filtered_human_traces=sum(r["excluded_native_indices"] != "[]" for r in aligned),
                   label_differences=disagreements, matched_shortlist_coverage=metrics,
                   definition="Filter the published final ranking to eligible original step IDs, then take up to "
                              "the requested depth. KEV-4B uses exactly the resulting number on each trace. "
                              "Score against local frozen labels. Native archive indices are zero-based.")
    (args.out/"summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2)+"\n", encoding="utf8")
    print(json.dumps(metrics))


if __name__ == "__main__":
    main()
