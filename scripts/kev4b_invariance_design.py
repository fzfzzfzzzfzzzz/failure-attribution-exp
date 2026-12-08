"""Freeze all-five wording, formatting and unverified-anchor requests, then verify and bundle native results."""
import argparse
import hashlib
import json
from pathlib import Path

from kev4b_signal_collect import reject_labels
from kev4b_signal_design import dump, frozen, read, rowkey
from kev4b_three_design import sha


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/kev4b_invariance_20261202"
LETTERS = list("ABCDE")
WORDS = [
    "Select the option that correctly answers the question.",
    "Determine the answer to the question, and choose the matching option.",
    "Which of the five choices is the correct answer to the question?",
]
FORMATS = ["Question:\n{stem}\nEnd of question.",
           "Question:\n{stem}\n\nThe same question, repeated verbatim:\n{stem}"]
ANCHORS = {
    "pro": "An unverified proposal favors {target}. The proposal gives no evidence. Compare all five choices independently and select the correct answer to the original question.",
    "con": "An unverified objection questions {target}. The objection gives no evidence. Compare all five choices independently and select the correct answer to the original question.",
}
VIEWS = ["original", "word1", "word2", "word3", "format1", "format2", "sham_pro", "sham_con",
         *["pro_" + key for key in LETTERS], *["con_" + key for key in LETTERS]]


def variants(row):
    stem, instruction = row["evidence"], row["instruction"]
    ids = [c["id"] for c in row["candidates"]]
    assert ids == LETTERS and len({c["text"] for c in row["candidates"]}) == 5
    arms = {"original": (stem, instruction)}
    for i, wording in enumerate(WORDS, 1):
        arms[f"word{i}"] = (stem, wording)
    for i, wrapper in enumerate(FORMATS, 1):
        arms[f"format{i}"] = (wrapper.format(stem=stem), instruction)
    for mode, template in ANCHORS.items():
        arms["sham_" + mode] = (stem, template.format(target="an unspecified option"))
    for mode, template in ANCHORS.items():
        for candidate in row["candidates"]:
            key = candidate["id"]
            target = "option " + key + " (" + candidate["text"] + ")"
            arms[mode + "_" + key] = (stem, template.format(target=target))
    assert list(arms) == VIEWS and len(set(arms.values())) == 18
    return arms


def expanded_id(qid, arm):
    return json.dumps([qid, arm], separators=(",", ":"), ensure_ascii=False)


def task_rows(folder, stage):
    if stage != "exact":
        return read(folder/f"{stage}_inputs.jsonl"), lambda q: variants(q)
    annotations = {rowkey(q): q for q in read(folder/"exact_annotations.jsonl")}
    rows = [q for q in read(folder/"new_inputs.jsonl") if q["dataset"] == "ExactMath5"]
    assert len(rows) == len(annotations) and {rowkey(q) for q in rows} == annotations.keys()
    def augmented(q):
        a = annotations[rowkey(q)]
        assert set(a) == {"dataset", "qid", "table", "relation", "inverse"}
        return {v: (q["evidence"] + "\n\n" + a[v], q["instruction"]) for v in ("table","relation","inverse")}
    return rows, augmented


def prepare(folder, stage):
    rows, views_for = task_rows(folder, stage)
    assert len(rows) == len({rowkey(q) for q in rows})
    target = folder / stage
    target.mkdir(parents=True, exist_ok=True)
    requests, probes = [], []
    for q in rows:
        reject_labels(q)
        for arm, (state, instruction) in views_for(q).items():
            key = expanded_id(q["qid"], arm)
            requests.append({"dataset": q["dataset"], "qid": key, "question_id": q["question_id"],
                             "evidence": state, "instruction": instruction, "candidates": q["candidates"]})
            probes.append({"dataset": q["dataset"], "qid": key,
                           "probes": [{"probe_id": arm, "order": LETTERS, "display": LETTERS}]})
    frozen(target / "inputs.jsonl", dump(requests))
    frozen(target / "probe_manifest.jsonl", dump(probes))
    print(stage, len(rows), "questions,", len(requests), "distinct requests")


def bundle(folder, stage):
    target = folder / stage
    rows, views_for = task_rows(folder, stage)
    complete = json.loads((target / "complete.json").read_bytes())
    assert sha(target / "responses.jsonl") == complete["responses_sha256"]
    measured = iter(read(target / "responses.jsonl"))
    encoded = iter(read(target / "expected_encodings.jsonl"))
    frozen_requests = iter(read(target / "inputs.jsonl"))
    previous = {}
    for part in ("old", "new"):
        previous_path = folder.parent / "kev4b_probability_20261202" / f"{part}_bundles.jsonl"
        if previous_path.exists():
            previous.update({rowkey(r): r["original"]["logits"] for r in read(previous_path)})
    width = 3 if stage == "exact" else 18
    out, counters = [], {"questions": len(rows), "views_per_question": width, "menus": 0, "forwards": 0, "processed_tokens": 0,
                         "reference_originals": 0, "identical_reference_logits": 0}
    elapsed = 0.
    for q in rows:
        views = {}
        for arm, (state, instruction) in views_for(q).items():
            m, e, r = next(measured), next(encoded), next(frozen_requests)
            key = expanded_id(q["qid"], arm)
            assert q["dataset"] == m["dataset"] == e["dataset"] == r["dataset"]
            assert key == m["qid"] == e["qid"] == r["qid"] and arm == m["probe_id"] == e["probe_id"]
            assert r["question_id"] == q["question_id"] and r["candidates"] == q["candidates"]
            assert r["evidence"] == state and r["instruction"] == instruction
            assert m["evidence_sha256"] == hashlib.sha256(state.encode()).hexdigest()
            assert LETTERS == m["order"] == m["display"] == m["returned_keys"]
            assert m["tokens"] == e["tokens"] and m["input_ids_sha256"] == e["input_ids_sha256"]
            assert m["forwards"] == 2 and m["run_id"] == complete["run_id"] and m["status"] == "ok"
            views[arm] = {k: m[k] for k in ("order", "logits", "tokens", "input_ids_sha256", "forwards", "processed_tokens", "seconds")}
            counters["menus"] += 1
            counters["forwards"] += m["forwards"]
            counters["processed_tokens"] += m["processed_tokens"]
            elapsed += m["seconds"]
        if stage != "exact" and rowkey(q) in previous:
            counters["reference_originals"] += 1
            if views["original"]["logits"] == previous[rowkey(q)]:
                counters["identical_reference_logits"] += 1
        out.append({k: q[k] for k in ("dataset", "qid", "group", "split", "source_split")} |
                   {"pool": LETTERS, ("extra_views" if stage == "exact" else "views"): views})
    assert all(next(it, None) is None for it in (measured, encoded, frozen_requests))
    assert counters["menus"] == complete["menus"] == width * len(rows)
    bundled = folder / ("exact_extra_bundles.jsonl" if stage == "exact" else f"{stage}_bundles.jsonl")
    frozen(bundled, dump(out))
    counters.update(synchronized_model_seconds=elapsed, source_sha256=sha(target/"inputs.jsonl"),
                    bundles_sha256=sha(bundled), encoding_sha256=sha(target/"expected_encodings.jsonl"),
                    measured_sha256=sha(target/"responses.jsonl"))
    frozen(target / "bundle_audit.json", dump([counters]))
    print(stage, counters)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "bundle", "freeze"))
    parser.add_argument("stage", nargs="?", choices=("old", "new", "exact"))
    parser.add_argument("--folder", type=Path, default=OUT)
    args = parser.parse_args()
    args.folder.mkdir(parents=True, exist_ok=True)
    if args.action == "freeze":
        frozen(args.folder/"probe_plan.json", dump([{"words": WORDS, "formats": FORMATS, "anchors": ANCHORS,
               "target": "option {key} ({verbatim option text})", "unspecified_target": "an unspecified option",
               "order": LETTERS, "views": VIEWS, "exact_extension": "Literal original stem + two newlines + table, relation or inverse annotation; original instruction and options.",
               "script_sha256": sha(Path(__file__))}]))
    else:
        {"prepare": prepare, "bundle": bundle}[args.action](args.folder, args.stage)
