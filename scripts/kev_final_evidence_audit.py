"""Replay final choices from frozen candidate pairs, native responses and held-aside training labels."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import sqlite3
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from fa_exp.io import read_json, read_jsonl, sha256_file, write_json
from fa_exp.prompts.build import Encoder, INSTRUCTIONS

PUBLIC = ROOT / "results/kev_recursive_train_20261127/public_inputs.jsonl"
LABELS = PUBLIC.parent / "evaluation/train_labels.jsonl"
WALK = ROOT / "results/kev_recursive_full_context_20261128/native/results.jsonl"
IDENTITY = ROOT / "results/paper_evidence_ceiling_20261127/run/identity.json"
OUT = ROOT / "results/kev_final_evidence_20261128"
SCRIPTS = ROOT / "scripts"


def check(condition, message):
    if not condition:
        raise ValueError(message)


def by_id(path):
    records = {}
    for row in read_jsonl(path):
        tid = row["trace_id"]
        check(tid not in records, f"Duplicate {tid} in {path}")
        records[tid] = row
    return records


def load_frozen():
    public, labels, walk = map(by_id, [PUBLIC, LABELS, WALK])
    check(len(public) == 1181 and public.keys() == labels.keys() == walk.keys(), "Different frozen cohorts")
    check(sha256_file(PUBLIC) == read_json(WALK.with_name("manifest.json"))["input_sha256"], "Public seal changed")
    counts = Counter()
    changed = set()
    for tid, case in public.items():
        row = walk[tid]
        baseline, challenger = row["baseline"], row["predictions"]["dependency"]
        check(baseline == case["baseline_choice"] == row["top3"][0], f"Initial choice mismatch: {tid}")
        check(baseline in case["criteria"] and challenger in case["criteria"], f"Ineligible candidate: {tid}")
        marks = labels[tid]["gold_steps"]
        differs = baseline != challenger
        counts[differs, baseline in marks, challenger in marks] += 1
        if differs:
            changed.add(tid)
    expected = {(False, True, True): 993, (False, False, False): 117, (True, True, True): 19,
                (True, False, False): 19, (True, False, True): 17, (True, True, False): 16}
    check(dict(counts) == expected, f"Original cohort does not replay: {counts}")
    return public, labels, walk, changed


def verify_manifest(out):
    manifest = read_json(out / "native/manifest.json")
    previous = read_json(WALK.with_name("manifest.json"))
    identity = read_json(IDENTITY)
    check(manifest["source"] == sha256_file(PUBLIC) == previous["input_sha256"], "Public input fingerprints differ")
    check(manifest["paths"] == sha256_file(WALK), "Frozen paths fingerprint mismatch")
    check(manifest["script"] == sha256_file(SCRIPTS / "kev_final_evidence_run.py"), "Inference script changed")
    check(previous["runner_sha256"] == sha256_file(SCRIPTS / "kev_recursive_full_run.py")
          and previous["shared_walk_sha256"] == sha256_file(SCRIPTS / "kev_recursive_train_run.py"),
          "Frozen full-state or request hashing code changed")
    check(manifest["model"] == previous["model_revision"] == identity["model_revision"], "Checkpoint revision mismatch")
    check(manifest["checkpoint"] == previous["checkpoint"] == identity["checkpoint_identity"], "Checkpoint identity mismatch")
    check(manifest["plain_prompt"] == INSTRUCTIONS["v3"], "Plain pair instructions changed")
    return manifest


def native_request(state, prompt, criteria):
    return {"model": "kev-4b", "state": state, "questions": {
        "decisive_step": {"type": "choice", "instructions": prompt, "criteria": criteria}}}


def verify_response(calls, key, request, revision, used, encoder):
    encoded = json.dumps(request, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    check(hashlib.sha256(encoded).hexdigest() == key, f"Reconstructed request key mismatch {key}")
    options = request["questions"]["decisive_step"]["criteria"]
    check(key in calls, f"Missing native call {key}")
    answer = calls[key]
    check(answer["key"] == key and answer["model_revision"] == revision, f"Bad model or key {key}")
    check(answer["tokens"] == encoder.count_request(request), f"Input token count does not replay {key}")
    probabilities = answer["probabilities"]
    check(set(probabilities) == set(options), f"Incorrect native choices {key}")
    check(all(0 <= value <= 1 for value in probabilities.values()), f"Invalid probabilities {key}")
    check(abs(sum(probabilities.values()) - 1) < len(options) * 0.000051 + 0.00001, f"Unnormalized {key}")
    check(probabilities.get(answer["choice"]) == max(probabilities.values()), f"Native argmax mismatch {key}")
    used.add(key)
    return answer


def verify_case(case, walk, verdict, calls, manifest, used, encoder):
    tid = case["trace_id"]
    baseline, challenger = walk["baseline"], walk["predictions"]["dependency"]
    check((verdict["baseline"], verdict["challenger"]) == (baseline, challenger), f"Different pair {tid}")
    revision = manifest["model"]
    chronology = [s["step_id"] for s in case["steps"]]
    steps = {s["step_id"]: s for s in case["steps"]}
    pair = [sid for sid in chronology if sid in (baseline, challenger)]
    blocks = [f"{sid} | Agent {s['agent_id'] or 'environment'} | {s['kind']}\n{s['content']}"
              for sid, s in steps.items()]
    state = f"Task:\n{case['task_query']}\n\nFailed execution, in chronological order:\n" + "\n\n".join(blocks)
    required = {(candidate, kind) for candidate in pair for kind in ("adoption", "correction")}
    witnesses = verdict["witnesses"]
    check(len(witnesses) == 4 and {(w["candidate"], w["kind"]) for w in witnesses} == required,
          f"Incomplete witness questions {tid}")
    for witness in witnesses:
        sid = witness["candidate"]
        later = chronology[chronology.index(sid) + 1:]
        if not later:
            check(witness["tested"] is False and witness["key"] is None and witness["choice"] == "none",
                  f"Expected deterministic lack of later evidence {tid}/{sid}")
            continue
        check(witness["tested"] is True, f"Missed witness question {tid}/{sid}")
        criteria = {}
        for later_sid in later:
            s = steps[later_sid]
            criteria[later_sid] = case["criteria"].get(later_sid, f"Agent {s['agent_id'] or 'environment'}; {s['kind']}")
        criteria["none"] = "No supported later step in the recorded trajectory."
        prompt = manifest["witness_prompts"][witness["kind"]].format(sid=sid)
        req = native_request(state, prompt, criteria)
        answer = verify_response(calls, witness["key"], req, revision, used, encoder)
        check(witness["choice"] == answer["choice"], f"Wrong witness {tid}/{sid}/{witness['kind']}")
    witness_by_candidate = {(w["candidate"], w["kind"]): w["choice"] for w in witnesses}
    pointers = [f"{sid}: later use = {witness_by_candidate[sid, 'adoption']}; later correction = {witness_by_candidate[sid, 'correction']}"
                for sid in pair]
    criteria = {sid: case["criteria"][sid] for sid in pair}
    for method in ("plain", "evidence"):
        prompt = manifest["plain_prompt"] if method == "plain" else manifest["final_prompt"] + "\nSuggested links to check:\n" + "\n".join(pointers)
        req = native_request(state, prompt, criteria)
        answer = verify_response(calls, verdict[method + "_key"], req, revision, used, encoder)
        probabilities = answer["probabilities"]
        check(verdict[method + "_probabilities"] == probabilities, f"Wrong probabilities {tid}/{method}")
        choice = challenger if probabilities[challenger] > probabilities[baseline] else baseline
        check(verdict[method + "_choice"] == choice, f"Final winner or tie policy mismatch {tid}/{method}")


def score(labels, walk, decisions, label_key, method):
    totals = Counter(total=0, agreements=0, disputes=0, baseline_correct=0, correct=0,
                     original_fixes=0, original_harms=0, fixes_kept=0, harms_blocked=0,
                     harms_remaining=0, accepted_changes=0)
    for tid, truth in labels.items():
        baseline = walk[tid]["baseline"]
        challenger = walk[tid]["predictions"]["dependency"]
        choice = decisions[tid][method + "_choice"] if tid in decisions else baseline
        gold = truth[label_key]
        fixed, harmed = baseline not in gold and challenger in gold, baseline in gold and challenger not in gold
        totals.update(dict(total=1, agreements=int(baseline == challenger), disputes=int(baseline != challenger),
                           baseline_correct=int(baseline in gold), correct=int(choice in gold),
                           original_fixes=int(fixed), original_harms=int(harmed), fixes_kept=int(fixed and choice in gold),
                           harms_blocked=int(harmed and choice in gold), harms_remaining=int(harmed and choice not in gold),
                           accepted_changes=int(choice != baseline)))
    check(totals["correct"] == totals["baseline_correct"] + totals["fixes_kept"] - totals["harms_remaining"],
          f"Gain/loss decomposition failed: {label_key}/{method}")
    return dict(totals)


def audit(out):
    public, labels, walk, changed = load_frozen()
    decisions_file, db_file = out / "native/decisions.jsonl", out / "native/calls.sqlite3"
    decisions = by_id(decisions_file)
    check(set(decisions) == changed, f"Final decisions must cover exactly the {len(changed)} discordant IDs")
    with sqlite3.connect(db_file.resolve().as_uri() + "?mode=ro", uri=True) as db:
        calls = {key: json.loads(value) for key, value in db.execute("select key,response from calls")}
    manifest = verify_manifest(out)
    with sqlite3.connect(WALK.with_name("decisions.sqlite3").resolve().as_uri() + "?mode=ro", uri=True) as old:
        for key, answer in calls.items():
            if answer["origin"] == "identical_frozen_request":
                row = old.execute("SELECT response FROM decisions WHERE key=?", (key,)).fetchone()
                check(row is not None and dict(json.loads(row[0]), origin=answer["origin"]) == answer,
                      f"Archived response changed: {key}")
            else:
                check(answer["origin"] == "native" and answer["endpoint"], f"Unknown response origin {key}")
    config = read_json(ROOT / "data/splits/p3_formal_v1_freeze.json")["prompt_config"]
    encoder = Encoder(ROOT / config["tokenizer_json"])
    used = set()
    for tid, verdict in decisions.items():
        verify_case(public[tid], walk[tid], verdict, calls, manifest, used, encoder)
    check(used == calls.keys(), f"Unaccounted for {len(calls.keys() - used)} native requests")
    result = dict(checked_trajectories=len(public), disputed_ids=len(changed), native_requests=len(used),
                  native_revision=manifest["model"], public_inputs_sha256=sha256_file(PUBLIC),
                  frozen_walk_sha256=sha256_file(WALK), strict_and_original_labels_sha256=sha256_file(LABELS),
                  manifest_sha256=sha256_file(out / "native/manifest.json"),
                  response_origins=dict(Counter(d["origin"] for d in calls.values())),
                  decisions_sha256=sha256_file(decisions_file),
                  metrics={metric: {method: score(labels, walk, decisions, field, method)
                                    for method in ("plain", "evidence")}
                           for metric, field in [("strict", "gold_steps"), ("benchmark", "benchmark_gold_steps")]})
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--inputs-only", action="store_true", help="Check sealed inputs and both candidates for all trajectories")
    args = parser.parse_args()
    if args.inputs_only:
        if (args.out / "native/manifest.json").is_file():
            verify_manifest(args.out)
        print("Verified original training cohort. Disputed pairs:", len(load_frozen()[3]))
    else:
        report = audit(args.out)
        write_json(args.out / "evaluation/independent_replay.json", report)
        print(json.dumps(report, ensure_ascii=False))
