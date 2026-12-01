"""Audit the frozen Who&When terminal menus directly against the original walk archive."""
import argparse
import hashlib
import json
import math
from functools import lru_cache
from pathlib import Path
import re
import sqlite3


ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = ROOT / "results/kev_unfinetuned_dev"
OUT = ROOT / "results/kev_liu_tree_who_dev"
ARMS = ("full_dependency_guard", "full_temporal_guard", "end_full", "all_full")
INSTRUCTION = (
    "Diagnose the failed execution from its public record. For each candidate, consider whether "
    "correcting that step and continuing execution would avert the failure. Select the earliest "
    "decisive error step, distinguishing its cause from later consequences."
)


def file_hash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def records(path):
    with path.open(encoding="utf-8") as reader:
        return [json.loads(line) for line in reader]


def index(rows, key):
    result = {r[key]: r for r in rows}
    assert len(result) == len(rows)
    return result


def actor(label):
    name = str(label).strip().casefold()
    return "orchestrator" if re.fullmatch(r"orchestrator\s+\((?:thought|->\s+[^)]+)\)", name) else name


def verify_freeze():
    walks = index(records(ARCHIVE/"walks/results.jsonl"), "trace_id")
    public = index(records(ARCHIVE/"public_inputs.jsonl"), "trace_id")
    old_labels = index(records(ARCHIVE/"evaluation/dev_labels.jsonl"), "trace_id")
    raw_labels = index(records(ROOT/"data/private_labels/p3_formal_v1/dev_labels.jsonl"), "trace_id")
    formal = json.loads((ROOT/"data/splits/p3_formal_v1_freeze.json").read_text(encoding="utf-8"))
    assert set(formal["splits"]["dev"]) == set(walks) == set(public) == set(raw_labels) == set(old_labels)
    assert len(walks) == 140 and len({r["group_id"] for r in public.values()}) == 66
    native_db = ARCHIVE/"walks/decisions.sqlite3"
    native_audit = json.loads((ARCHIVE/"walks/audit.json").read_text(encoding="utf-8"))
    assert file_hash(native_db) == native_audit["database_sha256"]
    assert file_hash(ARCHIVE/"walks/results.jsonl") == native_audit["trace_sha256"]
    with sqlite3.connect(native_db.resolve().as_uri()+"?mode=ro&immutable=1", uri=True) as db:
        old_calls = {key:json.loads(text) for key,text in db.execute("SELECT key,response FROM decisions")}
    menus = index(records(OUT/"frozen_menus.jsonl"), "sample_id")
    used_menus = set()
    policies = records(OUT/"policies.jsonl")
    assert {(r["trace_id"],r["arm"]) for r in policies} == {(sid, a) for sid in walks for a in ARMS}
    assert len(policies) == len(walks)*len(ARMS)
    targets = {}
    for sid, inputs in public.items():
        gold = raw_labels[sid]
        names = {actor(a) for a in gold["gold_agent_ids"]}
        benchmark = set(gold["gold_step_ids"])
        strict = {s["step_id"] for s in inputs["steps"] if s["candidate"] and
                  s["step_id"] in benchmark and actor(s["agent_id"]) in names}
        targets[sid] = (strict, benchmark)
        assert strict == set(old_labels[sid]["gold_steps"]) and benchmark == set(old_labels[sid]["benchmark_gold_steps"])

    for r in policies:
        tid, arm = r["trace_id"], r["arm"]
        walk, case = walks[tid], public[tid]
        kind = "temporal" if arm == "full_temporal_guard" else "dependency"
        paths = [b["path"] for b in walk["full"]["branches"][kind]]
        assert r["paths"] == paths and r["top3"] == walk["top3"] == [p[0] for p in paths]
        assert r["archived_choice"] == walk["predictions"][arm]
        ends = {p[-1] for p in paths}
        visited = set().union(*paths)
        labels = set(walk["top3"]) | ends if arm == "end_full" else (visited if arm == "all_full" else ends)
        menu = {s["step_id"]:case["criteria"][s["step_id"]] for s in case["steps"] if s["step_id"] in labels}
        assert list(menu) == r["candidates"]
        key = r["request_key"]
        key_archived = walk["pool4"]["keys"][arm] if arm in ("end_full","all_full") else walk["full"]["final_judgments"][kind]
        assert key == key_archived
        if key is None:
            fixed = next(iter(ends)) if len(ends) == 1 else walk["baseline"]
            assert r["archived_choice"] == fixed
            continue
        used_menus.add(key)
        record, old = menus[key], old_calls[key]
        text = "\n\n".join(f"{s['step_id']} | Agent {s['agent_id'] or 'environment'} | {s['kind']}\n{s['content']}"
                           for s in case["steps"])
        text = f"Task:\n{case['task_query']}\n\nFailed execution, in chronological order:\n{text}"
        assert record["state"] == text and list(record["menu"].items()) == list(menu.items())
        assert record["instruction"] == INSTRUCTION and record["question_id"] == "decisive_step"
        request = dict(model="kev-4b", state=text, questions={"decisive_step":dict(
            type="choice", instructions=INSTRUCTION, criteria=menu)})
        digest = hashlib.sha256(json.dumps(request,ensure_ascii=False,separators=(",",":")).encode()).hexdigest()
        assert digest == key and record["expected_tokens"] == old["tokens"]
        assert old["choice"] == r["archived_choice"]
    assert used_menus == set(menus) and len(menus) == 263
    return targets, policies, menus, {key:old_calls[key] for key in menus}


def verify_results(targets, policies, menus, archive_calls):
    from tokenizers import Tokenizer

    config = json.loads((ROOT/"data/splits/p3_formal_v1_freeze.json").read_text(encoding="utf-8"))
    tokenizer = Tokenizer.from_file(str(ROOT/config["prompt_config"]["tokenizer_json"]))
    @lru_cache(maxsize=None)
    def count(text):
        escaped = re.sub(r"<\|([^<>]+)\|>", r"<¦\1¦>", text)
        return len(tokenizer.encode(escaped, add_special_tokens=False).ids)

    path = OUT/"predictions.jsonl"
    raw = index(records(path), "sample_id")
    assert set(raw) == set(menus)
    run_manifest = json.loads((OUT/"inference_manifest.json").read_text(encoding="utf-8"))
    assert run_manifest["predictions_sha256"] == file_hash(path) and run_manifest["rows"] == len(menus)
    assert run_manifest["frozen_sha256"] == file_hash(OUT/"frozen_menus.jsonl")
    for filename, digest in run_manifest["source"].items():
        source = ROOT/("scripts" if filename.startswith("kev_liu_tree") else "vendor/kev/kev")/filename
        assert file_hash(source) == digest
    assert all(s["dtype"] == "bfloat16" and s["tf32_matmul"] is False for s in run_manifest["shards"])
    deviations, mismatches = [], []
    for key,r in raw.items():
        labels = list(menus[key]["menu"])
        assert r["tokens"] == menus[key]["expected_tokens"] and r["labels"] == labels
        assert r["state_tokens"] == 1 + count(menus[key]["state"])
        option_tokens = sum(2 + count(k + ": " + v if v else k) for k,v in menus[key]["menu"].items())
        assert r["tokens"] == r["state_tokens"] + count(menus[key]["instruction"]) + 2 + option_tokens
        for model in ("native","tree"):
            scoring = r[model]
            z, p = scoring["logits"], scoring["probabilities"]
            assert list(z) == labels and list(p) == labels
            assert all(math.isfinite(v) for v in z.values())
            assert abs(sum(p.values())-1) < 0.001
            assert z[scoring["choice"]] == max(z.values())
            unscaled = {k:math.exp(v-max(z.values())) for k,v in z.items()}
            total = sum(unscaled.values())
            assert all(abs(p[k]-v/total) < .000051 for k,v in unscaled.items())
        old, new = archive_calls[key], r["native"]
        diff = max(abs(old["probabilities"][k] - new["probabilities"][k]) for k in labels)
        deviations.append(diff)
        if old["choice"] != new["choice"]:
            mismatches.append(dict(request_key=key, archived=old["choice"], native=new["choice"],
                                   archived_probabilities=old["probabilities"], rerun_probabilities=new["probabilities"],
                                   max_probability_delta=diff,
                                   policies=[(p["arm"],p["trace_id"]) for p in policies if p["request_key"] == key]))

    results = {}
    for arm in ARMS:
        reports = []
        for ix, label in enumerate(("strict", "benchmark")):
            counts = dict(archived_correct=0, native_correct=0, tree_correct=0, archive_native_disagreements=0,
                          changed_choice=0, gained=0, harmed=0, both_right=0, both_wrong=0,
                          archive_to_tree_gained=0, archive_to_tree_harmed=0,
                          judged=0, reachable=0, recovered_outside_initial_top3=0)
            for row in policies:
                if row["arm"] != arm:
                    continue
                gold = targets[row["trace_id"]][ix]
                key = row["request_key"]
                archived = row["archived_choice"]
                native = raw[key]["native"]["choice"] if key else archived
                tree = raw[key]["tree"]["choice"] if key else archived
                assert native in row["candidates"] and tree in row["candidates"]
                archive_ok, before, after = archived in gold, native in gold, tree in gold
                counts["archived_correct"] += archive_ok
                counts["native_correct"] += before
                counts["tree_correct"] += after
                counts["archive_native_disagreements"] += archived != native
                counts["changed_choice"] += tree != native
                counts["gained"] += after and not before
                counts["harmed"] += before and not after
                counts["both_right"] += before and after
                counts["both_wrong"] += not before and not after
                counts["archive_to_tree_gained"] += after and not archive_ok
                counts["archive_to_tree_harmed"] += archive_ok and not after
                counts["judged"] += key is not None
                counts["reachable"] += bool(set(row["candidates"]) & gold) if key else after
                counts["recovered_outside_initial_top3"] += after and not set(row["top3"]) & gold
            assert sum(counts[k] for k in ("gained", "harmed", "both_right", "both_wrong")) == 140
            assert counts["gained"] - counts["harmed"] == counts["tree_correct"] - counts["native_correct"]
            reports.append((label, counts))
        results[arm] = dict(reports)
    summary_file = OUT/"summary.json"
    if summary_file.exists():
        scored = json.loads(summary_file.read_text(encoding="utf-8"))
        mapping = {"native_correct":"native", "tree_correct":"tree", "gained":"gains", "harmed":"harms",
                   "changed_choice":"changed_choice", "reachable":"attainable_with_frozen_policy",
                   "judged":"actual_decisions", "recovered_outside_initial_top3":"tree_outside_top3"}
        for arm, group in results.items():
            for metric, key in (("strict","gold_steps"), ("benchmark","benchmark_gold_steps")):
                assert all(group[metric][a] == scored[key][arm][b] for a,b in mapping.items())
    report = dict(raw_sha256=file_hash(path), menus_sha256=file_hash(OUT/"frozen_menus.jsonl"),
                  policies_sha256=file_hash(OUT/"policies.jsonl"), unique_paired_menus=len(menus),
                  split_count=140, arms=results, archived_choice_mismatches=mismatches,
                  max_probability_delta=max(deviations), same_all_archived_probabilities=deviations.count(0.0),
                  primary_summary_crosschecked=summary_file.exists())
    (OUT/"independent_audit.json").write_text(json.dumps(report,indent=2)+"\n", encoding="utf-8")
    print(json.dumps(results))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", action="store_true")
    args = parser.parse_args()
    targets, policies, menus, archive_calls = verify_freeze()
    print(f"Verified {len(targets)} traces, {len(policies)} policies, {len(menus)} distinct complete requests")
    if args.results:
        verify_results(targets, policies, menus, archive_calls)
