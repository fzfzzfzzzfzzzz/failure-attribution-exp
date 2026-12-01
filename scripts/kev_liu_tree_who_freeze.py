"""Rebuild the archived Who&When dev final requests without running a new walk."""
import hashlib
import json
import sqlite3
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from kev_investigation_policy import final_request
from kev_recursive_full_run import complete_state
from kev_recursive_train_run import request_key

SRC = ROOT / "results/kev_unfinetuned_dev"
OUT = ROOT / "results/kev_liu_tree_who_dev"
ARMS = ("full_dependency_guard", "full_temporal_guard", "end_full", "all_full")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def rows(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def save(path, records):
    with path.open("w", encoding="utf-8", newline="\n") as out:
        for row in records:
            out.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")


def main():
    public = SRC / "public_inputs.jsonl"
    archive = SRC / "walks/results.jsonl"
    db_path = SRC / "walks/decisions.sqlite3"
    audit = json.loads((SRC/"walks/audit.json").read_text(encoding="utf-8"))
    original = json.loads((SRC/"public_manifest.json").read_text(encoding="utf-8"))
    assert sha(public) == original["public_inputs_sha256"]
    assert audit["status"] == "passed" and sha(archive) == audit["trace_sha256"] and sha(db_path) == audit["database_sha256"]
    trajectories = {row["trace_id"]:row for row in rows(public)}
    walks = {row["trace_id"]:row for row in rows(archive)}
    split = json.loads((ROOT/"data/splits/p3_formal_v1_freeze.json").read_text(encoding="utf-8"))
    assert set(trajectories) == set(walks) == set(split["splits"]["dev"]) and len(walks) == 140
    with sqlite3.connect(db_path.as_uri()+"?mode=ro&immutable=1", uri=True) as db:
        responses = {k:json.loads(v) for k,v in db.execute("SELECT key,response FROM decisions")}
    menus, policies = {}, []
    for tid, case in trajectories.items():
        walk = walks[tid]
        seeds = walk["top3"]
        assert case["baseline_ranked"][:3] == seeds and case["baseline_choice"] == seeds[0]
        state = complete_state(case)
        state_hash = hashlib.sha256(state.encode()).hexdigest()
        ordered = [s["step_id"] for s in case["steps"]]
        for arm in ARMS:
            kind = "temporal" if arm == "full_temporal_guard" else "dependency"
            paths = [b["path"] for b in walk["full"]["branches"][kind]]
            assert [p[0] for p in paths] == seeds
            ends = {p[-1] for p in paths}
            moved = any(len(p) > 1 for p in paths)
            if arm in ("end_full", "all_full"):
                assert paths == walk["pool4"]["paths"]
                key = walk["pool4"]["keys"][arm]
                options = set(seeds) | ends if arm == "end_full" else {s for p in paths for s in p}
                route = "compare_pool" if moved else "baseline_no_movement"
            else:
                key = walk["full"]["final_judgments"][kind]
                route = walk["full"]["final_routes"][kind]
                expected_route = "baseline_no_movement" if not moved else "single_endpoint" if len(ends) == 1 else "compare_endpoints"
                assert expected_route == route
                options = ends
            labels = [s for s in ordered if s in options]
            assert set(labels) == options and options <= case["criteria"].keys()
            old = walk["predictions"][arm]
            if key:
                req = final_request(case, state, labels)
                assert key == request_key(req) and route.startswith("compare_")
                record = responses[key]
                assert record["choice"] == old and record["dtype"] == "bfloat16"
                assert list(record["probabilities"]) == labels and record["model_revision"] == original["model_revision"]
                question = req["questions"]["decisive_step"]
                menu = dict(sample_id=key, arm="final", state=state, instruction=question["instructions"],
                            question_id="decisive_step", menu=question["criteria"], expected_tokens=record["tokens"])
                if key in menus:
                    assert menus[key] == menu
                else:
                    menus[key] = menu
            else:
                assert (route == "baseline_no_movement" and old == seeds[0]) or (route == "single_endpoint" and [old] == labels)
            policies.append(dict(trace_id=tid, arm=arm, paths=paths, top3=seeds, candidates=labels, route=route,
                                 state_sha256=state_hash, request_key=key, archived_choice=old))
    assert len(policies) == 560 and menus
    OUT.mkdir(parents=True, exist_ok=True)
    index = OUT/"policies.jsonl"
    data = OUT/"frozen_menus.jsonl"
    save(index, policies)
    save(data, menus.values())
    manifest = dict(dev_traces=len(trajectories), task_groups=len({r["group_id"] for r in trajectories.values()}),
                    arms=ARMS, policy_rows=len(policies), unique_requests=len(menus), menus_sha256=sha(data),
                    policies_sha256=sha(index), public_sha256=sha(public), archive_sha256=sha(archive),
                    response_db_sha256=sha(db_path), labels_sha256=original["labels_sha256"],
                    archive_revision=original["model_revision"],
                    token_range=[min(r["expected_tokens"] for r in menus.values()), max(r["expected_tokens"] for r in menus.values())],
                    route_counts={arm:dict(Counter(r["route"] for r in policies if r["arm"] == arm)) for arm in ARMS})
    (OUT/"freeze_manifest.json").write_text(json.dumps(manifest, indent=2)+"\n", encoding="utf-8")
    print(json.dumps(manifest))


if __name__ == "__main__":
    main()
