"""Materialize frozen public training traces and existing P3 predictions for neighbor search."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from fa_exp.io import read_json, read_jsonl, sha256_file, write_json, write_jsonl
from p5_graph import STATE_BOUNDARY, dependency_edges, visible_steps
from p5_raw_edges import load_public_logs, raw_graph


DEFAULT_DEST = ROOT / "results/kev_recursive_train_20261127"
FREEZE = ROOT / "data/splits/p3_formal_v1_freeze.json"
TRANSPORT = ROOT / "results/p5_transport_v1"
TRACES = ROOT / "data/processed/traces.jsonl"
PUBLIC_REQUESTS = ROOT / "data/processed/p3_formal_v1/train"
TAG = "lr2e-5_s42"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def keyed(records, key):
    rows = {}
    for row in records:
        require(row[key] not in rows, f"Repeated key {row[key]}")
        rows[row[key]] = row
    return rows


def archived_answers(feature_manifest):
    scores = {}
    expected_weights = read_json(ROOT / "results/p3_formal_v1/selection.json")["checkpoints"][TAG]
    for phase, seal in feature_manifest["sealed_base_runs"].items():
        status = read_json(TRANSPORT / f"{phase}_run/status.json")
        predictions = TRANSPORT / f"{phase}_run/predictions.jsonl"
        require(status["status"] == "completed_model_calls" and
                status["prediction_sha256"] == seal["prediction_sha256"] == sha256_file(predictions),
                f"Native prediction seal changed for {phase}")
        plan_path = TRANSPORT / f"{phase}_inputs/plan.json"
        require(status["plan_sha256"] == seal["plan_sha256"] == sha256_file(plan_path), f"Plan seal changed for {phase}")
        plan = read_json(plan_path)
        for record, case in zip(read_jsonl(predictions), plan["cases"], strict=True):
            tid = record["trace_id"]
            response = record["response"]
            identity = response["provenance"]["checkpoint_identity"]
            require(tid == case["trace_id"] and tid not in scores, f"Native coverage/order mismatch for {tid}")
            require(identity["tag"] == TAG and all(identity[key] == val for key, val in expected_weights.items())
                    and identity["protocol_hash"] == plan["p3_protocol_hash"] and
                    response["usage"]["input_tokens"] == case["input_tokens"], f"Native identity/usage mismatch at {tid}")
            scores[tid] = (response["answers"]["decisive_step"], case["request_sha256"])
    return scores


def public_data(output):
    frozen_ids = read_json(FREEZE)["splits"]["train"]
    wanted = set(frozen_ids)
    require(len(frozen_ids) == len(wanted) == 1181, "Unexpected frozen split")
    manifest_path = TRANSPORT / "features/manifest.json"
    feature_manifest = read_json(manifest_path)
    features_path = TRANSPORT / "features/train_features.jsonl"
    require(sha256_file(features_path) == feature_manifest["training_feature_sha256"], "Archived feature file changed")
    features = keyed(read_jsonl(features_path), "trace_id")
    scores = archived_answers(feature_manifest)
    traces = keyed((r for r in read_jsonl(TRACES) if r["trace_id"] in wanted), "trace_id")
    require(set(traces) == set(features) == set(scores) == wanted, "Incomplete frozen training coverage")
    cases = []
    for tid in frozen_ids:
        trace, feature = traces[tid], features[tid]
        steps = trace["steps"]
        headers = [{field:s[field] for field in ("step_id","agent_id","kind")} for s in steps]
        require(headers == feature["headers"], f"Header order mismatch at {tid}")
        cases.append(dict(trace_id=tid, subset=feature["framework"], headers=headers))
    load_public_logs(ROOT, cases, {tid:trace["steps"] for tid, trace in traces.items()})
    rows = []
    graph_stats = Counter()
    reasons = Counter()
    for case in cases:
        tid = case["trace_id"]
        source, feature = traces[tid], features[tid]
        req = read_json(PUBLIC_REQUESTS / f"{tid}.json")
        answer, request_hash = scores[tid]
        require(answer == feature["base_answer"] and feature["base_request_sha256"] == request_hash
                == hashlib.sha256(json.dumps(req, ensure_ascii=False).encode()).hexdigest(), f"Seed identity mismatch at {tid}")
        criteria = req["questions"]["decisive_step"]["criteria"]
        probs, choice = answer["probabilities"], answer["choice"]
        require(set(criteria) == set(probs) and probs[choice] == max(probs.values()), f"Seed candidates mismatch at {tid}")
        ranked = sorted(criteria, key=lambda i: (-probs[i], i != choice))
        steps = [{field:s[field] for field in ("step_id","agent_id","kind","content","candidate")} for s in source["steps"]]
        require(list(criteria) == [s["step_id"] for s in steps if s["candidate"]], f"Eligibility/order mismatch at {tid}")
        order = {s["step_id"]:i for i, s in enumerate(steps)}
        visible = visible_steps(req, case["headers"])
        task = req["state"].split(STATE_BOUNDARY, 1)[0].removeprefix("Task:\n")
        _, links = raw_graph(case, visible, dependency_edges(visible), task)
        parents, children = {i:[] for i in order}, {i:[] for i in order}
        edges = []
        for link in links:
            require(order[link.source] < order[link.target], f"Non-forward dependency at {tid}: {link}")
            parents[link.target].append(link.source)
            children[link.source].append(link.target)
            edges.append(dict(source=link.source, target=link.target, evidence=list(link.evidence), weight=link.weight))
            reasons.update(link.evidence)
        temporal = {node:[steps[j]["step_id"] for j in (i-1,i+1) if 0 <= j < len(steps)] for node,i in order.items()}
        graph_stats.update(dict(traces=1, total_records=len(steps), candidate_records=len(criteria), edges=len(edges),
                                no_edges=int(not edges), isolated_records=sum(not parents[k] and not children[k] for k in order),
                                with_readonly_records=int(len(steps) != len(criteria)), seeds_with_degree=sum(
                                    bool(parents[k] or children[k]) for k in ranked[:3]), total_seeds=min(3, len(ranked))))
        rows.append(dict(trace_id=tid, group_id=feature["group_id"], framework=feature["framework"],
                         benchmark=source["metadata_public"].get("source_benchmark"), task_query=source["task_query"],
                         steps=steps, criteria=criteria, baseline_choice=choice, baseline_probs=probs, baseline_ranked=ranked,
                         temporal_neighbors=temporal, dependency_parents=parents, dependency_children=children,
                         dependency_edges=edges, base_request_sha256=request_hash))
    output.mkdir(parents=True, exist_ok=True)
    write_jsonl(output / "public_inputs.jsonl", rows)
    report = dict(graph_counts=dict(graph_stats), edge_evidence_counts=dict(reasons), eligible_data="formal P3 training only",
                  native_checkpoint=TAG, archived_runs=feature_manifest["sealed_base_runs"],
                  dependency_definition="Unpruned original raw_graph(case, visible_steps, dependency_edges(visible_steps), frozen task). "
                                        "Edges are public trace-derived heuristics; include non-candidate records.",
                  temporal_definition="Previous and next recorded step, including non-candidates.",
                  tie_rule="Native winner first on a tie, then frozen candidate order for other equal exported probabilities.",
                  groups=len({row["group_id"] for row in rows}), frameworks=dict(Counter(row["framework"] for row in rows)),
                  at_least_one_dependency_seed=sum(any(r["dependency_parents"][k] or r["dependency_children"][k]
                                                       for k in r["baseline_ranked"][:3]) for r in rows),
                  public_inputs_sha256=sha256_file(output / "public_inputs.jsonl"),
                  source_sha256={str(p.relative_to(ROOT)).replace("\\","/"):sha256_file(p)
                                 for p in (FREEZE,TRACES,features_path,manifest_path,Path(__file__).resolve(),
                                           ROOT/"scripts/p5_graph.py",ROOT/"scripts/p5_edge.py",ROOT/"scripts/p5_raw_edges.py",
                                           ROOT/"data/raw/sources.json",ROOT/"data/processed/step_mapping.jsonl")})
    write_json(output / "public_manifest.json", report)
    return report


def evaluation_data(output):
    public_path = output / "public_inputs.jsonl"
    require(sha256_file(public_path) == read_json(output / "public_manifest.json")["public_inputs_sha256"],
            "Public input changed since freeze")
    public = keyed(read_jsonl(public_path), "trace_id")
    training = ROOT / "data/private_labels/p3_formal_v1/train1181.jsonl"
    formal = {r["_meta"]["id"]:r for r in read_jsonl(training)}
    require(set(formal) == set(public), "Formal training labels differ from public train IDs")
    native_labels = ROOT / "data/private_labels/labels.jsonl"
    benchmark = {}
    id_field = re.compile(r'"trace_id"\s*:\s*"([^"]+)"')
    with native_labels.open(encoding="utf-8") as stream:
        for line in stream:
            match = id_field.search(line)
            require(match is not None, "Missing private label ID")
            if match[1] in public:
                row = json.loads(line)
                benchmark[row["trace_id"]] = row
    require(set(benchmark) == set(public), "Missing canonical training labels")
    scoring = []
    for tid, row in public.items():
        record = formal[tid]
        require(record["_meta"]["group_id"] == row["group_id"], f"Incorrect task group for {tid}")
        targets = record["questions"]["decisive_step"]["target"]
        scoring.append(dict(trace_id=tid, group_id=row["group_id"], framework=row["framework"], benchmark=row["benchmark"],
                            gold_steps=[i for i in row["criteria"] if targets.get(i, 0) > 0],
                            eligible_steps=list(row["criteria"]), benchmark_gold_steps=benchmark[tid]["gold_step_ids"],
                            gold_agents=benchmark[tid]["gold_agent_ids"]))
    dest = output / "evaluation/train_labels.jsonl"
    write_jsonl(dest, scoring)
    return dict(n=len(scoring), path=str(dest.resolve()), sha256=sha256_file(dest))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("public", "evaluation"))
    parser.add_argument("--output", type=Path, default=DEFAULT_DEST)
    args = parser.parse_args()
    print(json.dumps((public_data if args.phase == "public" else evaluation_data)(args.output), indent=2))
