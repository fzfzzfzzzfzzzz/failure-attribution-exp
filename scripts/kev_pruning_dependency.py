"""Prepare and replay the original full-context dependency walk on the 134 Who&When traces."""
import argparse
import json
import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from fa_exp.io import read_json, read_jsonl, sha256_file, write_json, write_jsonl
from p5_graph import STATE_BOUNDARY, dependency_edges, visible_steps
from p5_raw_edges import load_public_logs, public_log_entry, raw_graph

ARCHIVE = ROOT / "results/kev_scale_stability_20261203"


def attach_recorded_fields(cases, traces):
    # Original Who&When stores repository-relative paths in each source locator.
    mapping = {(m["trace_id"], m["canonical_step_id"]): m["source_locator"]
               for m in read_jsonl(ROOT / "data/processed/step_mapping.jsonl") if m["trace_id"] in traces}
    hashes = {v["path"]: v["sha256"] for v in read_json(ROOT / "data/splits/frozen_manifest.json")["ww_files"]}
    for case in cases:
        qid = case["trace_id"]
        locators = [mapping[qid, h["step_id"]].split("#/history/") for h in case["headers"]]
        paths = {loc[0] for loc in locators}
        assert len(paths) == 1
        path = paths.pop()
        assert sha256_file(ROOT / path) == hashes[path]
        history = read_json(ROOT / path)["history"]
        case["raw_steps"] = []
        for (_, index), header, step in zip(locators,case["headers"],traces[qid]["steps"],strict=True):
            entry = history[int(index)]
            assert str(entry.get("content", "")) == step["content"]
            case["raw_steps"].append(public_log_entry(entry, header))


def graph_inputs(destination, macnet=False):
    source = destination.parent if macnet else ARCHIVE
    path = source / "questions.jsonl"
    manifest = read_json(source / ("protocol.json" if macnet else "manifest.json"))
    dataset = "Who&When-Pro MacNet" if macnet else "Who&When"
    split = "framework_holdout" if macnet else "ww_locked"
    expected = 175 if macnet else 134
    assert sha256_file(path) == manifest["questions_sha256"]
    questions = {q["qid"]: q for q in read_jsonl(path) if q["dataset"] == dataset}
    traces = {t["trace_id"]: t for t in read_jsonl(ROOT / "data/processed/traces.jsonl")
              if t["trace_id"] in questions}
    assert set(questions) == set(traces) and len(questions) == expected
    cases = [{"trace_id": tid, "subset": t["subset"], "headers": [
        {k: s[k] for k in ("step_id", "kind", "agent_id")} for s in t["steps"]]} for tid,t in sorted(traces.items())]
    if macnet:
        assert all(t["subset"] == "macnet" for t in traces.values())
        load_public_logs(ROOT, cases, {k: t["steps"] for k,t in traces.items()})
    else:
        attach_recorded_fields(cases, traces)
    graphs, planned = [], []
    for case in cases:
        qid = case["trace_id"]
        q = questions[qid]
        req = read_json(ROOT / "data/processed/p3_formal_v1" / split / (qid + ".json"))
        item = req["questions"][q["question_id"]]
        criteria = {c["id"]: c["text"] for c in q["candidates"]}
        assert list(criteria.items()) == list(item["criteria"].items())
        assert q["evidence"] == req["state"] and q["instruction"] == item["instructions"]
        visible = visible_steps(req, case["headers"])
        task = req["state"].split(STATE_BOUNDARY, 1)[0].removeprefix("Task:\n")
        _, edges = raw_graph(case, visible, dependency_edges(visible), task)
        neighbors = {sid: {sid} for sid in criteria}
        for edge in edges:
            if edge.target in criteria and edge.source in criteria:
                neighbors[edge.target].add(edge.source)
                neighbors[edge.source].add(edge.target)
        menus = {sid: [s for s in criteria if s in group] for sid, group in neighbors.items()}
        order = list(criteria)
        graphs.append(dict(qid=qid, order=order, menus=menus, edges=[
            dict(source=e.source, target=e.target, evidence=e.evidence) for e in edges]))
        orders = list(dict.fromkeys(tuple(m) for m in menus.values() if len(m) > 1))
        views = [dict(arm="dependency_neighborhood", index=i, order=m) for i,m in enumerate(orders)]
        if views:
            planned.append(dict(q, views=views))
    write_jsonl(destination / "graphs.jsonl", graphs)
    write_jsonl(destination / "queries.jsonl", planned)
    write_json(destination / "graph_manifest.json", dict(traces=len(graphs), questions_with_comparisons=len(planned),
               neighborhoods=sum(len(q["views"]) for q in planned), source_questions_sha256=manifest["questions_sha256"],
               graphs_sha256=sha256_file(destination / "graphs.jsonl"),
               questions_sha256=sha256_file(destination / "queries.jsonl"),
               graph_code={n: sha256_file(ROOT / "scripts" / n) for n in
                           ["p5_edge.py", "p5_graph.py", "p5_raw_edges.py"]}))


def probability_scores(row):
    z = row["logits"]
    assert row["prediction"] == row["order"][z.index(max(z))]
    values = [math.exp(v-max(z)) for v in z]
    return {s: round(v/sum(values), 4) for s,v in zip(row["order"], values, strict=True)}


def trace_endpoints(graph, lookup, pending=None):
    qid, order = graph["qid"], graph["order"]
    base = lookup(qid, order)
    probs = probability_scores(base)
    ranked = sorted(order, key=lambda s: (-probs[s], s != base["prediction"]))
    paths = []
    for seed in ranked[:3]:
        path, rounds = [seed], []
        while True:
            pivot = path[-1]
            options = graph["menus"][pivot]
            if len(options) == 1:
                stop = "no_eligible_neighbor"
                break
            try:
                r = lookup(qid, options)
            except KeyError:
                if pending is None:
                    raise
                pending.add(tuple(options))
                stop = "pending"
                break
            win = r["prediction"]
            scores = probability_scores(r)
            rounds.append(dict(pivot=pivot, order=options, winner=win))
            if scores[win] <= scores[pivot]:
                stop = "no_strict_improvement"
                break
            if win in path:
                stop = "cycle"
                break
            path.append(win)
        paths.append(dict(seed=seed, path=path, rounds=rounds, stop=stop))
    if any(b["stop"] == "pending" for b in paths):
        return None
    endpoints = {b["path"][-1] for b in paths}
    return dict(qid=qid, seeds=ranked[:3], branches=paths, order=[s for s in order if s in endpoints],
                no_movement=all(len(b["path"])==1 for b in paths))


def audit_route(graph, route, lookup):
    """Independently rerun historical branch control flow, stopping before its terminal adjudication."""
    from kev_recursive_train_run import trace_result
    qid, order = graph["qid"], graph["order"]
    original = lookup(qid, order)
    probabilities = probability_scores(original)
    rank = sorted(order, key=lambda s: (-probabilities[s], s != original["prediction"]))
    case = dict(trace_id=qid, task_query="", steps=[
        dict(step_id=s, agent_id="", kind="", content="") for s in order], criteria=dict.fromkeys(order, ""),
        baseline_ranked=rank, baseline_choice=original["prediction"],
        dependency_parents={s: [] for s in order}, dependency_children={s: [
            t for t in graph["menus"][s] if t != s] for s in order}, temporal_neighbors={s: [] for s in order})
    needed = {tuple(r["order"]) for b in route["branches"] for r in b["rounds"]}
    def judge(req):
        ids = list(req["questions"]["decisive_step"]["criteria"])
        if tuple(ids) not in needed:
            # Only the old terminal readout may follow the last branch; its answer is unused in this audit.
            assert ids == route["order"]
            return dict(key="terminal_only", choice=ids[0], probabilities=dict.fromkeys(ids, 1/len(ids)))
        r = lookup(qid, ids)
        return dict(key="neighborhood",choice=r["prediction"],probabilities=probability_scores(r))
    actual = trace_result(case, judge)["branches"]["dependency"]
    for old, new in zip(actual, route["branches"], strict=True):
        assert (old["seed"], old["path"], old["stop"]) == (new["seed"], new["path"], new["stop"])
        assert [r["candidates"] for r in old["rounds"]] == [r["order"] for r in new["rounds"]]


def replay(destination, further, macnet=False):
    source = destination.parent if macnet else ARCHIVE
    archive = source / "kev4/predictions.jsonl"
    dataset = "Who&When-Pro MacNet" if macnet else "Who&When"
    expected = 175 if macnet else 134
    assert sha256_file(archive) == read_json(archive.parent / "complete.json")["predictions_sha256"]
    cache = {}
    by_id = {q["qid"]: q for q in read_jsonl(destination / "queries.jsonl")}
    for path in [archive, *further]:
        seal = path.parent / "complete.json"
        if path.name == "predictions.jsonl" and seal.exists():
            assert sha256_file(path) == read_json(seal)["predictions_sha256"]
        for r in read_jsonl(path):
            if r.get("dataset") != dataset:
                continue
            assert r["model"] == "Kev-4B"
            key = (r["qid"], tuple(r["order"]))
            if key in cache:
                assert r["input_ids_sha256"] == cache[key]["input_ids_sha256"], key
            cache[key] = r
    def lookup(qid, order):
        return cache[qid, tuple(order)]
    missing_queries, frontier_queries, routes = [], [], []
    for graph in read_jsonl(destination / "graphs.jsonl"):
        qid = graph["qid"]
        q = by_id[qid]
        missing = [v for v in q["views"] if (qid,tuple(v["order"])) not in cache]
        if missing:
            missing_queries.append(dict(q, views=missing))
        pending = set()
        row = trace_endpoints(graph, lookup, pending)
        if row is not None:
            audit_route(graph, row, lookup)
            routes.append(row)
        else:
            frontier_queries.append(dict(q, views=[v for v in missing if tuple(v["order"]) in pending]))
    if not further:
        for name,qs in [("missing_queries",missing_queries), ("frontier_queries",frontier_queries)]:
            write_jsonl(destination / (name + ".jsonl"), qs)
    elif frontier_queries:
        write_jsonl(destination / "next_frontier_queries.jsonl", frontier_queries)
    if len(routes) == expected:
        write_jsonl(destination / "endpoints.jsonl", routes)
        write_json(destination / "path_audit.json", dict(trajectories=len(routes),
                   branches=sum(len(r["branches"]) for r in routes), legacy_replay_agrees=True,
                   no_movement=sum(r["no_movement"] for r in routes),
                   archive_sha256=sha256_file(archive),
                   additional_predictions=[dict(file=p.name,sha256=sha256_file(p)) for p in further],
                   endpoints_sha256=sha256_file(destination / "endpoints.jsonl")))
    print("Complete routes:",len(routes),"; all remaining neighborhoods:",sum(len(q["views"]) for q in missing_queries),
          "; immediately needed:",sum(len(q["views"]) for q in frontier_queries))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--macnet", action="store_true")
    parser.add_argument("--replay", action="store_true")
    parser.add_argument("--predictions", nargs="*", type=Path, default=[])
    args = parser.parse_args()
    if args.replay:
        replay(args.out, args.predictions, args.macnet)
    else:
        graph_inputs(args.out, args.macnet)
