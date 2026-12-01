"""Compare numeric graph reranking against the exact saved P3 Kev predictions."""

import argparse
from collections import Counter, defaultdict
from dataclasses import asdict
import math
from pathlib import Path
import random
from statistics import mean, stdev
import time

from p3f_common import OUT, PUBLIC, ROOT, frozen
from fa_exp.eval.score import score_pair
from fa_exp.io import digest, read_json, read_jsonl, sha256_file, write_json, write_jsonl
from p2_common import body_hash, public_actor
from p5_graph import (EDGE_WEIGHTS, HOP_DISCOUNT, dependency_edges, propagation_scores,
                      rank_candidates, symptom_anchor, visible_steps)


AXES = ("agent", "step", "joint")
METHODS = ("kev", "equal", "weighted")
STRENGTHS = (0.25, 0.5, 1.0, 2.0, 4.0)
HELDOUT = ("framework_holdout", "ww_locked")


def read_saved(path, hashes):
    expected = hashes[path.relative_to(ROOT).as_posix()]
    if sha256_file(path) != expected:
        raise ValueError(f"P3 record differs from the verified delivery: {path}")
    return list(read_jsonl(path))


def prepare_split(split, ids, audits, tags, hashes):
    wanted = set(ids)
    traces = {row["trace_id"]: row["steps"] for row in read_jsonl(ROOT / "data/processed/traces.jsonl")
              if row["trace_id"] in wanted}
    raw_runs = {
        tag: read_saved(OUT / "evaluation" / tag / split / "predictions.jsonl", hashes)
        for tag in tags
    }
    for rows in raw_runs.values():
        if [row["trace_id"] for row in rows] != ids:
            raise ValueError(f"incomplete or reordered P3 predictions for {split}")

    records = []
    for index, trace_id in enumerate(ids):
        audit = audits[trace_id]
        request = read_json(PUBLIC / split / f"{trace_id}.json")
        candidates = audit["candidate_order"]
        request_hash = body_hash(request)
        if (request_hash != audit["request_sha256"] or
                list(request["questions"]["decisive_step"]["criteria"]) != candidates):
            raise ValueError(f"frozen public request changed: {trace_id}")

        start = time.perf_counter_ns()
        steps = visible_steps(request, traces[trace_id])
        anchor = symptom_anchor(steps)
        edges = dependency_edges(steps)
        build_ms = (time.perf_counter_ns() - start) / 1e6
        scores, paths, propagation_ms = {}, {}, {}
        for method in METHODS[1:]:
            start = time.perf_counter_ns()
            scores[method], paths[method] = propagation_scores(
                steps, edges, anchor, weighted=method == "weighted")
            propagation_ms[method] = (time.perf_counter_ns() - start) / 1e6

        baselines = {tag: rows[index] for tag, rows in raw_runs.items()}
        for row in baselines.values():
            same_request = row["public_request_sha256"] == request_hash and row["candidate_order"] == candidates
            same_budget = row.get("input_tokens") == audit["input_tokens"] <= 8192
            if not same_request or (row["valid_output"] and not same_budget):
                raise ValueError(f"saved prediction does not match the public input: {trace_id}")
        records.append(dict(
            trace_id=trace_id, subset=audit["subset"], group_id=audit["group_id"],
            truncated=audit["truncated"], request_sha256=request_hash, candidates=candidates,
            actors={s.id: public_actor(s.actor) for s in steps}, anchor=anchor,
            edges=[{**asdict(edge), "weight": edge.weight} for edge in edges],
            scores=scores, best_path_next=paths, build_ms=build_ms, propagation_ms=propagation_ms,
            baselines=baselines,
        ))
    return records


def predict(records, tags, method, strength):
    rows = []
    for record in records:
        for tag in tags:
            raw = record["baselines"][tag]
            prediction = dict(
                trace_id=record["trace_id"], subset=record["subset"], group_id=record["group_id"],
                truncated=record["truncated"], tag=tag, method=method,
                public_request_sha256=record["request_sha256"], valid_output=raw["valid_output"],
                candidate_order=record["candidates"], pred_step_id=None, pred_agent_id=None,
                ranking=[], added_cpu_ms=None, saved_p3_latency_ms=raw["latency_ms"], error=raw["error"],
            )
            if raw["valid_output"]:
                probabilities = raw["response"]["answers"]["decisive_step"]["probabilities"]
                baseline_step = raw["pred_step_id"]
                # Preserve the saved P3 choice if the serialized probabilities tie.
                candidates = sorted(record["candidates"], key=lambda step: step != baseline_step)
                start = time.perf_counter_ns()
                ranked, scores = rank_candidates(
                    candidates, probabilities, record["scores"].get(method, {}),
                    strength if method != "kev" else 0.0,
                )
                rank_ms = (time.perf_counter_ns() - start) / 1e6
                step = ranked[0]
                actor = record["actors"][step]
                if method == "kev" and (step != baseline_step or actor != raw["pred_agent_id"]):
                    raise ValueError(f"baseline prediction disagrees with P3: {record['trace_id']}")
                overhead = (record["build_ms"] + record["propagation_ms"][method] + rank_ms
                            if method != "kev" else 0.0)
                prediction.update(pred_step_id=step, pred_agent_id=actor, ranking=ranked,
                                  ranking_scores=scores, added_cpu_ms=overhead)
            rows.append(prediction)
    return rows


def load_labels(split, ids, tags, hashes, audits):
    labels = None
    for tag in tags:
        scored = read_saved(OUT / "evaluation" / tag / split / "scored_predictions.jsonl", hashes)
        if [row["trace_id"] for row in scored] != ids:
            raise ValueError(f"P3 offline label mapping differs for {split}")
        current = {row["trace_id"]: {key: row[key] for key in ("gold_agent_ids", "gold_step_ids")}
                   for row in scored}
        if labels is not None and current != labels:
            raise ValueError(f"seeds disagree on P3 label mapping for {split}")
        if any(row["group_id"] != audits[row["trace_id"]]["group_id"] for row in scored):
            raise ValueError(f"P3 scoring groups differ from the public audit for {split}")
        labels = current
    return labels


def score(rows, labels):
    scored = []
    for row in rows:
        label = labels[row["trace_id"]]
        gold_steps = set(label["gold_step_ids"])
        scored.append({**row, **label, **score_pair(row, label),
                       "step_recall_at_4": bool(gold_steps.intersection(row["ranking"][:4]))})
    return scored


def measurements(rows):
    n = len(rows)
    return {**{axis: sum(row[axis + "_correct"] for row in rows) / n for axis in AXES},
            "step_recall_at_4": sum(row["step_recall_at_4"] for row in rows) / n}


def summarize(rows, tags):
    per_seed = {tag: measurements([row for row in rows if row["tag"] == tag]) for tag in tags}
    subsets = sorted({row["subset"] for row in rows})
    per_subset = {subset: measurements([row for row in rows if row["subset"] == subset])
                  for subset in subsets}
    by_length = {str(flag): measurements([row for row in rows if row["truncated"] == flag])
                 for flag in sorted({row["truncated"] for row in rows})}
    timings = sorted(row["added_cpu_ms"] for row in rows if row["added_cpu_ms"] is not None)
    return dict(
        per_seed=per_seed,
        mean={key: mean(x[key] for x in per_seed.values()) for key in next(iter(per_seed.values()))},
        seed_std={axis: stdev(x[axis] for x in per_seed.values()) for axis in AXES},
        by_subset=per_subset, by_compression=by_length,
        macro_joint=mean(x["joint"] for x in per_subset.values()),
        added_cpu_ms={q: timings[math.ceil(frac * len(timings)) - 1] if timings else None
                      for q, frac in (("p50", .50), ("p95", .95))},
    )


def paired(reference, comparison):
    by_key = {(row["tag"], row["trace_id"]): row for row in reference}
    clusters = defaultdict(set)
    differences = defaultdict(list)
    transitions = Counter()
    for row in comparison:
        trace_id = row["trace_id"]
        prior = by_key[row["tag"], trace_id]
        clusters[row["group_id"]].add(trace_id)
        differences[trace_id].append(tuple(int(row[axis + "_correct"]) - int(prior[axis + "_correct"])
                                           for axis in AXES))
        if row["step_correct"] != prior["step_correct"]:
            transitions["step_improved" if row["step_correct"] else "step_regressed"] += 1
        if row["joint_correct"] != prior["joint_correct"]:
            transitions["joint_improved" if row["joint_correct"] else "joint_regressed"] += 1
    trace_means = {key: tuple(map(mean, zip(*values))) for key, values in differences.items()}
    cluster_totals = []
    for group in sorted(clusters):
        group_ids = sorted(clusters[group])
        cluster_totals.append((len(group_ids), [sum(trace_means[i][axis] for i in group_ids)
                                               for axis in range(len(AXES))]))
    rng = random.Random(42)
    samples = [[] for _ in AXES]
    for _ in range(2000):
        sample = rng.choices(cluster_totals, k=len(cluster_totals))
        n = sum(count for count, _ in sample)
        for index, dist in enumerate(samples):
            dist.append(sum(totals[index] for _, totals in sample) / n)
    intervals = {}
    for index, (axis, dist) in enumerate(zip(AXES, samples, strict=True)):
        dist.sort()
        intervals[axis] = dict(delta=mean(values[index] for values in trace_means.values()),
                               low=dist[50], high=dist[1950])
    return dict(groups=len(clusters), resamples=2000, seed=42, delta_ci95=intervals,
                paired_seed_trace_transitions=dict(transitions))


def write_predictions(dest, records, raw_rows):
    dest.mkdir(exist_ok=False)
    write_jsonl(dest / "graphs.jsonl", ({k: v for k, v in r.items() if k != "baselines"} for r in records))
    write_jsonl(dest / "predictions.jsonl", (r for method in METHODS for r in raw_rows[method]))


def write_metrics(dest, records, scored, tags):
    write_jsonl(dest / "scored_predictions.jsonl", (r for method in METHODS for r in scored[method]))
    write_jsonl(dest / "errors.jsonl", (r for method in METHODS for r in scored[method] if not r["joint_correct"]))
    metrics = dict(
        traces=len(records), edges=sum(len(r["edges"]) for r in records),
        traces_with_connected_candidate=sum(any(r["scores"]["weighted"][i] > 0 for i in r["candidates"])
                                            for r in records),
        edge_evidence=dict(Counter(reason for r in records for e in r["edges"] for reason in e["evidence"])),
        methods={method: summarize(scored[method], tags) for method in METHODS},
        paired={f"{new}_minus_{base}": paired(scored[base], scored[new])
                for new, base in (("equal", "kev"), ("weighted", "kev"), ("weighted", "equal"))},
    )
    write_json(dest / "metrics.json", metrics)
    return metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("dev", "heldout"))
    parser.add_argument("--output", type=Path, default=ROOT / "results/p5_graph_v1")
    args = parser.parse_args()
    protocol = frozen()
    selection = read_json(OUT / "selection.json")
    if selection["protocol_hash"] != digest(protocol):
        raise ValueError("P3 selection belongs to another protocol")
    tags = selection["selected_tags"]
    receipt = read_json(OUT / "local_delivery_receipt.json")
    hashes = {row["path"].replace("\\", "/"): row["sha256"]
              for row in read_json(ROOT / receipt["manifest"])["files"]}
    audit_records = list(read_jsonl(OUT / "input_audit.jsonl"))
    if digest(audit_records) != protocol["input_audit_hash"]:
        raise ValueError("P3 input audit differs from the freeze")
    audits = {row["trace_id"]: row for row in audit_records}
    identity = dict(
        p3_protocol_hash=digest(protocol), p3_selection_sha256=sha256_file(OUT / "selection.json"),
        p3_delivery_manifest_sha256=sha256_file(ROOT / receipt["manifest"]), tags=tags,
        source={name: sha256_file(Path(__file__).with_name(name)) for name in ("p5_graph.py", "p5_graph_eval.py")},
        edge_weights=EDGE_WEIGHTS, hop_discount=HOP_DISCOUNT, strength_grid=list(STRENGTHS),
        heldout=list(HELDOUT), evidence_scope="exact frozen visible execution text plus public step headers",
        method="maximum product path to the observable symptom; log(Kev probability) plus strength times path score",
    )
    freeze_path = args.output / "selection.json"
    if args.phase == "dev":
        args.output.mkdir(parents=True, exist_ok=False)
        ids = protocol["splits"]["dev"]
        records = prepare_split("dev", ids, audits, tags, hashes)
        candidates = {(method, strength): predict(records, tags, method, strength)
                      for strength in STRENGTHS for method in METHODS[1:]}
        baseline = predict(records, tags, "kev", 0)
        labels = load_labels("dev", ids, tags, hashes, audits)
        grid = {}
        for strength in STRENGTHS:
            grid[str(strength)] = {method: summarize(score(candidates[method, strength], labels), tags)
                                   for method in METHODS[1:]}
        strength = max(STRENGTHS, key=lambda value: (grid[str(value)]["weighted"]["macro_joint"], -value))
        raw_rows = {"kev": baseline, **{method: candidates[method, strength] for method in METHODS[1:]}}
        scored = {method: score(rows, labels) for method, rows in raw_rows.items()}
        write_predictions(args.output / "dev", records, raw_rows)
        metrics = write_metrics(args.output / "dev", records, scored, tags)
        write_json(args.output / "dev_grid.json", grid)
        write_json(freeze_path, dict(identity=identity, strength=strength,
                                     rule="dev weighted macro Joint; tie goes to smaller positive strength",
                                     dev_grid_sha256=sha256_file(args.output / "dev_grid.json")))
        print(f"dev: {metrics['traces']} traces, frozen strength={strength}")
    else:
        selected = read_json(freeze_path)
        if selected["identity"] != identity or selected["dev_grid_sha256"] != sha256_file(args.output / "dev_grid.json"):
            raise ValueError("dev freeze or source changed")
        for split in HELDOUT:
            if (args.output / split).exists():
                raise FileExistsError(args.output / split)
        data = {}
        sealed_predictions = {}
        for split in HELDOUT:
            ids = protocol["splits"][split]
            records = prepare_split(split, ids, audits, tags, hashes)
            raw_rows = {method: predict(records, tags, method, selected["strength"]) for method in METHODS}
            dest = args.output / split
            write_predictions(dest, records, raw_rows)
            sealed_predictions[split] = sha256_file(dest / "predictions.jsonl")
            data[split] = records, raw_rows
        write_json(args.output / "heldout_predictions_seal.json", dict(
            selection_sha256=sha256_file(freeze_path), prediction_sha256=sealed_predictions,
            heldout_labels_opened=False,
        ))
        for split, (records, raw_rows) in data.items():
            labels = load_labels(split, protocol["splits"][split], tags, hashes, audits)
            scored = {method: score(rows, labels) for method, rows in raw_rows.items()}
            metrics = write_metrics(args.output / split, records, scored, tags)
            print(f"{split}: {metrics['traces']} traces")
        write_json(args.output / "status.json", dict(status="completed_offline_graph_reranking",
                                                    splits=["dev", *HELDOUT], model_calls=0,
                                                    selection_sha256=sha256_file(freeze_path)))


if __name__ == "__main__":
    main()
