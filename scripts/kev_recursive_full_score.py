"""Offline verification and paired scoring for the full-trajectory Kev search."""

from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import sqlite3
from urllib.parse import urlsplit

from kev_recursive_train_score import METHODS, NAMES, ROOT, TRACES, index_rows, load_reference, score_method
from kev_recursive_train_audit import recovery_distance, validate_decision
from kev_recursive_train_data import TRANSPORT, archived_answers
from fa_exp.io import read_json, read_jsonl, sha256_file, write_json, write_jsonl
from fa_exp.prompts.build import Encoder, INSTRUCTIONS


PUBLIC = ROOT / "results/kev_recursive_train_20261127"
LOCAL = ROOT / "results/kev_recursive_train_guard_20261128"
OUT = ROOT / "results/kev_recursive_full_context_20261128"
RUN = OUT / "native"
REPORT = ROOT / "reports/KEV_RECURSIVE_FULL_CONTEXT_20261128.md"
TARGETS = {"gold": "严格训练步骤", "benchmark_gold": "原始基准步骤"}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def request_sha(request):
    return hashlib.sha256(json.dumps(request, ensure_ascii=False, separators=(",", ":")).encode()).hexdigest()


def deltas(trace_id, record, local, case, ref, arm):
    full_metric = score_method(record, arm, record["top3"], ref)
    local_metric = score_method(local, arm, local["top3"], ref)
    new_paths = [b["path"] for b in record["branches"][arm]]
    local_paths = [b["path"] for b in local["branches"][arm]]
    endpoints = {p[-1] for p in new_paths}
    facts = dict(route=record["final_routes"][arm], paths_changed=new_paths != local_paths,
                 endpoints_changed=endpoints != {p[-1] for p in local_paths},
                 prediction_changed=record["predictions"][arm] != local["predictions"][arm],
                 two_or_more_moves=any(len(p) >= 3 for p in new_paths))
    per_target = {}
    for key in TARGETS:
        now, before = full_metric[key], local_metric[key]
        accepted = ref[key]
        harm_kept = now["hurt"] and not endpoints.isdisjoint(accepted)
        numbers = {field: now[field] for field in ("baseline", "correct", "outside", "examined", "reached",
                                                    "rescued", "reranked", "hurt", "outside_visits")}
        numbers.update(local_correct=before["correct"], local_to_full_gain=not before["correct"] and now["correct"],
                       local_to_full_loss=before["correct"] and not now["correct"],
                       harmed_with_gold_endpoint=harm_kept, harmed_without_gold_endpoint=now["hurt"] and not harm_kept)
        depth = recovery_distance(case, record, accepted, arm) if now["rescued"] else None
        per_target[key] = {"counts": numbers, "outside_recovery_distance": depth}
    return dict(trace_id=trace_id, arm=arm, local_prediction=local["predictions"][arm],
                full_prediction=record["predictions"][arm], **facts, labels=per_target)


def replay(case, canonical, record, reference_request, decisions, revision, encoder, stats, keys, verified):
    tid = case["trace_id"]
    steps = canonical["steps"]
    ids = [s["step_id"] for s in steps]
    criteria = reference_request["questions"]["decisive_step"]["criteria"]
    packed = [{k: s[k] for k in ("step_id", "kind", "agent_id", "content", "candidate")} for s in steps]
    require(case["task_query"] == canonical["task_query"] and packed == case["steps"], f"Canonical text mismatch: {tid}")
    require(len(set(ids)) == len(ids) and list(criteria.items()) == list(case["criteria"].items()) and
            list(criteria) == [s["step_id"] for s in steps if s["candidate"]], f"Canonical criteria/order mismatch: {tid}")
    require(case["base_request_sha256"] == hashlib.sha256(json.dumps(reference_request, ensure_ascii=False).encode()).hexdigest(),
            f"Archived baseline input mismatch: {tid}")
    seeds = case["baseline_ranked"][:3]
    require(seeds == record["top3"] and case["baseline_choice"] == record["baseline"] == seeds[0] and
            len(seeds) == min(3, len(criteria)), f"Wrong baseline/seeds: {tid}")
    require(record["context_scope"] == "full_trajectory", f"Wrong context scope: {tid}")
    blocks = [f"{s['step_id']} | Agent {s['agent_id'] or 'environment'} | {s['kind']}\n{s['content']}" for s in steps]
    state = "Task:\n" + canonical["task_query"] + "\n\nFailed execution, in chronological order:\n" + "\n\n".join(blocks)
    baseline_full = state == reference_request["state"]
    q = {"type": "choice", "instructions": INSTRUCTIONS["v3"], "criteria": {}}
    require(reference_request["model"] == "kev-4b" and
            reference_request["questions"] == {"decisive_step": {**q, "criteria": criteria}},
            f"Wrong frozen baseline model/instruction/question schema: {tid}")
    request = {"model": "kev-4b", "state": state, "questions": {"decisive_step": q}}
    # Encoder.count_request tokenizes each component independently. The task,
    # original steps and question are identical across this trace's requests.
    overhead = encoder.count_request(request)
    opt_cost = {sid: 2 + len(encoder.ids(f"{sid}: {desc}" if desc else sid)) for sid, desc in criteria.items()}

    def judge(arm, phase, opts, stored_key):
        q["criteria"] = {sid: criteria[sid] for sid in opts}
        key = request_sha(request)
        require(stored_key == key and key in decisions, f"Complete state/options/key mismatch: {tid}/{arm}/{key}")
        value = decisions[key]
        count = overhead + sum(opt_cost[s] for s in opts)
        if key not in verified:
            validate_decision(key, value, opts, count, revision)
            if value["origin"] == "identical_global":
                require(key == request_sha(reference_request) and value["choice"] == case["baseline_choice"] and
                        value["probabilities"] == case["baseline_probs"], f"Nonidentical global reuse: {tid}")
            verified.add(key)
        stats[arm][phase + "_calls"] += 1
        stats[arm][phase + "_tokens"] += count
        stats[arm]["logical_calls"] += 1
        stats[arm]["logical_tokens"] += count
        keys[arm].add(key)
        return value

    index = {sid: i for i, sid in enumerate(ids)}
    parents = {sid: [] for sid in ids}
    children = {sid: [] for sid in ids}
    for edge in case["dependency_edges"]:
        earlier, later = edge["source"], edge["target"]
        require(index[earlier] < index[later] and earlier not in parents[later], f"Invalid public edge: {tid}")
        parents[later].append(earlier)
        children[earlier].append(later)
    require(parents == case["dependency_parents"] and children == case["dependency_children"], f"Graph mismatch: {tid}")
    neighbors = {}
    for i, sid in enumerate(ids):
        temporal = ids[max(0, i - 1):i] + ids[i + 1:i + 2]
        require(temporal == case["temporal_neighbors"][sid], f"Adjacent step mismatch: {tid}/{sid}")
        neighbors["temporal", sid] = temporal
        neighbors["dependency", sid] = parents[sid] + children[sid]

    for arm in METHODS:
        branches = record["branches"][arm]
        require([b["seed"] for b in branches] == seeds, f"Branch seed/order mismatch: {tid}/{arm}")
        endpoints = set()
        moved = False
        for branch in branches:
            path = [branch["seed"]]
            evaluated = set()
            rounds = iter(branch["rounds"])
            while True:
                pivot = path[-1]
                vicinity = {pivot, *neighbors[arm, pivot]}
                ordered = [s for s in ids if s in vicinity]
                opts = [s for s in ordered if s in criteria]
                evaluated.update(opts)
                if len(opts) == 1:
                    stop = "no_eligible_neighbor"
                    break
                log = next(rounds, None)
                require(log and log["pivot"] == pivot and log["neighborhood"] == ordered and
                        log["evidence"] == ids and log["candidates"] == opts, f"Neighborhood/ballot mismatch: {tid}/{arm}/{pivot}")
                result = judge(arm, "round", opts, log["judgment"])
                winner, prob = result["choice"], result["probabilities"]
                if prob[winner] <= prob[pivot]:
                    stop = "no_strict_improvement"
                    break
                if winner in path:
                    stop = "cycle"
                    break
                path.append(winner)
            require(next(rounds, None) is None and path == branch["path"] and stop == branch["stop"] and
                    branch["evaluated"] == [s for s in ids if s in evaluated], f"Walk replay mismatch: {tid}/{arm}")
            endpoints.add(path[-1])
            moved |= len(path) > 1
        key = record["final_judgments"][arm]
        if not moved:
            route, pred = "baseline_no_movement", seeds[0]
        elif len(endpoints) == 1:
            route, pred = "single_endpoint", next(iter(endpoints))
        else:
            route = "compare_endpoints"
            pred = judge(arm, "final", [s for s in ids if s in endpoints], key)["choice"]
        require((key is not None) == (route == "compare_endpoints") and route == record["final_routes"][arm] and
                pred == record["predictions"][arm], f"Final vote/route mismatch: {tid}/{arm}")
    return baseline_full


def aggregate(pairs):
    summary = {}
    for arm in METHODS:
        subset = [p for p in pairs if p["arm"] == arm]
        facts = {k: sum(p[k] for p in subset) for k in ("paths_changed", "endpoints_changed", "prediction_changed", "two_or_more_moves")}
        summary[arm] = dict(**facts, routes=dict(Counter(p["route"] for p in subset)), labels={})
        for target in TARGETS:
            counts = Counter()
            distances = []
            for p in subset:
                item = p["labels"][target]
                counts.update(item["counts"])
                if item["outside_recovery_distance"] is not None:
                    distances.append({"trace_id": p["trace_id"], "step": p["full_prediction"], **item["outside_recovery_distance"]})
            require(counts["local_to_full_gain"] - counts["local_to_full_loss"] == counts["correct"] - counts["local_correct"] and
                    counts["rescued"] + counts["reranked"] - counts["hurt"] == counts["correct"] - counts["baseline"] and
                    counts["harmed_with_gold_endpoint"] + counts["harmed_without_gold_endpoint"] == counts["hurt"],
                    f"Transition accounting error: {arm}/{target}")
            summary[arm]["labels"][target] = dict(counts=counts, recovered=distances)
    return summary


def read_database(path):
    with sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True) as connection:
        require(connection.execute("PRAGMA quick_check").fetchall() == [("ok",)], f"Damaged database: {path}")
        return {k: json.loads(v) for k, v in connection.execute("SELECT key, response FROM decisions")}


def verify_archive(decisions, manifest):
    local_path = PUBLIC / "native/decisions.sqlite3"
    control_path = LOCAL / "context_control/full_context_predictions.jsonl"
    seals = {"local": sha256_file(local_path), "control": sha256_file(control_path)}
    require(seals == manifest["historical_cache_sha256"], "Historical response archive seal mismatch")
    sources = {"identical_archived_native": read_database(local_path),
               "identical_full_context_control": {r["key"]: r for r in read_jsonl(control_path)}}
    for key, item in decisions.items():
        origin = item["origin"]
        if origin in sources:
            reference = sources[origin].get(key)
            require(reference is not None and all(item[k] == reference[k] for k in
                    ("key", "tokens", "model_revision", "choice", "probabilities")), f"Changed historical answer: {key}")
        else:
            require(origin in {"native_single", "identical_global"}, f"Unknown decision source: {origin}")


def verify_replicas(decisions, identity):
    path = OUT / "infrastructure/replica_check.json"
    records = read_json(path)["replicas"]
    replicas = {r["port"]: r for r in records}
    require(len(replicas) == len(records), "Duplicate replica port")
    match_fields = ("checkpoint", "revision", "numerical_kernel_config", "full_answer", "n_tokens", "no_truncation")
    for r in records:
        require(r["identity"] == identity["checkpoint_identity"] and r["kernel"]["dtype"] == "bfloat16" and
                all(r["matches"][field] is True for field in match_fields), f"Replica check failed: {r['port']}")
    used = Counter()
    for value in decisions.values():
        if value["origin"] == "native_single":
            port = urlsplit(value["endpoint"]).port
            require(port in replicas and value["tokens"] <= replicas[port]["max_state_tokens"],
                    f"Endpoint or length outside replica record: {value['key']}")
            used[port] += 1
    return {"registered": len(replicas), "used": len(used), "unique_new_requests_per_port": dict(used),
            "preflight_sha256": sha256_file(path)}


def audit():
    manifest = read_json(RUN / "manifest.json")
    seal = read_json(PUBLIC / "public_manifest.json")
    freeze_path = ROOT / "data/splits/p3_formal_v1_freeze.json"
    freeze = read_json(freeze_path)
    identity = read_json(ROOT / "results/paper_evidence_ceiling_20261127/run/identity.json")
    runner_path = ROOT / "scripts/kev_recursive_full_run.py"
    original = PUBLIC / "public_inputs.jsonl"
    labels = PUBLIC / "evaluation/train_labels.jsonl"
    local_file = LOCAL / "native/results.jsonl"
    local_audit = read_json(LOCAL / "evaluation/replay_audit.json")
    require(manifest["checkpoint"] == identity["checkpoint_identity"] and manifest["model_revision"] == identity["model_revision"] and
            manifest["endpoint_policy"] == local_audit["endpoint_policy"] == "keep_initial_if_no_move" and
            manifest["runner_sha256"] == sha256_file(runner_path) and
            manifest["shared_walk_sha256"] == sha256_file(ROOT / "scripts/kev_recursive_train_run.py"),
            "Runner, endpoint policy, or checkpoint mismatch")
    require(seal["public_inputs_sha256"] == manifest["input_sha256"] == local_audit["sha256"]["inputs"] == sha256_file(original) and
            local_audit["sha256"]["predictions"] == sha256_file(local_file) and local_audit["sha256"]["gold_manifest"] == sha256_file(labels)
            and seal["source_sha256"]["data/processed/traces.jsonl"] == sha256_file(TRACES)
            and seal["source_sha256"]["data/splits/p3_formal_v1_freeze.json"] == sha256_file(freeze_path),
            "Source, local comparison, or split seal mismatch")
    native = index_rows(RUN / "results.jsonl")
    local = index_rows(local_file)
    cases = index_rows(original)
    references = load_reference(labels)
    seeds = archived_answers(read_json(TRANSPORT / "features/manifest.json"))
    expected = set(freeze["splits"]["train"])
    require(len(expected) == len(freeze["splits"]["train"]) == 1181 and native.keys() == local.keys() == cases.keys() ==
            references.keys() == seeds.keys() == expected, "Incomplete or mismatched paired training population")
    progress = read_json(RUN / "progress.json")
    require(progress["completed"] == progress["total"] == len(expected) and progress["failed"] == 0, "Incomplete final runner state")
    database_path = RUN / "decisions.sqlite3"
    # A closed writer can leave a committed WAL while other readers are
    # attached. Read SQLite's transaction view and seal its logical rows.
    decisions = read_database(database_path)
    rows_hash = hashlib.sha256()
    for k, v in sorted(decisions.items()):
        rows_hash.update(json.dumps([k, v], sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode() + b"\n")
    verify_archive(decisions, manifest)
    replicas = verify_replicas(decisions, identity)
    enc = Encoder(ROOT / freeze["prompt_config"]["tokenizer_json"])
    keys, stats = defaultdict(set), defaultdict(Counter)
    pairs, verified, seen = [], set(), set()
    exact_baselines = 0
    for trace in read_jsonl(TRACES):
        tid = trace["trace_id"]
        if tid not in expected:
            continue
        require(tid not in seen, f"Repeated canonical trace: {tid}")
        seen.add(tid)
        case, record, previous = cases[tid], native[tid], local[tid]
        original_request = read_json(ROOT / f"data/processed/p3_formal_v1/train/{tid}.json")
        raw_answer, raw_sha = seeds[tid]
        ranked = sorted(case["criteria"], key=lambda sid: (-raw_answer["probabilities"][sid], sid != raw_answer["choice"]))
        require(raw_sha == case["base_request_sha256"] and case["baseline_choice"] == raw_answer["choice"] and
                case["baseline_probs"] == raw_answer["probabilities"] and ranked == case["baseline_ranked"] and
                previous["top3"] == record["top3"], f"Archived baseline or seed order mismatch: {tid}")
        identical = replay(case, trace, record, original_request, decisions, identity["model_revision"],
                           enc, stats, keys, verified)
        exact_baselines += identical
        pairs.extend(dict(baseline_state_identical=identical,
                          **deltas(tid, record, previous, case, references[tid], arm)) for arm in METHODS)
    require(seen == expected and verified == decisions.keys(), "Unverified public trace or unused/missing native response")
    origins = Counter(d["origin"] for d in decisions.values())
    require(len(verified) == progress["unique"] and origins == Counter(progress["origins"]), "Progress accounting disagrees with SQLite")
    error_log = RUN / "errors.jsonl"
    error_rows = list(read_jsonl(error_log)) if error_log.exists() else []
    failed_ids = {r["id"] for r in error_rows}
    require(failed_ids <= seen, "An earlier failure references an unknown trace")
    costs = {}
    for arm in METHODS:
        costs[arm] = {**stats[arm], "local_logical_calls": local_audit["arms"][arm]["logical_calls"],
                      "local_logical_tokens": local_audit["arms"][arm]["logical_tokens"], "unique_if_run_alone": len(keys[arm]),
                      "unique_tokens_if_run_alone": sum(decisions[k]["tokens"] for k in keys[arm])}
    unique_tokens = sum(d["tokens"] for d in decisions.values())
    tokens_by_origin = Counter()
    for d in decisions.values():
        tokens_by_origin[d["origin"]] += d["tokens"]
    total_tokens = list(d["tokens"] for d in decisions.values())
    summary = dict(traces=len(seen), baseline_states_with_identical_full_text=exact_baselines,
                   model_revision=identity["model_revision"], checkpoint=manifest["checkpoint"], endpoint_policy=manifest["endpoint_policy"],
                   canonical_steps_verified=sum(len(c["steps"]) for c in cases.values()),
                   checkpoint_check="Sealed runner verifies full checkpoint identity and dtype on new calls. Cached responses carry a verified model revision.",
                   replay="All complete chronological public tasks/states, option IDs and descriptions, request hashes, input token counts, probability maps, moves, stop decisions and final routes verified.",
                   unique_requests=len(verified), unique_tokens=unique_tokens, origins=dict(origins), tokens_by_origin=dict(tokens_by_origin),
                   shared_request_keys=len(keys["temporal"] & keys["dependency"]), max_request_tokens=max(total_tokens),
                   unique_over_16384=sum(v > 16384 for v in total_tokens), unique_over_32768=sum(v > 32768 for v in total_tokens),
                   costs=costs, replicas=replicas, arms=aggregate(pairs),
                   earlier_run_errors={"logged_events": len(error_rows), "distinct_traces_completed_later": len(failed_ids)},
                   by_baseline_state={bucket:aggregate([p for p in pairs if p["baseline_state_identical"] == flag])
                                      for flag, bucket in ((True, "same"), (False, "different"))},
                   sha256=dict(public=sha256_file(original), gold=sha256_file(labels),
                   predictions=sha256_file(RUN/"results.jsonl"), decision_rows=rows_hash.hexdigest(),
                   database_file_after_checkpoint=(sha256_file(database_path) if not Path(str(database_path) + "-wal").exists()
                                                   or Path(str(database_path) + "-wal").stat().st_size == 0 else None),
                   manifest=sha256_file(RUN/"manifest.json"),
                   guard_predictions=sha256_file(local_file), guard_audit=sha256_file(LOCAL/"evaluation/replay_audit.json"),
                   runner=manifest["runner_sha256"], scorer=sha256_file(__file__)))
    return summary, pairs


def render(s):
    n = s["traces"]
    dep_counts, time_counts = (s["arms"][arm]["labels"]["gold"]["counts"] for arm in METHODS)
    lines = ["# KEV 在每一轮都读取完整轨迹的训练集实验", "",
             f"在同一批 {n:,} 条 P3 训练轨迹上，从存档的 KEV 前三名分别追查，每轮比较和终点裁决都提供任务与全部公开步骤原文。"
             "初筛、候选顺序、依赖图、时间邻居、模型权重和无移动时保留首选的规则均沿用上一版。",
             "", f"按严格步骤标注，初排命中 {dep_counts['baseline']} 条。依赖搜索和时间搜索分别命中 "
             f"{dep_counts['correct']} 和 {time_counts['correct']} 条，对比局部原文分别变化 "
             f"{dep_counts['correct']-dep_counts['local_correct']:+d} 和 {time_counts['correct']-time_counts['local_correct']:+d} 条。"
             f"在初始前三均错的 {dep_counts['outside']} 条中，两种搜索最终分别找回 "
             f"{dep_counts['rescued']} 和 {time_counts['rescued']} 条。",
             "", "## 最终归因与逐例对照", "",
             "| 标注口径 | 搜索方法 | 初排正确 | 上次局部原文正确 | 本次完整原文正确 | 比初排净增 | 局部错→完整对 | 局部对→完整错 |",
             "|---|---|---:|---:|---:|---:|---:|---:|"]
    for target, label in TARGETS.items():
        for arm in METHODS:
            c = s["arms"][arm]["labels"][target]["counts"]
            lines.append(f"| {label} | {NAMES[arm]} | {c['baseline']}/{n} | {c['local_correct']}/{n} | {c['correct']}/{n} "
                         f"（{100*c['correct']/n:.2f}%） | {c['correct']-c['baseline']:+d} | {c['local_to_full_gain']} | {c['local_to_full_loss']} |")
    lines.extend(["", "严格口径按冻结训练目标中权重大于零的步骤计分。原始基准口径按未投影的原始可接受步骤集合计分，"
                  "两个口径都要求最终输出命中一个标注。检查点 `lr2e-5_s42` 已用这批轨迹微调，表中结果衡量已见样本上的变化。",
                  "", "## 初排改对和改错发生在哪里", "",
                  "| 标注口径 | 搜索方法 | 初始前三均错 | 在这些轨迹中列入选项 | 实际移动到标注 | 最终池外追回 | 池内改对 | 初排对→搜索错 | 改错时标注仍在终点 | 改错时终点已丢失标注 |",
                  "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|"])
    for target, label in TARGETS.items():
        for arm in METHODS:
            c = s["arms"][arm]["labels"][target]["counts"]
            cells = [label, NAMES[arm], *(c[k] for k in ("outside", "examined", "reached", "rescued", "reranked",
                                                         "hurt", "harmed_with_gold_endpoint", "harmed_without_gold_endpoint"))]
            lines.append("| " + " | ".join(map(str, cells)) + " |")
    lines.extend(["", "“池内改对”指初排第一名错、前三中有标注、最终命中。“池外追回”指初始前三均错、最终命中。"
                  "每条轨迹在每种方法下只计一次。只读步骤可作为证据，无法作为归责选项。",
                  "", "依赖候选为当前步骤的直接前驱和后继，来自公开执行记录中自动推断的引用、交接和文本复用等关系。"
                  "时间候选为原始顺序的前一步和后一步。每轮都包含当前步骤，只有邻居在同轮严格胜出且尚未访问时才移动。"
                  "三条路径都没移动时沿用初始首选。若发生移动，终点唯一时直接返回，有多个终点时让 KEV 再读全轨迹从中选择。",
                  "", "## 是否有必须走两步才能找回的标注", "",
                  "| 标注口径 | 邻域 | 池外追回 | 选中步骤距任一起点最近也要 ≥2 跳 | 实际最快到达选中步骤也要 ≥2 次移动 |",
                  "|---|---|---:|---:|---:|"])
    for target, label in TARGETS.items():
        for arm in METHODS:
            recovered = s["arms"][arm]["labels"][target]["recovered"]
            static = sum(r["static_min_to_selected_gold"] >= 2 for r in recovered)
            observed = sum(r["observed_min_moves_to_selected_gold"] >= 2 for r in recovered)
            lines.append(f"| {label} | {NAMES[arm]} | {len(recovered)} | {static} | {observed} |")
    dep, temp = (s["arms"][arm] for arm in METHODS)
    shared = sorted({(r["trace_id"], r["step"]) for r in dep["labels"]["gold"]["recovered"]} &
                    {(r["trace_id"], r["step"]) for r in temp["labels"]["gold"]["recovered"]})
    if shared:
        items = "、".join(f"`{tid}` 的第 {int(step[1:])} 步" for tid, step in shared)
        lines.extend(["", f"按严格口径，两种方法共同找回 {len(shared)} 条轨迹的同一步骤，分别为{items}。"])
    lines.extend(["", "距离从三个初始候选取最小值，只沿可作为候选的邻居移动。一个标注步骤可能就在某个起点的邻域里，却是另外一条分支移动两次才选中。"
                  f"在全部轨迹中，依赖搜索和时间搜索分别有 {dep['two_or_more_moves']}、{temp['two_or_more_moves']} 条出现同一分支移动至少两次。",
                  "", "## 计算量与核验", "",
                  "| 搜索方法 | 上次逻辑调用 | 本次逻辑调用 | 本次其中终裁 | 上次逻辑输入 tokens | 本次逻辑输入 tokens | 本次组内不同请求 |",
                  "|---|---:|---:|---:|---:|---:|---:|"])
    for arm in METHODS:
        c = s["costs"][arm]
        lines.append(f"| {NAMES[arm]} | {c['local_logical_calls']:,} | {c['logical_calls']:,} | {c['final_calls']:,} | "
                     f"{c['local_logical_tokens']:,} | {c['logical_tokens']:,} | {c['unique_if_run_alone']:,} |")
    origins = s["origins"]
    interruption = s["earlier_run_errors"]
    lines.extend(["", f"逻辑调用从初筛结束后开始计数，重复比较每次都计。两组共用 {s['shared_request_keys']:,} 个相同请求。"
                  f"两组合并去重后共 {s['unique_requests']:,} 个请求、{s['unique_tokens']:,} 个输入 tokens，"
                  f"最长 {s['max_request_tokens']:,} tokens。"
                  f"其中本次实际新增 {origins.get('native_single', 0):,} 次不同请求、"
                  f"{s['tokens_by_origin'].get('native_single', 0):,} 个输入 tokens，其余复用完全相同请求的存档输出。"
                  + (f"运行中途记录 {interruption['logged_events']} 次失败事件，涉及 {interruption['distinct_traces_completed_later']} 条最终完成的轨迹。"
                     "这些失败事件未计入成功请求数。" if interruption["logged_events"] else ""),
                  "", f"逐项核验覆盖 {n:,}/{n:,} 条轨迹和 {s['canonical_steps_verified']:,} 条原始步骤。"
                  "核验以公开源记录重拼每条请求，验证任务、原文顺序、候选 ID 及描述、请求哈希、分词数、检查点版本和概率向量，"
                  "再依据每轮分数从三个起点独立重走路径，复核平手、回环和无移动终止以及最终输出。"
                  f"新推理的检查点指纹与精度由运行器在收到响应时校验，实际使用的 {s['replicas']['used']} 个端点均通过同题复核。",
                  "", f"相较局部版，依赖搜索在 {dep['paths_changed']} 条轨迹中走过不同路径，终点集合改变 {dep['endpoints_changed']} 条。"
                  f"时间搜索分别为 {temp['paths_changed']} 条和 {temp['endpoints_changed']} 条。"
                  "全程补回原文可能同时改变中间路径和最终裁决。",
                  "", "## 按初筛是否看过相同原文拆分", "",
                  "逐字对比初筛的任务及步骤正文与本轮使用的完整正文。相同组只改变可选步骤范围。"
                  "不同组同时改变可选范围并恢复初筛预算下省略的正文。两组轨迹长度、难度可能不同。",
                  "", "| 标注口径 | 初筛正文 | 轨迹数 | 邻域 | 池外追回 / 初始前三均错 | 误改 / 初排原判对 |",
                  "|---|---|---:|---|---:|---:|"])
    for target, label in TARGETS.items():
        for key, state in (("same", "与完整原文相同"), ("different", "与完整原文不同")):
            num = s["baseline_states_with_identical_full_text"] if key == "same" else n - s["baseline_states_with_identical_full_text"]
            for arm in METHODS:
                c = s["by_baseline_state"][key][arm]["labels"][target]["counts"]
                lines.append(f"| {label} | {state} | {num} | {NAMES[arm]} | {c['rescued']}/{c['outside']} | {c['hurt']}/{c['baseline']} |")
    lines.extend(["", "逐条轨迹的两种标注转移、距离和候选路径见核验文件。"
                  "在项目根目录运行 `python -B scripts/kev_recursive_full_score.py` 可离线复现本页。",
                  "", "[逐例对照](../results/kev_recursive_full_context_20261128/evaluation/paired_traces.jsonl) · "
                  "[核验与分组统计](../results/kev_recursive_full_context_20261128/evaluation/replay_audit.json) · "
                  "[逐轮候选和路径](../results/kev_recursive_full_context_20261128/native/results.jsonl) · "
                  "[上次局部原文报告](KEV_RECURSIVE_TRAIN_GUARD_20261128.md)"])
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    result, pairs = audit()
    write_jsonl(OUT / "evaluation/paired_traces.jsonl", pairs)
    write_json(OUT / "evaluation/replay_audit.json", result)
    REPORT.write_text(render(result), encoding="utf-8")
    print(f"Verified {result['traces']} paired traces and {result['unique_requests']} distinct full-state requests.")
