"""Audit frozen dependency walks and compare routing policies on the same training trajectories."""
from collections import Counter, deque
from itertools import combinations
import json
from pathlib import Path
import sqlite3
from urllib.parse import urlsplit

from kev_recursive_train_score import ROOT, index_rows, transitions
from kev_recursive_full_run import complete_state, check
from kev_recursive_train_run import request_key
from kev_investigation_policy import ARMS, PROMPTS, final_request, route_request
from fa_exp.io import read_json, sha256_file, write_json, write_jsonl
from fa_exp.prompts.build import Encoder

PUBLIC = ROOT / "results/kev_recursive_train_20261127"
OLDER = ROOT / "results/kev_recursive_full_context_20261128"
OUT = ROOT / "results/kev_investigation_walk_20261128"
REPORT = ROOT / "reports/KEV_INVESTIGATION_WALK_20261128.md"
POLICIES = ("dependency", *ARMS)
NAMES = {"dependency": "原嫌疑度", "investigate": "只看追查价值", "joint": "追查价值与嫌疑"}
TARGETS = {"strict": "gold_steps", "benchmark": "benchmark_gold_steps"}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def db_rows(path):
    with sqlite3.connect(Path(path).resolve().as_uri() + "?mode=ro", uri=True) as db:
        require(db.execute("pragma quick_check").fetchall() == [("ok",)], f"Damaged database: {path}")
        return {k: json.loads(v) for k, v in db.execute("select key,response from decisions")}


def graph_distances(case, seeds):
    q = deque(seeds)
    distance = dict.fromkeys(seeds, 0)
    while q:
        sid = q.popleft()
        for nxt in case["dependency_parents"][sid] + case["dependency_children"][sid]:
            if nxt in case["criteria"] and nxt not in distance:
                distance[nxt] = distance[sid] + 1
                q.append(nxt)
    return distance


def confirm_inputs(input_path, label_path, old_path):
    previous = read_json(OLDER / "native/manifest.json")
    seals = read_json(OLDER / "evaluation/replay_audit.json")["sha256"]
    current = read_json(OUT / "native/manifest.json")
    require(sha256_file(input_path) == previous["input_sha256"] == current["input_sha256"] == seals["public"]
            and sha256_file(label_path) == seals["gold"], "Frozen cohort or labels changed")
    require(sha256_file(old_path) == current["original_walk_sha256"] == seals["predictions"]
            and sha256_file(OLDER / "native/decisions.sqlite3") == current["original_db_sha256"], "Frozen old walk changed")
    require(previous["checkpoint"] == current["checkpoint"] and previous["model_revision"] == current["model_revision"],
            "Different model revisions for comparison")
    require(current["policy_sha256"] == sha256_file(ROOT / "scripts/kev_investigation_policy.py") and current["prompts"] == PROMPTS,
            "Changed routing policy")
    return current


def confirm_native_sources(decisions, previous, manifest):
    checks = read_json(OUT / "infrastructure/replica_check.json")["replicas"]
    ports = {}
    for record in checks:
        prov = record["provenance"]
        require(prov["model_revision"] == manifest["model_revision"] and prov["checkpoint_identity"] == manifest["checkpoint"]
                and prov["kernel_environment"]["dtype"] == "bfloat16", "Replica attestation mismatch")
        meta = record["metadata"]["models"][0]
        require(meta["truncate_states"] is False, "State truncation enabled")
        ports[record["port"]] = meta["max_state_tokens"]
    for key, response in decisions.items():
        if key in previous:
            require(response["origin"] == "identical_frozen_request" and all(response[k] == previous[key][k] for k in
                    ("key", "choice", "probabilities", "tokens", "model_revision")), f"Cached origin mismatch at {key}")
        else:
            port = urlsplit(response["endpoint"]).port
            require(response["origin"] == "native_single" and port in ports and response["tokens"] <= ports[port],
                    f"Unverified native origin or context length at {key}")


def decode_branch(case, graph, seed, choose, direct):
    path, keys, evaluated, choices = [seed], [], set(), []
    while True:
        sid = path[-1]
        neighbors = graph[sid]
        evaluated.update(neighbors)
        if len(neighbors) == 1:
            stop = "no_eligible_neighbor"
            break
        answer = choose(sid, neighbors)
        winner, probs = answer["choice"], answer["probabilities"]
        keys.append(answer["key"])
        choices.append((sid, neighbors, winner))
        if direct and winner == sid:
            stop = "selected_current"
            break
        if not direct and probs[winner] <= probs[sid]:
            stop = "no_strict_improvement"
            break
        if winner in path:
            stop = "cycle"
            break
        path.append(winner)
    return path, stop, [s for s in case["criteria"] if s in evaluated], keys, choices


def final_choice(case, paths, ask):
    endpoints = [s for s in case["criteria"] if any(path[-1] == s for path in paths)]
    if all(len(path) == 1 for path in paths):
        return case["baseline_choice"], "baseline_no_movement", None
    if len(endpoints) == 1:
        return endpoints[0], "single_endpoint", None
    response = ask(endpoints)
    return response["choice"], "compare_endpoints", response["key"]


def inspect_trajectory(case, labels, records, archive, fresh, revision, encoder, all_keys, verified, prompt_costs, ties):
    tid = case["trace_id"]
    seeds = case["baseline_ranked"][:3]
    require(seeds[0] == case["baseline_choice"] and len(seeds) == min(3, len(case["criteria"])), f"Top3: {tid}")
    for record in records.values():
        require(seeds == record["top3"] and seeds[0] == record["baseline"], f"Baseline changed: {tid}")
    state = complete_state(case)
    state_tokens = len(encoder.ids(state))
    distance = graph_distances(case, seeds)
    adj = {s: set(case["dependency_parents"][s] + case["dependency_children"][s] + [s]) for s in case["criteria"]}
    graph = {s: [n for n in case["criteria"] if n in adj[s]] for s in adj}
    result = dict(trace_id=tid, top3=seeds, arms={})
    relevant = False
    for arm in POLICIES:
        old = arm == "dependency"
        db = archive if old else fresh
        record = records[arm]
        paths, balloted, stops = [], set(), []
        counts = Counter()

        def ask(options, pivot=None):
            req = final_request(case, state, options) if old or pivot is None else route_request(case, state, arm, pivot, options)
            key = request_key(req)
            a = db[key]
            if (old, key) not in verified:
                question = req["questions"]["decisive_step"]
                # Kev tokenizes the question separately from state; both have the same code path as the runner.
                compact = dict(req, state="")
                prompt_key = json.dumps(question, ensure_ascii=False)
                if prompt_key not in prompt_costs:
                    prompt_costs[prompt_key] = encoder.count_request(compact)
                check(a, key, question["criteria"], state_tokens + prompt_costs[prompt_key], revision)
                if not old and key in archive:
                    require(all(a[f] == archive[key][f] for f in ("choice", "probabilities", "tokens", "model_revision")),
                            f"Identical prior request changed: {tid}/{arm}")
                verified.add((old, key))
            phase = "round" if pivot is not None else "final"
            counts[phase + "_calls"] += 1
            counts["logical_tokens"] += a["tokens"]
            all_keys[arm].add(key)
            return a

        branches = record["branches"][arm]
        require([b["seed"] for b in branches] == seeds, f"Seeds: {tid}/{arm}")
        for b in branches:
            moved, stop, evaluated, keys, choices = decode_branch(
                case, graph, b["seed"], lambda pivot, opts: ask(opts, pivot), not old)
            require(b["path"] == moved and b["stop"] == stop and b["evaluated"] == evaluated,
                    f"Invalid branch path: {tid}/{arm}/{b['seed']}")
            require([r["judgment"] for r in b["rounds"]] == keys, f"Changed route request: {tid}/{arm}")
            paths.append(moved)
            stops.append(stop)
            for turn, (sid, options, winner) in zip(b["rounds"], choices):
                require((sid, options, winner) == (turn["pivot"], turn["candidates"], turn.get("choice", winner)),
                        f"Incorrect recorded action: {tid}/{arm}")
                balloted.update(options)
                if old:
                    probs = db[turn["judgment"]]["probabilities"]
                    if sum(v == probs[winner] for v in probs.values()) > 1:
                        ties["old_top_tie_rounds"] += 1
                        if winner != sid and probs[sid] == probs[winner]:
                            relevant = True
                            ties["guard_changed_rounds"] += 1
        pred, route, key = final_choice(case, paths, ask)
        require((record["predictions"][arm], record["final_routes"][arm], record["final_judgments"][arm]) ==
                (pred, route, key), f"Final vote: {tid}/{arm}")
        visited = set().union(*paths)
        endpoints = {p[-1] for p in paths}
        counts.update(branches=len(paths), moves=sum(len(p) - 1 for p in paths), different_visited=len(visited),
                      multi_hop_traces=int(any(len(p) > 2 for p in paths)))
        scores = {}
        for label, field in TARGETS.items():
            gold = set(labels[field])
            m = transitions(pred, seeds, gold, visited, balloted)
            del m["prediction"]
            m.update(gained=(not m["baseline"] and m["correct"]), lost=m["hurt"],
                     outside_at_endpoint=(m["outside"] and bool(endpoints & gold)),
                     harmed_with_gold_endpoint=(m["hurt"] and bool(endpoints & gold)),
                     harmed_without_gold_endpoint=(m["hurt"] and not bool(endpoints & gold)),
                     recovered_requires_two_hops=(m["rescued"] and distance[pred] >= 2),
                     recovered_via_two_moves=(m["rescued"] and min(p.index(pred) for p in paths if pred in p) >= 2))
            scores[label] = m
        result["arms"][arm] = dict(pred=pred, route=route, paths=paths, stops=stops,
                                   pred_min_graph_hops=distance[pred],
                                   pred_min_actual_moves=min(p.index(pred) for p in paths if pred in p),
                                   costs=dict(counts), labels=scores)
    if relevant:
        # All old walks with no relevant tie agree with direct argmax by induction on the visited pivots.
        def old_request(opts):
            return archive[request_key(final_request(case, state, opts))]
        direct_paths = [decode_branch(case, graph, s, lambda _, opts: old_request(opts), True)[0] for s in seeds]
        winner, _, _ = final_choice(case, direct_paths, old_request)
        ties["affected_traces"].append(dict(trace_id=tid, direct_paths=direct_paths, direct_pred=winner,
                                           original_pred=result["arms"]["dependency"]["pred"]))
    return result


def summarize(rows, all_keys, archive, fresh):
    per_arm = {}
    for arm in POLICIES:
        values = [r["arms"][arm] for r in rows]
        costs, routes, stops = Counter(), Counter(), Counter()
        for value in values:
            costs.update(value["costs"])
            routes[value["route"]] += 1
            stops.update(value["stops"])
        db = archive if arm == "dependency" else fresh
        costs["unique_requests"] = len(all_keys[arm])
        origins = Counter(db[k]["origin"] for k in all_keys[arm])
        metrics = {}
        for target in TARGETS:
            counts = Counter()
            for v in values:
                counts.update(v["labels"][target])
            require(counts["gained"] == counts["reranked"] + counts["rescued"] and
                    counts["correct"] == counts["baseline"] + counts["gained"] - counts["lost"] and
                    counts["lost"] == counts["harmed_with_gold_endpoint"] + counts["harmed_without_gold_endpoint"] and
                    counts["rescued"] <= counts["outside_at_endpoint"] <= counts["reached"] <= counts["examined"] <= counts["outside"],
                    f"Invalid accounting for {arm}/{target}")
            metrics[target] = dict(counts)
        per_arm[arm] = dict(costs=dict(costs), routes=dict(routes), stops=dict(stops), origins=dict(origins), labels=metrics)
    comparisons = {}
    for a, b in combinations(POLICIES, 2):
        paired = Counter()
        for row in rows:
            va, vb = row["arms"][a], row["arms"][b]
            paired["same_paths"] += va["paths"] == vb["paths"]
            paired["same_endpoints"] += {p[-1] for p in va["paths"]} == {p[-1] for p in vb["paths"]}
            paired["same_prediction"] += va["pred"] == vb["pred"]
            for target in TARGETS:
                ma, mb = va["labels"][target], vb["labels"][target]
                ac, bc = ma["correct"], mb["correct"]
                paired[target + "_only_first"] += ac and not bc
                paired[target + "_only_second"] += bc and not ac
                for feature in ("examined", "reached", "outside_at_endpoint", "rescued"):
                    paired[f"{target}_{feature}_only_first"] += ma[feature] and not mb[feature]
                    paired[f"{target}_{feature}_only_second"] += mb[feature] and not ma[feature]
        comparisons[f"{a}_vs_{b}"] = dict(paired)
    return per_arm, comparisons


def write_report(summary, rows):
    arms = summary["arms"]
    lines = ["# Kev 按追查价值直接选择下一步的训练集实验", "",
             "共 1,181 条训练轨迹。各方法从冻结的初排前三分别出发，每轮读取完整公开原文，选项为当前步骤与可归责的依赖邻居。两个新方法各自只发一题，让 Kev 直接给出下一步 ID。选中当前步时停止，选中本路径已访问的邻居时在原地终止。", "",
             "三支都未移动时保留初排首选。只剩一个不同终点时直接采用，有多个终点时以同一个原归责提示在终点间选择。分组依据和所有标注只在推理完成后用于评分。", ""]
    for target, heading in (("strict", "严格训练步骤标注"), ("benchmark", "原始基准步骤标注")):
        m0 = arms["dependency"]["labels"][target]
        lines += [f"## {heading}", "", f"初排正确 {m0['baseline']}/1,181，初排前三全部未命中 {m0['outside']} 条。", "",
                  "| 路由策略 | 池外标注列入选项 | 实际走到 | 留在终点 | 最终追回 | 池内改对 | 总改对 | 总改错 | 最终正确 | 比初排名次第一净增 |",
                  "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
        for arm in POLICIES:
            m = arms[arm]["labels"][target]
            lines += [f"| {NAMES[arm]} | {m['examined']} | {m['reached']} | {m['outside_at_endpoint']} | {m['rescued']} | "
                      f"{m['reranked']} | {m['gained']} | {m['lost']} | {m['correct']}（{m['correct']/len(rows):.2%}） | "
                      f"{m['correct']-m['baseline']:+d} |"]
        lines.append("")
    lines += ["## 原来判对却被改错的轨迹", "",
              "| 严格标注 | 误改总数 | 三个终点均无可接受标注 | 至少一个终点是标注但终判另选 |",
              "|---|---:|---:|---:|"]
    for arm in POLICIES:
        m = arms[arm]["labels"]["strict"]
        lines.append(f"| {NAMES[arm]} | {m['hurt']} | {m['harmed_without_gold_endpoint']} | {m['harmed_with_gold_endpoint']} |")
    lines.append("")
    lines += ["## 同一轨迹上的差异", "",
              "| 前者与后者 | 路径改变的轨迹 | 终点集合改变 | 最终输出改变 | 严格仅前者对 | 严格仅后者对 | 原基准仅前者对 | 原基准仅后者对 |",
              "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for a,b in combinations(POLICIES, 2):
        p = summary["paired"][f"{a}_vs_{b}"]
        lines += [f"| {NAMES[a]} / {NAMES[b]} | {len(rows)-p['same_paths']} | {len(rows)-p['same_endpoints']} | "
                  f"{len(rows)-p['same_prediction']} | {p['strict_only_first']} | {p['strict_only_second']} | "
                  f"{p['benchmark_only_first']} | {p['benchmark_only_second']} |"]
    lines += ["", "在初排前三全错的 55 条中，逐条比较新旧路由，可区分覆盖同一批标注与新增加的标注。", "",
              "| 相对原嫌疑度 | 原未列入、新列入 | 原列入、新未列入 | 原未走到、新走到 | 原走到、新未走到 | 原终点遗漏、新终点有 | 原终点有、新终点遗漏 |",
              "|---|---:|---:|---:|---:|---:|---:|"]
    for arm in ARMS:
        p = summary["paired"][f"dependency_vs_{arm}"]
        values = [p[f"strict_{stage}_only_{side}"] for stage in ("examined", "reached", "outside_at_endpoint")
                  for side in ("second", "first")]
        lines += [f"| {NAMES[arm]} | " + " | ".join(map(str, values)) + " |"]
    lines += ["", "## 路径深度与计算量", "",
              "| 路由策略 | 总移动数 | 至少一支移动两次的轨迹 | 追回步骤最近也需 ≥2 跳（严格） | 最快实际到达也需 ≥2 次移动（严格） | 路由调用 | 终判调用 | 逻辑输入 token | 不同请求 |",
              "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for arm in POLICIES:
        c = arms[arm]["costs"]
        m = arms[arm]["labels"]["strict"]
        lines += [f"| {NAMES[arm]} | {c['moves']} | {c['multi_hop_traces']} | {m['recovered_requires_two_hops']} | "
                  f"{m['recovered_via_two_moves']} | {c['round_calls']:,} | {c['final_calls']:,} | {c['logical_tokens']:,} | {c['unique_requests']:,} |"]
    lines += ["", "逻辑调用从冻结初排结束后统计，重复请求逐次计入逻辑成本。最短图距离从任一初排起点计算，只允许可归责步骤充当中继。重走到已访问步骤前即停，因此回环选择未计为一次移动。", "",
              "## 分开验证直接选择与路由提示", ""]
    t = summary["direct_only_control"]
    lines += [f"旧依赖搜索的 {arms['dependency']['costs']['round_calls']:,} 个路由回合中，{t['old_top_tie_rounds']} 回合的最高显示概率并列，"
              f"其中 {t['guard_changed_rounds']} 回合的原生赢家并非当前步且与当前步并列。沿旧提示直接取原生赢家，重放由此改变的轨迹后，"
              f"最终预测改变 {sum(r['direct_pred'] != r['original_pred'] for r in t['affected_traces'])}/1,181。", "",
              "只看追查价值时允许信息丰富但自身无错的步骤胜出。不同策略选中的证据节点仅影响终点候选范围；终判仍以责任步骤为目标。上表的“实际走到”和“留在终点”分别度量允许回看整条路径与只允许终点两种候选池的标注覆盖上限。该覆盖差不能替代对扩大候选池的实测终判。", "",
              "## 严格口径的池外追回明细", ""]
    rescued = {}
    for arm in POLICIES:
        kept = [r for r in rows if r["arms"][arm]["labels"]["strict"]["rescued"]]
        rescued[arm] = {r["trace_id"] for r in kept}
        detail = "、".join(f"`{r['trace_id']}`（第 {int(r['arms'][arm]['pred'][1:])} 步，"
                          f"最近 {r['arms'][arm]['pred_min_graph_hops']} 跳，实际最快 "
                          f"{r['arms'][arm]['pred_min_actual_moves']} 次移动）" for r in kept)
        lines += [f"- {NAMES[arm]}共 {len(kept)} 条" + (f"，包括 {detail}。" if detail else "。")]
    for arm in ARMS:
        gained = "、".join(f"`{t}`" for t in sorted(rescued[arm] - rescued["dependency"]))
        lost = "、".join(f"`{t}`" for t in sorted(rescued["dependency"] - rescued[arm]))
        note = f"新增追回 {gained}" if gained else "没有新增追回"
        lines += [f"- {NAMES[arm]}相对旧策略{note}。" + (f"失去原先追回的 {lost}。" if lost else "原先追回的轨迹均保留。")]
    lines += ["", "这些轨迹参与过冻结检查点的微调。一次观察到的改判差异只能用于描述这批训练轨迹。", "",
              "[逐条配对](../results/kev_investigation_walk_20261128/evaluation/paired_traces.jsonl) · "
              "[汇总与核验](../results/kev_investigation_walk_20261128/evaluation/summary.json) · "
              "[共同起点的选择差异](../results/kev_investigation_walk_20261128/evaluation/seed_comparison.json) · "
              "[冻结路由提示与终判](../scripts/kev_investigation_policy.py)", ""]
    REPORT.write_text("\n".join(lines), encoding="utf-8")


def main():
    input_path = PUBLIC / "public_inputs.jsonl"
    label_path = PUBLIC / "evaluation/train_labels.jsonl"
    old_path = OLDER / "native/results.jsonl"
    new_path = OUT / "native/results.jsonl"
    cases, labels, old, new = map(index_rows, (input_path, label_path, old_path, new_path))
    require(cases.keys() == labels.keys() == old.keys() == new.keys() and len(cases) == 1181, "Incomplete or unexpected cohort")
    identity = confirm_inputs(input_path, label_path, old_path)
    revision = identity["model_revision"]
    archive = db_rows(OLDER / "native/decisions.sqlite3")
    fresh = db_rows(OUT / "native/decisions.sqlite3")
    confirm_native_sources(fresh, archive, identity)
    config = read_json(ROOT / "data/splits/p3_formal_v1_freeze.json")["prompt_config"]
    enc = Encoder(ROOT / config["tokenizer_json"])
    verified, prompt_costs = set(), {}
    all_keys = {arm: set() for arm in POLICIES}
    ties = dict(old_top_tie_rounds=0, guard_changed_rounds=0, affected_traces=[])
    rows = [inspect_trajectory(cases[tid], labels[tid], {"dependency": old[tid], **dict.fromkeys(ARMS, new[tid])},
                               archive, fresh, revision, enc, all_keys, verified, prompt_costs, ties)
            for tid in sorted(cases)]
    unique = set.union(*(all_keys[arm] for arm in ARMS))
    require(unique == fresh.keys(), "Missing or unused new decisions")
    arms, paired = summarize(rows, all_keys, archive, fresh)
    m = arms["dependency"]["labels"]["strict"]
    require((m["correct"],m["baseline"],m["rescued"],m["hurt"],m["examined"],m["reached"]) ==
            (1029,1028,2,16,42,4), "Original strict score did not replay")
    sources = {path.name: sha256_file(path) for path in [input_path, label_path]}
    sources.update(old_walk=sha256_file(old_path), new_walk=sha256_file(new_path))
    summary = dict(total=len(rows), arms=arms, paired=paired, direct_only_control=ties,
                   unique_new_run_requests=len(unique), unique_new_run_origins=dict(Counter(fresh[k]["origin"] for k in unique)),
                   verified_model_revision=revision, input_sha256=sources)
    evaluation = OUT / "evaluation"
    write_jsonl(evaluation / "paired_traces.jsonl", rows)
    write_json(evaluation / "summary.json", summary)
    write_report(summary, rows)
    print(json.dumps({a: arms[a]["labels"]["strict"] for a in POLICIES}))


if __name__ == "__main__":
    main()
