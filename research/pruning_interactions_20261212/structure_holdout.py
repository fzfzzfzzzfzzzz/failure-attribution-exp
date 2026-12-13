"""Check transport of one fixed readout using archived full-menu logits only.

These are retrospective checks on development archives, not a blind holdout.
Run with python -B structure_holdout.py. Only structure_* outputs are written.
"""
from collections import Counter, defaultdict
import csv
import hashlib
import json
import math
import re
import unicodedata

import replay as rp


def words(text):
    question = text.split("\n\nProvide a concise")[0]
    return re.findall(r"\w+", unicodedata.normalize("NFKC", question).casefold())


def shingles(query):
    return {tuple(query[i:i+5]) for i in range(max(1, len(query)-4))}


def probed_cases(audit, original):
    dev = rp.RES / "kev_unfinetuned_dev"
    archive = rp.RES / "who_dev_menu_robustness"
    inputs = json.loads(rp.read(dev / "public_manifest.json"))
    freeze = json.loads(rp.read(archive / "freeze_manifest.json"))
    output = json.loads(rp.read(archive / "kev_manifest.json"))

    def sealed(path, expected):
        rows = rp.records(path)
        assert rp.HASHES[path.relative_to(rp.RES).as_posix()] == expected
        return rows

    cases = {r["trace_id"]: r for r in sealed(dev / "public_inputs.jsonl", inputs["public_inputs_sha256"])}
    labels = {r["trace_id"]: r for r in sealed(dev / "evaluation/dev_labels.jsonl", inputs["labels_sha256"])}
    menus = sealed(archive / "menus.jsonl", freeze["menus_sha256"])
    reqs = {r["sample_id"]: r for r in sealed(archive / "requests.jsonl", freeze["requests_sha256"])}
    assert len(cases) == inputs["traces"] == freeze["dev_traces"]
    assert inputs["labels_sha256"] == freeze["labels_sha256"]
    assert freeze["requests_sha256"] == output["requests_sha256"]
    assert cases.keys() == labels.keys()
    # Check checkpoint and tree implementation across all shards, not numeric parity of runners.
    model = json.loads(rp.read(rp.SCALE / "kev4/setup.json"))["shards"]
    trees = json.loads(rp.read(rp.TREE / "summary.json"))["shards"]
    trees = [s for s in trees if s["identity"]["method"] == "kev"]
    assert trees and model and output["shards"]
    for h in output["shards"]:
        p = h["identity"]
        for shard in model:
            m = shard["identity"]
            assert (m["revision"], m["base_revision"]) == (p["revision"], p["base"])
            assert all(m["release_files"][k] == v for k, v in p["weights"].items())
        for shard in trees:
            t = shard["identity"]
            assert t["model"] == dict(base_revision=p["base"], revision=p["revision"], weights=p["weights"])
            assert t["code"]["kev_liu_tree.py"] == p["source"]["kev_liu_tree.py"]

    processed = rp.RES.parent / "data/processed"
    with (processed / "traces.jsonl").open(encoding="utf8") as fh:
        original_text = {r["trace_id"]: words(r["task_query"]) for r in map(json.loads, fh)
                         if r["dataset"] == "who_when"}
    assert set(original) <= original_text.keys()
    source = {i: shingles(s) for i, s in original_text.items()}
    instr, = {r["instruction"] for r in rp.who(rp.SCALE / "questions.jsonl").values()}
    aligned, exclude, matches = {}, set(), []
    for menu in menus:
        tid = menu["trace_id"]
        case, label = cases[tid], labels[tid]
        ids = menu["labels"]
        if ids != list(case["criteria"]):
            continue
        assert tid not in aligned and menu["primary"] and ids == label["eligible_steps"]
        assert label["group_id"] == case["group_id"]
        req = reqs[menu["base_id"]]
        raw = json.loads((processed / "p3_formal_v1/dev" / (tid + ".json")).read_bytes())
        assert hashlib.sha256(json.dumps(raw, ensure_ascii=False).encode()).hexdigest() == case["base_request_sha256"]
        question = raw["questions"][req["question_id"]]
        assert req["question_id"] == "decisive_step" and req["instruction"] == question["instructions"] == instr
        assert list(req["menu"].items()) == list(question["criteria"].items()) == list(case["criteria"].items())
        state = "Task:\n" + case["task_query"] + "\n\nFailed execution, in chronological order:\n" + "\n\n".join(
            f"{s['step_id']} | Agent {s['agent_id'] or 'environment'} | {s['kind']}\n{s['content']}"
            for s in case["steps"])
        assert req["state"] == raw["state"] == state
        aligned[tid] = menu["base_id"]
        query = words(case["task_query"])
        mask = shingles(query)
        score, closest = max((len(mask & s) / len(mask | s), i) for i, s in source.items())
        same = query == original_text[closest]
        if same or score >= .85:
            exclude.add(case["group_id"])
        matches.append(dict(qid=tid, group=case["group_id"], closest=closest, in_134=int(closest in original),
                            exact_normalized=int(same), five_word_jaccard=score))
    for row in matches:
        row["exclude_group"] = int(row["group"] in exclude)
    audit.update(pro_dev=len(cases), complete=len(aligned), original_queries=len(source),
                 complete_groups=len({cases[i]["group_id"] for i in aligned}), matched=matches,
                 screen="NFKC casefold words before 'Provide a concise' suffix. Exclude whole groups on equal words "
                        "or 5-word Jaccard >= .85 against any original Who&When question. Cannot rule out paraphrases.")
    pred = {r["sample_id"]: r for r in sealed(archive / "kev_predictions.jsonl", output["predictions_sha256"])}
    assert pred.keys() == reqs.keys()
    out = {}
    for tid, rid in aligned.items():
        case = cases[tid]
        if case["group_id"] in exclude:
            continue
        row = pred[rid]
        ids = tuple(case["criteria"])
        for key in ("native", "tree"):
            assert tuple(row[key]["logits"]) == ids == tuple(row["labels"])
            assert rp.winner(row[key]["logits"], ids) == row[key]["choice"]
        edges = {(e["source"], e["target"]): e["evidence"] for e in case["dependency_edges"]
                 if e["source"] in ids and e["target"] in ids and e["source"] != e["target"]}
        out[tid] = dict(ids=ids, group=case["group_id"], framework=case["framework"], benchmark=case["benchmark"],
                        gold=labels[tid]["benchmark_gold_steps"], tree=row["tree"]["logits"],
                        native=row["native"]["logits"], edges=edges, arms={})
    audit.update(included=len(out), groups=len({c["group"] for c in out.values()}),
                 frameworks=Counter(c["framework"] for c in out.values()),
                 menu_sizes=Counter(len(c["ids"]) for c in out.values()),
                 benchmark_gold_sizes=Counter(len(c["gold"]) for c in out.values()),
                 gold_vs_strict_different=sum(set(c["gold"]) != set(labels[q]["gold_steps"]) for q,c in out.items()))
    return out


def freeze(c):
    ids, b, z = c["ids"], c["tree"], c["native"]
    ns = rp.neighbors(c, False)
    degree = {i: len(ns[i]) for i in ids}
    sizes = Counter(degree.values())
    pairs = Counter((degree[i], degree[j]) for i in ids for j in ns[i])
    def probability(i, j):
        d, e = degree[i], degree[j]
        return pairs[d,e] / (sizes[d]*(sizes[e]-int(d == e)))
    all_pairs, direct, expected = {}, {}, {}
    for i in ids:
        m = {j: math.tanh(z[i]-z[j]) for j in ids if j != i}
        all_pairs[i] = b[i]+math.fsum(v/len(m) for v in m.values())
        direct[i] = b[i]+math.fsum(m[j]/degree[i] for j in m if j in ns[i])
        expected[i] = b[i]+math.fsum(probability(i,j)*m[j]/degree[i] for j in m if degree[i])
    if len(ids) <= 3:
        assert direct == expected
    return dict(tree_cached=b, native_cached=z, native_all=all_pairs, native_direct=direct,
                native_degree_expectation=expected, chronological_first={i:-p for p,i in enumerate(ids)},
                chronological_last={i:p for p,i in enumerate(ids)}), degree


def evaluate(cases, cohort, details, contrasts):
    rows = defaultdict(list)
    for q, c in cases.items():
        ids, gold = c["ids"], set(c["gold"])
        scores, degree = freeze(c)
        assert gold
        menus = {"full": ids, **{a:c["arms"][a][0] for a in rp.ARMS if a in c["arms"]}}
        for arm, keep in menus.items():
            chosen = {rule:rp.winner(z, keep) for rule, z in scores.items()}
            d = chosen["native_direct"]
            gold_pos = [ids.index(i)+1 for i in ids if i in gold]
            assert len(gold_pos) == len(gold) == 1
            pos = "first" if 1 in gold_pos else "last" if len(ids) in gold_pos else "middle"
            place = ("absent" if not gold.intersection(keep) else "only" if len(keep) == 1 else
                     "first" if keep[0] in gold else "last" if keep[-1] in gold else "middle")
            row = dict(cohort=cohort, qid=q, group=c["group"], selector=arm, framework=c["framework"],
                       benchmark=c["benchmark"], eligible=len(ids), edges=sum(degree.values())//2,
                       kept=" ".join(keep), covered=int(bool(gold.intersection(keep))), gold=" ".join(sorted(gold)),
                       gold_pos=pos, gold_indices=" ".join(map(str, gold_pos)), gold_kept_position=place,
                       direct_index=ids.index(d)+1, direct_kept_index=keep.index(d)+1,
                       degree_direct=degree[d], **chosen)
            details.append(row)
            rows[arm].append((row, gold))
    for arm, data in rows.items():
        for rule in scores:
            if rule == "native_direct":
                continue
            delta, changed = [], []
            for r, gold in data:
                diff = int(r["native_direct"] in gold)-int(r[rule] in gold)
                delta.append((r["group"], diff*100))
                if diff:
                    changed.append((r, diff))
            avg, low, high = rp.interval(delta)
            summary = dict(cohort=cohort, selector=arm, against=rule, n=len(data),
                           groups=len({r["group"] for r,_ in data}), covered=sum(r["covered"] for r,_ in data),
                           direct=sum(r["native_direct"] in g for r,g in data), reference=sum(r[rule] in g for r,g in data),
                           switched=sum(r["native_direct"] != r[rule] for r,_ in data),
                           delta_pp=avg, cluster_low=low, cluster_high=high)
            for key, sign in (("gain", 1), ("loss", -1)):
                sub = [r for r,x in changed if x == sign]
                summary[key] = len(sub)
                summary[key+"_groups"] = len({r["group"] for r in sub})
                for loc in ("first", "middle", "last"):
                    summary[key+"_"+loc] = sum(r["gold_pos"] == loc for r in sub)
                summary[key+"_first_kept_gold"] = sum(r["chronological_first"] in r["gold"].split() for r in sub)
            contrasts.append(summary)


def strata(rows):
    buckets = defaultdict(list)
    for r in rows:
        for feature in ["framework", "gold_pos", "gold_kept_position"]:
            buckets[r["cohort"],r["selector"],feature,r[feature]].append(r)
    for (cohort, selector, feature, label), sub in buckets.items():
        for rule in ["tree_cached", "native_degree_expectation", "chronological_first", "chronological_last"]:
            yield dict(cohort=cohort, selector=selector, feature=feature, value=label, against=rule,
                       n=len(sub), covered=sum(r["covered"] for r in sub), groups=len({r["group"] for r in sub}),
                       direct=sum(r["native_direct"] == r["gold"] for r in sub),
                       reference=sum(r[rule] == r["gold"] for r in sub),
                       gain=sum(r["native_direct"] == r["gold"] != r[rule] for r in sub),
                       loss=sum(r["native_direct"] != r["gold"] == r[rule] for r in sub))


def main():
    base = rp.load()
    audit = dict(limitations="Retrospective, non-blind. Same checkpoint, different runners. All scores are frozen "
                 "before applying eligibility; no model or fresh shortlist call. Cluster intervals are descriptive. "
                 "On <=3 options every simple undirected graph is fixed by its labeled degrees.")
    pro = probed_cases(audit, base)
    cache = rp.scores(rp.SCALE / "kev4/predictions.jsonl")
    for q, c in base.items():
        c.update(native=cache[q, c["ids"]], gold=[c["gold"]], framework=q[3:-5], benchmark="Who&When")
    details, contrasts = [], []
    evaluate(pro, "pro_dev_complete", details, contrasts)
    evaluate(base, "original", details, contrasts)
    with (rp.OUT / "controls.csv").open(encoding="utf-8-sig") as f:
        expected = {(r["selector"], r["rule"]): int(r["correct"]) for r in csv.DictReader(f)}
    for r in contrasts:
        if r["cohort"] == "original":
            assert r["direct"] == expected[r["selector"], "native_direct"]
            if r["against"] != "chronological_last":
                assert r["reference"] == expected[r["selector"], r["against"]]
    rp.table("structure_cases.csv", details)
    rp.table("structure_contrasts.csv", contrasts)
    rp.table("structure_strata.csv", list(strata(details)))
    rp.dump("structure_audit.json", {**audit,"input_hashes":rp.HASHES})


if __name__ == "__main__":
    main()
