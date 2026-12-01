"""Independent reconstruction and raw-logit audit of the Who&When menu perturbations."""
import argparse
from collections import Counter, defaultdict
from itertools import permutations
from pathlib import Path
import hashlib
import json
import math

from kev_liu_tree_who_audit import ARCHIVE, INSTRUCTION, OUT as OLD, file_hash, index, records, verify_freeze


OUT = OLD.parent / "who_dev_menu_robustness"
MODELS = ("native", "tree", "amit")


def make_request(state, names, texts):
    return dict(model="kev-4b", state=state, questions={"decisive_step":dict(
        type="choice", instructions=INSTRUCTION, criteria={i:texts[i] for i in names})})


def request_id(body):
    compact = json.dumps(body, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(compact.encode()).hexdigest()


def verify_protocol():
    targets, policies, old_menus, _ = verify_freeze()
    public = index(records(ARCHIVE/"public_inputs.jsonl"), "trace_id")
    expected, roles, menus = {}, defaultdict(set), {}
    archived = set()
    for policy in policies:
        tid, names = policy["trace_id"], tuple(policy["candidates"])
        if len(names) < 2:
            continue
        trace = public[tid]
        state = "Task:\n" + trace["task_query"] + "\n\nFailed execution, in chronological order:\n" + "\n\n".join(
            f"{s['step_id']} | Agent {s['agent_id'] or 'environment'} | {s['kind']}\n{s['content']}" for s in trace["steps"])
        original = make_request(state, names, trace["criteria"])
        key = request_id(original)
        if policy["request_key"] is not None:
            assert policy["request_key"] == key
            archived.add(key)
        roles[key].add(policy["arm"])
        if key in menus:
            assert menus[key] == (tid, names)
            continue
        menus[key] = tid, names
        expected[key] = (original, names)
    assert set(old_menus) == archived and len(menus) == 271
    operations = {}
    for key, (tid, names) in menus.items():
        body, _ = expected[key]
        texts = body["questions"]["decisive_step"]["criteria"]
        variants = [("original", names, None)]
        variants += [("permutation", order, None) for order in permutations(names) if order != names]
        variants += [("deletion", tuple(x for x in names if x != removed), removed)
                     for removed in names if removed not in targets[tid][1]]
        for kind, order, removed in variants:
            variant = make_request(body["state"], order, texts)
            vid = request_id(variant)
            event = key, vid
            assert event not in operations
            operations[event] = kind, removed
            if vid in expected:
                assert expected[vid] == (variant, order)
            expected[vid] = variant, order
    assert (len(expected),len(operations)) == (1789,1881)
    published = index(records(OUT/"requests.jsonl"), "sample_id")
    assert set(expected) == set(published)
    for vid, (body,names) in expected.items():
        supplied = published[vid]
        assert supplied["state"] == body["state"] and supplied["instruction"] == INSTRUCTION
        assert supplied["question_id"] == "decisive_step"
        assert list(supplied["menu"].items()) == list(body["questions"]["decisive_step"]["criteria"].items())
        assert tuple(supplied["menu"]) == names
    events = records(OUT/"operations.jsonl")
    assert len(events) == len(operations)
    assert {(r["base_id"],r["request_id"]):(r["op"],r.get("drop")) for r in events} == operations
    supplied_menus = index(records(OUT/"menus.jsonl"), "base_id")
    assert set(supplied_menus) == set(menus)
    for key,r in supplied_menus.items():
        assert (r["trace_id"],tuple(r["labels"])) == menus[key]
        assert r["primary"] == ("end_full" in roles[key]) and r["archived"] == (key in archived)
    return targets, roles, published, menus, operations, archived


def check_output(raw, expected_labels):
    z = raw["logits"]
    assert list(z) == list(expected_labels) and all(math.isfinite(v) for v in z.values())
    best = {k for k,v in z.items() if v == max(z.values())}
    assert raw["choice"] in best
    if "probabilities" in raw:
        p = raw["probabilities"]
        positive = [math.exp(v - max(z.values())) for v in z.values()]
        assert list(p) == list(z)
        assert all(abs(p[name] - v/sum(positive)) < .000051 for name,v in zip(z,positive))
    return raw["choice"], best


def score_group(selected, field, targets, operations, menus, scores):
    result, trace_sets = defaultdict(Counter), defaultdict(lambda:defaultdict(set))
    shared = Counter()
    shared_traces = defaultdict(set)
    for key in selected:
        tid,names = menus[key]
        gold = targets[tid][field]
        begin = {m:scores[m][key] for m in MODELS}
        all_correct = all(ch in gold for ch, _ in begin.values())
        shared["initial"] += all_correct
        if all_correct:
            shared_traces["initial"].add(tid)
        for model,(first,top) in begin.items():
            c = result[model]
            c["initial"] += first in gold
            c["original_ties"] += len(top)>1
            if first in gold:
                trace_sets[model]["initial"].add(tid)
        for vid,op in operations[key]:
            if op == "original":
                continue
            if op == "deletion" and all_correct:
                shared["trials"] += 1
                shared_traces["trials"].add(tid)
                if len(names) >= 3:
                    shared["trials_3plus"] += 1
            for model,(first,top) in begin.items():
                ch,winners = scores[model][vid]
                c = result[model]
                if op == "permutation":
                    c["orders"] += 1
                    c["order_change"] += ch != first
                    c["order_winner_set_changed"] += top != winners
                    c["order_ties"] += len(winners)>1
                    if all_correct:
                        shared[model+"_orders"] += 1
                        shared[model+"_changed"] += first != ch
                        shared[model+"_order_harm"] += ch not in gold
                    if ch != first:
                        trace_sets[model]["order_change"].add(tid)
                    continue
                assert op == "deletion"
                c["deletions"] += 1
                if first not in gold:
                    continue
                c["eligible"] += 1
                trace_sets[model]["eligible"].add(tid)
                c["eligible_3plus"] += len(names)>=3
                if ch not in gold:
                    c["harm"] += 1
                    c["harm_3plus"] += len(names)>=3
                    trace_sets[model]["harm"].add(tid)
                    if all_correct:
                        shared[model+"_harm"] += 1
                        shared_traces[model+"_harm"].add(tid)
    for model in MODELS:
        for name in ("order_change","order_winner_set_changed","order_ties","eligible","harm","harm_3plus","eligible_3plus"):
            result[model].setdefault(name,0)
        for name in ("eligible","harm","order_change"):
            trace_sets[model].setdefault(name,set())
        shared.setdefault(model+"_harm",0)
        shared_traces.setdefault(model+"_harm",set())
    return dict(n_menus=len(selected), n_traces=len({menus[k][0] for k in selected}), metrics=result,
                n_traces_by_model={m:{k:len(v) for k,v in t.items()} for m,t in trace_sets.items()},
                common=shared, common_n_traces={k:len(v) for k,v in shared_traces.items()})


def compare_summary(report, summary):
    metric_pairs = {"initial":"initial_correct", "orders":"reorders", "order_change":"reorder_changes",
                    "order_ties":"tied_reorders","deletions":"deletions", "eligible":"eligible_deletions",
                    "harm":"harmful_deletions"}
    for ours,saved in (("all","all_frozen"),("primary","primary"),("archived","archived")):
        for left,right in (("strict","gold_steps"),("benchmark","benchmark_gold_steps")):
            independent = report[ours][left]
            reference = summary["scopes"][saved][right]
            assert independent["common"]["initial"] == reference["common_menus"]
            for m in MODELS:
                test = independent["metrics"][m]
                for k,v in metric_pairs.items():
                    assert test[k] == reference["models"][m][v], (ours,left,m,k)
                common = independent["common"]
                for k,v in (("trials","eligible_deletions"),(m+"_harm","harmful_deletions"),
                            (m+"_orders","reorders"),(m+"_changed","reorder_changes"),
                            (m+"_order_harm","order_correct_to_wrong")):
                    assert common[k] == reference["common"][m][v], (ours,left,m,k)
                traces = independent["n_traces_by_model"][m]
                for k,v in (("harm","traces_harmed"),("eligible","traces_with_eligible_deletion"),
                            ("order_change","traces_with_reorder_change")):
                    assert traces[k] == reference["models"][m][v]


def verify_outputs(protocol):
    targets, roles, published, menus, events, archived = protocol
    files = {m:OUT/("amit_predictions.jsonl" if m == "amit" else "kev_predictions.jsonl") for m in MODELS}
    scores = {}
    for m in MODELS:
        raw = index(records(files[m]), "sample_id")
        assert set(raw) == set(published)
        scores[m] = {}
        for vid,v in raw.items():
            labels = list(published[vid]["menu"])
            assert list(v["labels"]) == labels
            scores[m][vid] = check_output(v[m],labels)
        if m in ("native","tree"):
            matched = index(records(OLD/"predictions.jsonl"), "sample_id")
            assert set(matched) == archived
            for k in archived:
                assert raw[k]["tokens"] == matched[k]["tokens"]
                for field in ("choice", "logits", "probabilities"):
                    assert raw[k][m][field] == matched[k][m][field]
    operations = defaultdict(list)
    for (base,variant), (op,_) in events.items():
        operations[base].append((variant,op))
    groups = {"all":list(menus), "archived":list(archived), "primary":[k for k in menus if "end_full" in roles[k]]}
    report = {}
    for group, subset in groups.items():
        report[group] = {name:score_group(subset, i, targets, operations, menus, scores)
                         for i,name in enumerate(("strict","benchmark"))}
    report["raw_sha256"] = {m:file_hash(f) for m,f in files.items()}
    summary = OUT/"summary.json"
    if summary.exists():
        compare_summary(report, json.loads(summary.read_text(encoding="utf8")))
        report["verified_summary_sha256"] = file_hash(summary)
    (OUT/"independent_audit.json").write_text(json.dumps(report,ensure_ascii=False,indent=2)+"\n",encoding="utf8")
    print(json.dumps(report["primary"],ensure_ascii=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", action="store_true")
    args = parser.parse_args()
    protocol = verify_protocol()
    print("Verified 140 trajectories, 271 menus, 1881 base-to-variant operations and 1789 distinct requests.")
    if args.results:
        verify_outputs(protocol)
