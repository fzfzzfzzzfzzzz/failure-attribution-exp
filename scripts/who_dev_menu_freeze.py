"""Freeze full permutations and one-at-a-time unannotated deletions for Who&When."""
import itertools
import json
from collections import Counter
from pathlib import Path

from kev_liu_tree_who_freeze import SRC, OUT as PREVIOUS, rows, save, sha, final_request, complete_state, request_key


OUT = PREVIOUS.parent / "who_dev_menu_robustness"


def main():
    old = json.loads((PREVIOUS/"freeze_manifest.json").read_text(encoding="utf-8"))
    assert sha(PREVIOUS/"policies.jsonl") == old["policies_sha256"]
    assert sha(PREVIOUS/"frozen_menus.jsonl") == old["menus_sha256"]
    assert sha(SRC/"public_inputs.jsonl") == old["public_sha256"]
    assert sha(SRC/"evaluation/dev_labels.jsonl") == old["labels_sha256"]
    public = {r["trace_id"]:r for r in rows(SRC/"public_inputs.jsonl")}
    gold = {r["trace_id"]:r for r in rows(SRC/"evaluation/dev_labels.jsonl")}
    history = {r["sample_id"]:r for r in rows(PREVIOUS/"frozen_menus.jsonl")}
    inputs, menus, operations = {}, {}, []

    def register(case, state, labels):
        req = final_request(case, state, labels)
        key = request_key(req)
        q = req["questions"]["decisive_step"]
        if key not in inputs:
            inputs[key] = dict(sample_id=key, state=state, instruction=q["instructions"], question_id="decisive_step", menu=q["criteria"])
        return key

    for p in rows(PREVIOUS/"policies.jsonl"):
        labels = p["candidates"]
        if len(labels) <= 1:
            continue
        tid = p["trace_id"]
        case = public[tid]
        state = complete_state(case)
        base = register(case, state, labels)
        if p["request_key"] is not None:
            assert p["request_key"] == base
        if base not in menus:
            if base in history:
                assert inputs[base]["state"] == history[base]["state"] and inputs[base]["instruction"] == history[base]["instruction"]
                assert list(inputs[base]["menu"].items()) == list(history[base]["menu"].items())
            menus[base] = dict(base_id=base, trace_id=tid, labels=labels, primary=False, archived=base in history, arms=[])
            operations.append(dict(base_id=base, request_id=base, op="original"))
            for order in itertools.permutations(labels):
                if list(order) != labels:
                    key = register(case, state, order)
                    operations.append(dict(base_id=base, request_id=key, op="permutation"))
            annotated = set(gold[tid]["benchmark_gold_steps"])
            for drop in labels:
                if drop not in annotated:
                    kept = [k for k in labels if k != drop]
                    key = register(case, state, kept)
                    operations.append(dict(base_id=base, request_id=key, op="deletion", drop=drop))
        assert menus[base]["trace_id"] == tid and p["arm"] not in menus[base]["arms"]
        menus[base]["arms"].append(p["arm"])
        if p["arm"] == "end_full":
            menus[base]["primary"] = True
    assert set(history) <= set(menus)
    primary = [r for r in menus.values() if r["primary"]]
    assert len(primary) == 140 and {r["trace_id"] for r in primary} == set(public) == set(gold)
    assert len({(r["base_id"],r["request_id"]) for r in operations}) == len(operations)
    assert set(inputs) == {r["request_id"] for r in operations}
    OUT.mkdir(exist_ok=True, parents=True)
    save(OUT/"requests.jsonl", inputs.values())
    save(OUT/"menus.jsonl", menus.values())
    save(OUT/"operations.jsonl", operations)
    manifest = dict(dev_traces=140, task_groups=66, previous_menus_sha256=old["menus_sha256"],
                    previous_policies_sha256=old["policies_sha256"], labels_sha256=old["labels_sha256"],
                    requests_sha256=sha(OUT/"requests.jsonl"), menus_sha256=sha(OUT/"menus.jsonl"),
                    operations_sha256=sha(OUT/"operations.jsonl"), unique_requests=len(inputs),
                    deletion_rule="Remove one step absent from all original benchmark_gold_steps. Keep surviving step IDs and bytes in order.",
                    permutation_rule="Enumerate every nonidentity permutation of each frozen candidate menu.",
                    primary_rule="One end_full candidate set per trace, including no-move traces.",
                    scopes={})
    for name, ids in (("primary", {r["base_id"] for r in primary}), ("archived",set(history)), ("all_frozen",set(menus))):
        selected = [menus[k] for k in ids]
        manifest["scopes"][name] = dict(menus=len(ids), traces=len({r["trace_id"] for r in selected}),
                sizes=dict(Counter(len(r["labels"]) for r in selected)),
                operations=dict(Counter(op["op"] for op in operations if op["base_id"] in ids)))
    (OUT/"freeze_manifest.json").write_text(json.dumps(manifest,indent=2)+"\n", encoding="utf-8")
    print(json.dumps(manifest))


if __name__ == "__main__":
    main()
