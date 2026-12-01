"""Rebuild the historical native flips from source trajectories and check their FP32 replays."""
import argparse
from collections import Counter
import json

from who_menu_robustness_audit import OUT as HISTORY, check_output, file_hash, index, records, verify_protocol


OUT = HISTORY.parent / "who_dev_native_precision"


def identified_events():
    labels, arms, published, menus, operations, _ = verify_protocol()
    bf = index(records(HISTORY / "kev_predictions.jsonl"), "sample_id")
    assert file_hash(HISTORY / "kev_predictions.jsonl") == "7eb9191f6b9856e9c0255c1c0352059c252d7a083afb0365653f615e72c16f60"
    selected = []
    for (a,b),(op,removed) in operations.items():
        if op == "original" or "end_full" not in arms[a]:
            continue
        trace_id = menus[a][0]
        left = check_output(bf[a]["native"], published[a]["menu"])[0]
        right = check_output(bf[b]["native"], published[b]["menu"])[0]
        gold = labels[trace_id][0]
        selected_fields = [] if op == "permutation" else [name for name,allowed in zip(
            ("gold_steps","benchmark_gold_steps"),labels[trace_id],strict=True) if left in allowed and right not in allowed]
        if (op == "permutation" and left != right) or selected_fields:
            selected.append(dict(trace_id=trace_id, op=op, base=a, variant=b, removed=removed,
                                 strict_gold=sorted(gold),step_gold=sorted(labels[trace_id][1]), selected_fields=selected_fields, bf16=(left,right)))
    assert Counter(e["op"] for e in selected) == {"permutation":330,"deletion":12}
    assert sum("gold_steps" in e["selected_fields"] for e in selected) == sum("benchmark_gold_steps" in e["selected_fields"] for e in selected) == 11
    selected_ids = {e[k] for e in selected for k in ("base","variant")}
    assert len(selected_ids) == 426
    return published, bf, selected, selected_ids


def gap(logits):
    sorted_scores = sorted(logits.values(), reverse=True)
    assert len(sorted_scores) >= 2
    return sorted_scores[0]-sorted_scores[1]


def verify(use_results):
    published,bf,selected,ids = identified_events()
    sent = index(records(OUT/"requests.jsonl"), "sample_id")
    assert ids == set(sent)
    pairs = {(p["base_id"],p["request_id"]):p for p in records(OUT/"pairs.jsonl")}
    assert set(pairs)=={(e["base"],e["variant"]) for e in selected}
    for e in selected:
        pair = pairs[e["base"],e["variant"]]
        assert (pair["original_bf16"],pair["variant_bf16"]) == e["bf16"]
        assert e["selected_fields"] == pair["selection_labels"] and e["trace_id"] == pair["trace_id"]
    for k,v in sent.items():
        orig = published[k]
        assert v["state"] == orig["state"] and v["instruction"] == orig["instruction"]
        assert v["question_id"] == orig["question_id"] and list(v["menu"].items()) == list(orig["menu"].items())
    print(f"Verified {len(selected)} unique eligible pairs across both label definitions and {len(ids)} matching requests.")
    if not use_results:
        return
    predictions = OUT/"predictions.jsonl"
    manifest = json.loads((OUT/"inference_manifest.json").read_text(encoding="utf8"))
    assert manifest["predictions_sha256"] == file_hash(predictions)
    assert manifest["requests_sha256"] == file_hash(OUT/"requests.jsonl")
    assert manifest["rows"] == len(ids)
    for shard in manifest["shards"]:
        assert shard["dtype"] == "float32" and shard["tf32_matmul"] is False and shard["tf32_cudnn"] is False
    assert len(manifest["checks"]) >= 3
    for check in manifest["checks"].values():
        assert check["fresh_native_equal"] and check["bf16_decision_probability_logits_exact"]
    fp = index(records(predictions), "sample_id")
    assert fp.keys() == sent.keys()
    ties = []
    for k,v in fp.items():
        assert tuple(v["labels"]) == tuple(sent[k]["menu"]) == tuple(bf[k]["labels"])
        assert v["tokens"] == bf[k]["tokens"] and v["state_tokens"] == bf[k]["state_tokens"]
        choice, top = check_output(v,v["labels"])
        if len(top)>1:
            ties.append(dict(request=k, choice=choice, top=sorted(top)))
    orders = []
    deletes = []
    for e in selected:
        a,b = e["base"],e["variant"]
        baseline,perturbed = fp[a]["choice"],fp[b]["choice"]
        rec = dict(**e, fp32=(baseline,perturbed), baseline_matches_bf16=(baseline==e["bf16"][0]),
                   baseline_top_gap=gap(fp[a]["logits"]), after_top_gap=gap(fp[b]["logits"]))
        if e["op"] == "permutation":
            rec.update(still_changes=baseline!=perturbed, exactly_repeats=(baseline,perturbed)==tuple(e["bf16"]))
            orders.append(rec)
        else:
            assert e["removed"] not in e["strict_gold"]
            rec.update(before_correct=baseline in e["strict_gold"],after_correct=perturbed in e["strict_gold"])
            deletes.append(rec)
    def counts(subset):
        return dict(pairs=len(subset),traces=len({e["trace_id"] for e in subset}))
    def deletion_summary(field, labels_field):
        sub = [v for v in deletes if field in v["selected_fields"]]
        def box(left,right):
            return [v for v in sub if (v["fp32"][0] in v[labels_field]) == left and (v["fp32"][1] in v[labels_field]) == right]
        return dict(all=counts(sub),original_wrong=counts([v for v in sub if v["fp32"][0] not in v[labels_field]]),
                    wrong_to_correct=counts(box(False,True)), wrong_to_wrong=counts(box(False,False)),
                    correct_to_wrong=counts(box(True,False)), correct_to_correct=counts(box(True,True)))
    summary = {
        "prediction_sha256":file_hash(predictions),
        "historical_prediction_sha256":file_hash(HISTORY/"kev_predictions.jsonl"),
        "verified_requests":len(fp),
        "top_ties":ties,
        "permutations":{
            "all":counts(orders),
            "still_changes":counts([v for v in orders if v["still_changes"]]),
            "same_directed_labels":counts([v for v in orders if v["exactly_repeats"]]),
            "fp32_original_differs":counts([v for v in orders if not v["baseline_matches_bf16"]]),
            "different_baseline_still_changes":counts([v for v in orders if not v["baseline_matches_bf16"] and v["still_changes"]]),
            "same_baseline_other_new_winner":counts([v for v in orders if v["baseline_matches_bf16"] and v["still_changes"] and not v["exactly_repeats"]]),
            "different_original_and_variant_same_winner":counts([v for v in orders if not v["baseline_matches_bf16"] and not v["still_changes"]]),
            "no_change":counts([v for v in orders if not v["still_changes"]]),
            "minimum_fp32_top_two_gap":min(min(e["baseline_top_gap"],e["after_top_gap"]) for e in orders)
        },
        "deletions":{"strict":deletion_summary("gold_steps","strict_gold"),
                     "benchmark":deletion_summary("benchmark_gold_steps","step_gold"),"cases":deletes}
    }
    (OUT/"independent_audit.json").write_text(json.dumps(summary,ensure_ascii=False,indent=2)+"\n",encoding="utf8")
    print(json.dumps({k:v for k,v in summary.items() if k!="deletions"},ensure_ascii=False))
    print(json.dumps({k:v for k,v in summary["deletions"].items() if k!="cases"},ensure_ascii=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", action="store_true")
    verify(parser.parse_args().results)
