"""Prepare label-blind single-query checks and audit finished model outputs."""
import argparse
import hashlib
import json
from pathlib import Path
import runpy
import statistics

from system_one_lm_baselines import lines, parse_answer, render, sha


ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / "results/system_one_recovery_20261202"
LM = RUN / "lm"
KNOWN = ROOT / "results/kev4b_reasoning_ablation_20261202/illustrative_case/inputs.jsonl"


def write_new(path, raw):
    if path.exists():
        if path.read_bytes() != raw:
            raise ValueError(f"Refusing to replace {path}")
        return
    with path.open("xb") as f:
        f.write(raw)


def prepare():
    LM.mkdir(parents=True, exist_ok=True)
    panel = lines(RUN / "panel.jsonl")
    by_task = {}
    for r in panel:
        if r["split"] != "dev":
            continue
        key = hashlib.sha256(("single-query-latency-v1|" + r["dataset"] + "|" + r["qid"]).encode()).hexdigest()
        if r["dataset"] not in by_task or key < by_task[r["dataset"]][0]:
            by_task[r["dataset"]] = (key, r)
    assert len(by_task) == 4
    stream = "".join(json.dumps(by_task[k][1], ensure_ascii=False) + "\n" for k in sorted(by_task))
    write_new(LM / "single_dev.jsonl", stream.encode())
    write_new(LM / "inputs.jsonl", KNOWN.read_bytes())
    write_new(LM / "weights.json", (KNOWN.parent / "weights.json").read_bytes())


def verify():
    panel = lines(RUN / "panel.jsonl")
    old_run = ROOT / "results/kev4b_backbone_arithmetic_20261202/base_extended.json"
    historical = json.loads(old_run.read_bytes())["cases"][0]
    checks = {"panel_sha256":sha(RUN/"panel.jsonl"),"files":{}, "methods":{}, "known":{}, "single_query":[]}
    results = {}
    for name, input_path, methods in [
        ("base", RUN/"panel.jsonl", {"E1","E2","E2-CoT"}),
        ("adapted", RUN/"panel.jsonl", {"E3","E4"}),
        ("known", KNOWN, {"E1","E2","E2-CoT"}),
        ("single_1", LM/"single_dev.jsonl", {"E1","E2","E2-CoT"}),
        ("single_2", LM/"single_dev.jsonl", {"E1","E2","E2-CoT"}),
    ]:
        path = LM / (name + ".jsonl")
        meta_path = path.with_suffix(".meta.json")
        items = {(r["dataset"],r["qid"]):r for r in lines(input_path)}
        meta = json.loads(meta_path.read_bytes())
        assert meta["script_sha256"] == sha(ROOT/"scripts/system_one_lm_baselines.py")
        assert meta["panel_sha256"] == sha(input_path)
        trace = lines(path)
        assert len(trace) == len(items) * len(methods)
        observed = set()
        for r in trace:
            key = (r["dataset"],r["qid"])
            item = items[key]
            assert r["method"] in methods and (key,r["method"]) not in observed
            observed.add((key,r["method"]))
            assert r["prompt"] == render(item, r["method"] == "E2-CoT")
            assert r["prompt_sha256"] == hashlib.sha256(r["prompt"].encode()).hexdigest()
            assert r["order"] == [c["id"] for c in item["candidates"]]
            assert r["prediction"] is None or r["prediction"] in r["order"]
            assert r["seconds"] > 0 and r["forwards"] >= 1
            if r["output_tokens"]:
                assert len(r["completion_ids"]) == r["output_tokens"] == r["forwards"]
                assert parse_answer(r["completion"], item) == (r["prediction"], r["extraction"])
            else:
                assert r["prediction"] == max(r["logits"], key=r["logits"].get)
                assert abs(sum(r["probabilities"].values()) - 1) < 1e-5 and 0 < r["candidate_mass"] <= 1
            results[name, r["method"], key] = r
        checks["files"][name] = {"sha256":sha(path), "meta_sha256":sha(meta_path), "rows":len(trace)}
        if name in ("base", "adapted"):
            for method in sorted(methods):
                subset = [r for r in trace if r["method"] == method]
                checks["methods"][method] = dict(rows=len(subset),invalid=sum(r["prediction"] is None for r in subset),
                    capped=sum(r.get("ended_with_eos") is False for r in subset), output_tokens=sum(r["output_tokens"] for r in subset),
                    total_batch_seconds=sum(r["seconds"] for r in subset))
    known_key = ("AQuA-RAT", lines(KNOWN)[0]["qid"])
    first = results["known","E1",known_key]
    gen = results["known","E2",known_key]
    checks["known"] = dict(qid=known_key[1],same_prompt=gen["prompt"] == historical["prompt"],
        same_output_ids=gen["completion_ids"] == historical["completion_ids"],new_prediction=gen["prediction"],
        next_letter=first["prediction"], probabilities=first["probabilities"],
        max_probability_delta=max(abs(first["probabilities"][c] - historical["within_menu_probs"][c]) for c in first["order"]))
    for item in lines(LM/"single_dev.jsonl"):
        key = item["dataset"], item["qid"]
        for method in ("E1","E2","E2-CoT"):
            reps = [results[name,method,key] for name in ("single_1","single_2")]
            main = results["base",method,key]
            checks["single_query"].append(dict(dataset=key[0],qid=key[1],method=method,
                latency_seconds=[r["seconds"] for r in reps], mean_seconds=statistics.mean(r["seconds"] for r in reps),
                single_predictions=[r["prediction"] for r in reps], batch_prediction=main["prediction"],
                single_output_ids_equal=reps[0].get("completion_ids")==reps[1].get("completion_ids"),
                same_as_main_output_ids=reps[0].get("completion_ids")==main.get("completion_ids"),
                main_batch_size=main["batch_size"]))
    write_new(LM/"verification.json", (json.dumps(checks,indent=2,ensure_ascii=False)+"\n").encode())


def sensitivity():
    """Keep only blind consistency and extraction comparisons here. Scoring is downstream."""
    archive = ROOT / "results/kev4b_reasoning_ablation_20261202/protocol.py"
    legacy = runpy.run_path(str(archive))["parse_letter"]
    panel = {(r["dataset"], r["qid"]):r for r in lines(RUN/"panel.jsonl")}
    primary = lines(LM/"base.jsonl") + lines(LM/"adapted.jsonl")
    direct = {(r["dataset"],r["qid"]):r for r in primary if r["method"] == "E2"}
    longer = []
    for i in range(4):
        part = LM/f"long_{i}.jsonl"
        meta = json.loads(part.with_suffix(".meta.json").read_bytes())
        assert meta["script_sha256"] == sha(ROOT/"scripts/system_one_lm_long.py")
        assert meta["baseline_sha256"] == sha(ROOT/"scripts/system_one_lm_baselines.py")
        assert meta["panel_sha256"] == sha(RUN/"panel.jsonl")
        assert meta["shard"] == i and meta["shards"] == 4
        longer.extend(lines(part))
    assert len(longer) == len(panel) == len({(r["dataset"],r["qid"]) for r in longer})
    longer.sort(key=lambda r:(r["batch_id"], list(panel).index((r["dataset"],r["qid"]))))
    for r in longer:
        key = (r["dataset"], r["qid"])
        baseline = direct[key]
        assert r["prompt_sha256"] == baseline["prompt_sha256"]
        assert r["order"] == baseline["order"]
        assert r["batch_size"] == baseline["batch_size"] and r["padded_input_width"] == baseline["padded_input_width"]
        assert r["max_new_tokens"] == 1536 and r["input_tokens"] == baseline["input_tokens"]
        assert r["output_tokens"] == len(r["completion_ids"])
        assert (r["prediction"],r["extraction"]) == parse_answer(r["completion"],panel[key])
        r["matches_640_prefix"] = r["completion_ids"][:baseline["output_tokens"]] == baseline["completion_ids"]
    def dump_jsonl(rows):
        return "".join(json.dumps(r,ensure_ascii=False,allow_nan=False)+"\n" for r in rows).encode()
    write_new(LM/"long.jsonl",dump_jsonl(longer))
    rows=[]
    for r in primary + longer:
        if not r["output_tokens"]:
            continue
        if not set(r["letter_to_id"]) <= set("ABCDE"):
            raise ValueError("Archived parser only supports A-E")
        parsed = legacy(r["completion"])
        rows.append(dict(dataset=r["dataset"],qid=r["qid"],split=r["split"],primary_method=r["method"],
                         method=r["method"]+"-archived-extract",original_prediction=r["prediction"],
                         prediction=r["letter_to_id"].get(parsed),archived_letter=parsed,
                         prompt_sha256=r["prompt_sha256"],seconds=r["seconds"],output_tokens=r["output_tokens"],
                         forwards=r["forwards"],input_tokens=r["input_tokens"]))
    write_new(LM/"parser_sensitivity.jsonl", dump_jsonl(rows))
    report = dict(archived_extractor_sha256=sha(archive),long_output_sha256=sha(LM/"long.jsonl"),
                  primary_output_sha256=sha(LM/"base.jsonl"),primary_adapter_sha256=sha(LM/"adapted.jsonl"),
                  parser_outputs_sha256=sha(LM/"parser_sensitivity.jsonl"),
                  long_matching_prefix=sum(r["matches_640_prefix"] for r in longer),n=len(longer),splits={})
    for split in ("dev","evaluation"):
        stats={}
        for method in ("E2","E2-CoT","E4","E2-long"):
            original = [r for r in primary+longer if r["method"]==method and r["split"]==split]
            secondary = [r for r in rows if r["primary_method"]==method and r["split"]==split]
            stats[method]=dict(n=len(original),
                ended_with_eos=sum(r["ended_with_eos"] for r in original),
                reached_budget=sum(not r["ended_with_eos"] for r in original),
                invalid=sum(r["prediction"] is None for r in original),
                invalid_and_unclosed_think=sum(r["prediction"] is None and "<think>" in r["completion"]
                                              and "</think>" not in r["completion"] for r in original),
                invalid_archived=sum(r["prediction"] is None for r in secondary),
                changed_extraction=sum(r["prediction"]!=r["original_prediction"] for r in secondary))
        report["splits"][split]=stats
    write_new(LM/"sensitivity_audit.json",(json.dumps(report,indent=2,ensure_ascii=False)+"\n").encode())


def confirmation():
    from transformers import AutoTokenizer
    from system_one_lm_baselines import BASE
    c = RUN/"confirmation_lm"
    panel_file = RUN/"confirmation.jsonl"
    panel = {(r["dataset"],r["qid"]):r for r in lines(panel_file)}
    assert len(panel)==96 and sha(panel_file)=="866ed92a47ab0e123dcecde4e0411cb65d2d288c611a75ddc09f45b1e3b6783c"
    tok_path=ROOT/".cache/huggingface/hub/models--Qwen--Qwen3.5-4B-Base/snapshots"/BASE/"tokenizer.json"
    assert sha(tok_path)==json.loads((LM/"weights.json").read_bytes())[BASE]["tokenizer.json"]
    tok=AutoTokenizer.from_pretrained(tok_path.parent,local_files_only=True)
    joined={}
    audits=[]
    for i in range(6):
        file=c/f"part_{i}.jsonl"
        scores=file.with_suffix(".scored.jsonl")
        audit=json.loads(scores.with_suffix(".json").read_bytes())
        meta=json.loads(file.with_suffix(".meta.json").read_bytes())
        assert meta["shard"]==i and meta["shards"]==6 and meta["panel_sha256"]==sha(panel_file)
        assert meta["script_sha256"]==sha(ROOT/"scripts/system_one_lm_long.py")
        assert meta["baseline_sha256"]==sha(ROOT/"scripts/system_one_lm_baselines.py")
        assert audit["full_sha256"]==sha(file) and audit["scored_sha256"]==sha(scores)
        assert audit["script_sha256"]==sha(ROOT/"scripts/system_one_lm_confirmation.py")
        full=lines(file)
        assert len(full)==audit["n"]
        for r in full+lines(scores):
            key=(r["dataset"],r["qid"])
            assert key in panel and r["prompt_sha256"]==hashlib.sha256(render(panel[key]).encode()).hexdigest()
            assert r["order"]==[o["id"] for o in panel[key]["candidates"]]
            assert (key,r["method"]) not in joined
            joined[key,r["method"]]=r
        audits.append(audit)
    assert len(joined)==3*len(panel)
    for key,item in panel.items():
        score,short,longer=(joined[key,m] for m in ("E1","E2","E2-long"))
        assert score["prediction"]==max(score["logits"],key=score["logits"].get)
        assert abs(sum(score["probabilities"].values())-1)<1e-5
        assert short["completion_ids"]==longer["completion_ids"][:640]
        assert short["seconds"] is None and longer["seconds"]>0 and score["seconds"]>0
        for r in (short,longer):
            assert r["completion"]==tok.decode(r["completion_ids"],skip_special_tokens=True)
            assert r["output_tokens"]==len(r["completion_ids"])
            assert (r["prediction"],r["extraction"])==parse_answer(r["completion"],item)
    ordered=[joined[key,m] for key in panel for m in ("E1","E2","E2-long")]
    blob="".join(json.dumps(r,ensure_ascii=False,allow_nan=False)+"\n" for r in ordered).encode()
    write_new(c/"predictions.jsonl",blob)
    audit=dict(independent_items=len(panel),records=len(ordered),panel_sha256=sha(panel_file),
               output_sha256=sha(c/"predictions.jsonl"),tokenizer_sha256=sha(tok_path),shards=audits,
               nested_prefixes_verified=len(panel),local_decode_verified=2*len(panel))
    write_new(c/"verification.json",(json.dumps(audit,indent=2)+"\n").encode())


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=["prepare","verify","sensitivity","confirmation"])
    {"prepare":prepare, "verify":verify, "sensitivity":sensitivity,
     "confirmation":confirmation}[p.parse_args().action]()
