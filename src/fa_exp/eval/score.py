import collections
import csv
from pathlib import Path
import random
from ..io import read_json, read_jsonl, write_json, write_jsonl


def score_pair(pred, label):
    valid=pred.get("valid_output",False)
    norm=lambda x:str(x).strip().casefold()
    agent=valid and norm(pred.get("pred_agent_id")) in {norm(a) for a in label["gold_agent_ids"]}
    step=valid and pred.get("pred_step_id") in label["gold_step_ids"]
    return dict(agent_correct=bool(agent),step_correct=bool(step),joint_correct=bool(agent and step))


def summary(rows):
    n=len(rows)
    result=dict(n=n,valid=sum(r.get("valid_output",False) for r in rows),
                invalid_or_failed=sum(not r.get("valid_output",False) for r in rows))
    for axis in ("agent","step","joint"):
        result[f"{axis}_accuracy"]=sum(r[f"{axis}_correct"] for r in rows)/n if n else None
    latencies=sorted(r["latency_ms"] for r in rows if r.get("valid_output") and r.get("latency_ms") is not None)
    result["latency_ms"]={"p50":latencies[len(latencies)//2] if latencies else None,"p95":latencies[min(len(latencies)-1,int(.95*len(latencies)))] if latencies else None,"sum_all_attempts":sum(r.get("latency_ms") or 0 for r in rows)}
    vram=[r["peak_vram_mb"] for r in rows if r.get("peak_vram_mb") is not None]
    result["peak_vram_mb"]=max(vram) if vram else None
    result["accuracy_scope"]="all scheduled traces; missing predictions and invalid outputs count as misses"
    return result


def bootstrap(rows,seed=42,samples=2000):
    rng=random.Random(seed)
    result={}
    if not rows:return result
    for axis in ("agent","step","joint"):
        vals=[int(r[f"{axis}_correct"]) for r in rows]
        means=sorted(sum(rng.choices(vals,k=len(vals)))/len(vals) for _ in range(samples))
        result[axis]=dict(low=means[int(.025*samples)],high=means[int(.975*samples)],samples=samples,seed=seed)
    return result


def report(root,result_dir):
    root=Path(root);out=Path(result_dir)
    manifest=read_json(out/"run_manifest.json")
    if manifest["identity"].get("dry_run"):raise ValueError("input audits cannot be scored as model experiments")
    if not (out/"predictions.jsonl").exists():raise ValueError("no actual prediction file; experiment has not run")
    preds=list(read_jsonl(out/"predictions.jsonl"))
    if not preds:raise ValueError("no predictions; experiment has not run")
    assert len({p["trace_id"] for p in preds})==len(preds),"duplicate predictions"
    expected=manifest["identity"]["trace_ids"]
    assert set(p["trace_id"] for p in preds)<=set(expected)
    by_pred={p["trace_id"]:p for p in preds}
    labels={r["trace_id"]:r for r in read_jsonl(root/"data/private_labels/labels.jsonl")}
    traces={r["trace_id"]:r for r in read_jsonl(root/"data/processed/traces.jsonl") if r["trace_id"] in set(expected)}
    scored=[]
    for trace_id in expected:
        pred=by_pred.get(trace_id,dict(trace_id=trace_id,valid_output=False,error="not_run",latency_ms=None))
        label=labels[trace_id]
        scored.append(dict(**pred,**score_pair(pred,label),subset=traces[trace_id]["subset"],
                           gold_agent_ids=label["gold_agent_ids"],gold_step_ids=label["gold_step_ids"]))
    groups={k:summary([r for r in scored if r["subset"]==k]) for k in sorted({r["subset"] for r in scored})}
    metrics=dict(status="completed" if len(preds)==len(expected) else "partial",total=len(expected),attempted=len(preds),
                 not_run=len(expected)-len(preds),overall=summary(scored),by_subset=groups,ci95=bootstrap(scored),
                 subset_macro={f"{a}_accuracy":sum(g[f"{a}_accuracy"] for g in groups.values())/len(groups) for a in ("agent","step","joint")})
    write_jsonl(out/"scored_predictions.jsonl",scored)
    write_json(out/"metrics.json",metrics)
    fields=["trace_id","subset","pred_agent_id","pred_step_id","gold_agent_ids","gold_step_ids","agent_correct","step_correct","joint_correct","error"]
    with (out/"cases_top_errors.csv").open("w",encoding="utf-8-sig",newline="") as f:
        w=csv.DictWriter(f,fieldnames=fields,extrasaction="ignore");w.writeheader()
        w.writerows([r for r in scored if not r["joint_correct"]])
    with (out/"runtime.csv").open("w",encoding="utf-8",newline="") as f:
        fields=["trace_id","valid_output","latency_ms","input_tokens","full_input_tokens","peak_vram_mb","truncated","length_bucket","request_count","error"]
        w=csv.DictWriter(f,fieldnames=fields,extrasaction="ignore");w.writeheader();w.writerows(scored)
    lines=["# P1 actual Zero-shot results", "",f"Status: **{metrics['status']}**. Scheduled {len(expected)}, attempted {len(preds)}, not run {metrics['not_run']}. No fine-tuning.","",
           "|Subset|N|Agent Accuracy|Step Accuracy|Joint Accuracy|", "|---|---:|---:|---:|---:|"]
    for name,g in [("all",metrics["overall"]),*groups.items()]:
        lines.append(f"|{name}|{g['n']}|{g['agent_accuracy']:.4%}|{g['step_accuracy']:.4%}|{g['joint_accuracy']:.4%}|")
    lines += ["", "Missing/invalid predictions remain in denominators. Agent is derived from the selected step; original benchmark agent/step label conflicts are not repaired.","",
              "Timing covers request construction, serialization, network and model; server model-only timing and CUDA-synchronized peak allocation appear in each response. CPU runs have null VRAM.","",
              "Candidate-order supplements must be reported separately. Published EMFA figures are literature references, not same-machine reproductions."]
    for title,ok in [("Success cases",True),("Failure cases",False)]:
        lines += ["",f"## {title}",""]
        cases=[r for r in scored if r["joint_correct"]==ok][:5]
        if not cases: lines.append("No actual cases available in this category.")
        for r in cases:
            t=traces[r["trace_id"]]
            ids={s["step_id"]:s for s in t["steps"]}
            lines += [f"### {r['trace_id']}","",f"Task: {t['task_query'][:300]}","",
                      f"Predicted: {r.get('pred_agent_id')} / {r.get('pred_step_id')}; gold: {r['gold_agent_ids']} / {r['gold_step_ids']}.",""]
            selected=[s for s in ids.values() if s["step_id"]==r.get("pred_step_id") or s["step_id"] in r["gold_step_ids"] or s is t["steps"][-1]]
            for s in selected:lines += [f"- {s['step_id']} ({s['agent_id']}): {s['content'][:500].replace(chr(10),' ')}"]
            lines += ["", "The excerpts show the selected step, labelled location and terminal observation. Any causal interpretation requires manual review; the non-generative model supplies probabilities, not an explanation."]
    (out/"report.md").write_text("\n".join(lines)+"\n",encoding="utf-8")
    return metrics
