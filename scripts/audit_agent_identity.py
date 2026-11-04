"""Post-run public actor-identity audit. Never changes traces or inference output.

Magentic-One logs decorate the *sender* Orchestrator with `(thought)` or
`(-> receiver)`. The receiver is not a second possible actor for that step.
The frozen raw-role scores are retained beside this explicit offline correction.
"""
import csv
import re
import random
import collections
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"src"))
from fa_exp.io import read_json,read_jsonl,write_json,write_jsonl,sha256_file
from fa_exp.eval.score import score_pair,summary,bootstrap

RULE_VERSION="magentic-public-sender-v1"


def canonical_actor(label):
    text=str(label).strip()
    if re.fullmatch(r"Orchestrator\s+\((?:thought|->\s+[^)]+)\)",text,re.IGNORECASE):
        return "Orchestrator"
    return text


def bootstrap_shared_indices(rows,seed=42,samples=2000):
    result={}
    for axis in ['agent','step','joint']:
        rng=random.Random(seed)
        values=[int(r[axis+'_correct']) for r in rows]
        means=sorted(sum(rng.choices(values,k=len(values)))/len(values) for _ in range(samples))
        result[axis]=dict(low=means[int(.025*samples)],high=means[int(.975*samples)],samples=samples,seed=seed)
    return result


def main():
    status=read_json(ROOT/"results/p1_pipeline_status.json")
    if status.get("status")!="completed":raise RuntimeError("run has not completed")
    version=status["primary_version"]
    traces={t["trace_id"]:t for t in read_jsonl(ROOT/"data/processed/traces.jsonl")}
    labels={r["trace_id"]:r for r in read_jsonl(ROOT/"data/private_labels/labels.jsonl")}
    original_role_mismatches=[];canonical_mismatches=[];mapping=[]
    for t in traces.values():
        if t["dataset"]!="who_when":continue
        for s in t["steps"]:
            mapping.append(dict(trace_id=t["trace_id"],step_id=s["step_id"],raw_actor_label=s["agent_id"],canonical_agent_id=canonical_actor(s["agent_id"]) if s["agent_id"] else None,rule_version=RULE_VERSION))
        l=labels[t["trace_id"]];by={s["step_id"]:s for s in t["steps"]}
        if not any(by[s]["agent_id"] in l["gold_agent_ids"] for s in l["gold_step_ids"]):original_role_mismatches.append(t["trace_id"])
        if not any(canonical_actor(by[s]["agent_id"]).casefold() in {canonical_actor(a).casefold() for a in l["gold_agent_ids"]} for s in l["gold_step_ids"]):canonical_mismatches.append(t["trace_id"])
    write_jsonl(ROOT/"data/processed/step_actor_mapping.jsonl",mapping)
    orders=[]
    for order in [None,42,43]:
        out=ROOT/(f"results/p1_ww_locked_{version}"+(f"_order{order}" if order is not None else ""))
        source_hash=sha256_file(out/"predictions.jsonl")
        originals=list(read_jsonl(out/"predictions.jsonl"));derived=[];scored=[];legacy=[]
        for r in originals:
            actor=next(s["agent_id"] for s in traces[r["trace_id"]]["steps"] if s["step_id"]==r["pred_step_id"])
            assert actor==r["pred_agent_id"],"raw prediction actor was not derived from selected step"
            p={**r,"raw_actor_label":actor,"pred_agent_id":canonical_actor(actor),"agent_identity_rule":RULE_VERSION,
               "derived_offline":True,"inference_predictions_sha256":source_hash}
            derived.append(p)
            label=labels[r["trace_id"]]
            canon_label={**label,"gold_agent_ids":[canonical_actor(x) for x in label["gold_agent_ids"]]}
            scored.append({**p,**score_pair(p,canon_label),"subset":traces[r["trace_id"]]["subset"],
                "gold_agent_ids":canon_label["gold_agent_ids"],"gold_step_ids":label["gold_step_ids"]})
            legacy.append(any(str(a) in str(actor) for a in label["gold_agent_ids"]))
        assert sha256_file(out/"predictions.jsonl")==source_hash
        metrics=dict(status="completed_offline_identity_audit",scope="public sender normalization; no new inference, no edited trace/label, no prompt or checkpoint selection",rule_version=RULE_VERSION,
            total=184,attempted=184,overall=summary(scored),by_subset={s:summary([r for r in scored if r["subset"]==s]) for s in sorted({r["subset"] for r in scored})},
            ci95=bootstrap_shared_indices(scored),bootstrap_policy='same seed and trace resample indices for all axes',frozen_raw_role_metrics=read_json(out/"metrics.json")["overall"],
            upstream_substring_agent_accuracy=sum(legacy)/184,
            warning="The upstream scorer uses actual_agent in predicted_agent, which can also match the receiver in an Orchestrator routing label; that broader score is diagnostic only.")
        metrics['subset_macro']={axis+'_accuracy':sum(g[axis+'_accuracy'] for g in metrics['by_subset'].values())/len(metrics['by_subset']) for axis in ['agent','step','joint']}
        write_jsonl(out/"predictions_actor_ids.jsonl",derived)
        write_jsonl(out/"scored_predictions_actor_ids.jsonl",scored)
        write_json(out/"metrics_actor_ids.json",metrics)
        fields=["trace_id","subset","raw_actor_label","pred_agent_id","pred_step_id","gold_agent_ids","gold_step_ids","agent_correct","step_correct","joint_correct","error"]
        with (out/"cases_top_errors_actor_ids.csv").open("w",encoding="utf-8-sig",newline="") as f:
            writer=csv.DictWriter(f,fieldnames=fields,extrasaction="ignore");writer.writeheader();writer.writerows(r for r in scored if not r["joint_correct"])
        orders.append(dict(order_seed=order,**metrics["overall"]))
    result=dict(status="passed",rule_version=RULE_VERSION,posthoc_metric_correction=True,
        raw_role_mismatches=original_role_mismatches,canonical_actor_mismatches=canonical_mismatches,
        all_inference_predictions_preserved=True,test_data_modified=False,additional_model_requests=0,
        order_results=orders,rule="Only Orchestrator (thought) and Orchestrator (-> receiver) become sender Orchestrator; receiver names never become the actor.")
    result['who_canonical_agent_count_distribution']=dict(collections.Counter(len({canonical_actor(s['agent_id']) for s in t['steps'] if s['candidate'] and s['agent_id']}) for t in traces.values() if t['dataset']=='who_when'))
    write_json(ROOT/"results/p1_agent_identity_audit.json",result)
    print(result)


if __name__=="__main__":main()
