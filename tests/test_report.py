import copy
import csv
from fa_exp.io import write_json,write_jsonl,read_json
from fa_exp.eval.score import report


def test_offline_report_preserves_scheduled_denominator_and_writes_artifacts(tmp_path,trace):
    traces=[];labels=[]
    for name in ["success","timeout","missing"]:
        t=copy.deepcopy(trace);t["trace_id"]=name;traces.append(t)
        labels.append(dict(trace_id=name,gold_agent_ids=["Worker"],gold_step_ids=["s0002"]))
    write_jsonl(tmp_path/"data/processed/traces.jsonl",traces)
    write_jsonl(tmp_path/"data/private_labels/labels.jsonl",labels)
    out=tmp_path/"results";out.mkdir()
    write_json(out/"run_manifest.json",dict(identity=dict(dry_run=False,trace_ids=["success","timeout","missing"])))
    write_jsonl(out/"predictions.jsonl",[
        dict(trace_id="success",valid_output=True,pred_agent_id="Worker",pred_step_id="s0002",latency_ms=1),
        dict(trace_id="timeout",valid_output=False,error="timeout",latency_ms=180000)])
    metrics=report(tmp_path,out)
    assert metrics["status"]=="partial" and metrics["not_run"]==1
    assert metrics["overall"]["n"]==3 and metrics["overall"]["joint_accuracy"]==1/3
    assert len(list(csv.DictReader((out/"runtime.csv").open(encoding="utf-8"))))==3
    assert (out/"cases_top_errors.csv").is_file() and (out/"report.md").is_file()
