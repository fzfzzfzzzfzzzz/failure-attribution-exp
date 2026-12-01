"""Pre-output public-task applicability audit; no model or benchmark labels."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
from p3f_common import ROOT
from fa_exp.io import read_json, write_json, write_jsonl, sha256_file


def run(output):
    plan_path=ROOT/'results/p5_schema_extraction_pilot_v1/unaudited_inputs/plan.json'
    checklist_path=ROOT/'research/fixtures/p5_schema_task_checklist_v1.json'
    plan=read_json(plan_path); checklist=read_json(checklist_path)
    tasks={c['trace_id']:c for c in plan['cases']}
    if set(c['trace_id'] for c in checklist['train'])!={k for k,c in tasks.items() if c['population']=='train'}:
        raise ValueError('training applicability population differs')
    rows=[]
    for c in checklist['train']:
        task=tasks[c['trace_id']]['task']; anchors=[]
        if hashlib.sha256(task.encode()).hexdigest()!=tasks[c['trace_id']]['task_sha256']:
            raise ValueError('public task changed')
        for quote in c['anchors']:
            if quote not in task:raise ValueError('nonverbatim checklist anchor: '+quote)
            start=task.index(quote)
            anchors.append(dict(quote=quote,span=[start,start+len(quote)]))
        rows.append(dict(**{k:v for k,v in c.items() if k!='anchors'},anchors=anchors,
            task_sha256=tasks[c['trace_id']]['task_sha256'],uses=tasks[c['trace_id']]['uses'],
            explicit_excerpt_marker='[excerpt]' in task))
    report=dict(source_sha256=sha256_file(__file__),plan_sha256=sha256_file(plan_path),
        checklist_sha256=sha256_file(checklist_path),training_tasks=len(rows),
        task_kinds=dict(Counter(c['kind'] for c in rows)),
        public_task_with_explicit_excerpt=sum(c['explicit_excerpt_marker'] for c in rows),
        new_model_calls=0,attribution_labels_or_reference_answers_read=False,
        changed_predictions=0,heldout_allowed=False,scope=checklist['scope'],
        implication='These task strings provide query restrictions and some formal constraints, not complete known desired output values. A grounded schema can check scope drift but cannot by itself verify an unknown factual answer, hidden attachment computation or clipped program rule. Core anchor coverage is not evidence that a violation is causally decisive.')
    output.mkdir(parents=True,exist_ok=False)
    write_jsonl(output/'public_checklist.jsonl',rows);write_json(output/'audit.json',report)
    print(json.dumps(report,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True)
    run(p.parse_args().output)
