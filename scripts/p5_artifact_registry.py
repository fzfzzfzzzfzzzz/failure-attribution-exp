"""Inventory immutable predictions and plans without inferring unrun experiments."""
import argparse
from collections import defaultdict
from datetime import datetime, timezone
import json
from pathlib import Path
from p3f_common import ROOT
from fa_exp.io import read_json, read_jsonl, write_json, sha256_file


def run(output):
    plans=defaultdict(list)
    for directory in sorted((ROOT/'results').glob('p5*')):
        for path in directory.rglob('*plan.json'):
            plans[sha256_file(path)].append(path)
    runs=[]
    for directory in sorted((ROOT/'results').glob('p5*')):
        for path in sorted(directory.rglob('status.json')):
            status=read_json(path);done=status.get('status') in ('completed_model_calls','completed_program_execution')
            predictions=path.parent/('observations.jsonl' if status.get('status')=='completed_program_execution' else 'predictions.jsonl')
            h=sha256_file(predictions) if predictions.exists() else None
            expected_predictions=status.get('prediction_sha256')
            per_arm={}
            if isinstance(expected_predictions,dict):
                for arm,target in expected_predictions.items():
                    file=path.parent/f'{arm}_predictions.jsonl'
                    actual=sha256_file(file) if file.exists() else None
                    per_arm[arm]=dict(file=file.relative_to(ROOT).as_posix(),actual=actual,expected=target,valid=actual==target)
            matched=plans.get(status.get('plan_sha256'),[])
            source_issues=[]
            if matched:
                p=read_json(matched[0])
                for name,expected in p.get('source',{}).items():
                    code=ROOT/'scripts'/name
                    if not code.exists() or sha256_file(code)!=expected:source_issues.append(name)
            records=list(read_jsonl(predictions)) if predictions.exists() else []
            runs.append(dict(run=path.parent.relative_to(ROOT).as_posix(),status=status.get('status'),
                complete=done,sealed_predictions=done and (all(r['valid'] for r in per_arm.values()) if per_arm else h==expected_predictions),
                prediction_sha256=h,plan_sha256=status.get('plan_sha256'),
                per_arm_predictions=per_arm,
                matching_plans=[p.relative_to(ROOT).as_posix() for p in matched],
                current_source_mismatches=source_issues,
                raw_prediction_records=len(records),
                raw_record_schema='composite' if any('review_calls' in r for r in records) else 'single',
                own_live_children=status.get('own_live_children'),error=status.get('error')))
    offline=[]
    for relative in (
        'p5_verified_gate_v1/development/metrics.json',
        'p5_affine_handoff_v1/audit_r2/audit.json',
        'p5_witness_flow_v1/development/metrics.json',
        'p5_witness_flow_v2/development/metrics.json',
        'p5_witness_flow_v2/heldout_transfer/metrics.json'):
        path=ROOT/'results'/relative
        if path.exists():offline.append(dict(file=path.relative_to(ROOT).as_posix(),sha256=sha256_file(path),
            scope='Offline deterministic computation; do not infer additional model calls from these metrics.'))
    report=dict(utc=datetime.now(timezone.utc).isoformat(),runs=runs,offline_artifacts=offline,
        completed_runs=sum(r['complete'] for r in runs),failed_runs=sum(not r['complete'] for r in runs),
        prediction_seal_failures=[r['run'] for r in runs if r['complete'] and not r['sealed_predictions']],
        missing_plan_for_completed_run=[r['run'] for r in runs if r['complete'] and not r['matching_plans']],
        cleanup_issues=[r['run'] for r in runs if r['own_live_children']],
        source_sha256=sha256_file(__file__),
        scope='Local snapshot of reported statuses and actual artifact hashes, not proof of future remote process state. Composite record counts are not model call counts.')
    if output.exists():raise FileExistsError(output)
    write_json(output,report)
    print(json.dumps({k:v for k,v in report.items() if k not in ('runs','offline_artifacts')},indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True);a=p.parse_args();run(a.output)
