"""Prepare, token-audit and score an explicit classification wrapper control."""
import argparse
import json
from pathlib import Path
from p3f_common import ROOT
from fa_exp.io import read_json, write_json, write_jsonl, sha256_file
from p5_fixed_requests import validate
from p5_context_pilot import sealed_run
from p5_qwen_classifier_prompt import qwen_prompt


def prepare(output):
    paths = {'words': ROOT/'results/p5_qwen_diagnostic_v1/inputs/qwen_plan.json',
             'codes': ROOT/'results/p5_label_encoding_v1/inputs/qwen_plan.json'}
    cases = []
    for variant, path in paths.items():
        parent = read_json(path)
        validate(parent)
        for case in parent['cases']:
            if case['kind'] != 'origin' or '__' in case['parent_id']:
                continue
            cases.append({**case, 'trace_id': case['parent_id']+'__'+variant, 'variant': variant})
    plan = {**parent, 'cases': cases, 'records': [], 'source': {**parent['source'], **{
        name: sha256_file(ROOT/'scripts'/name) for name in (
            Path(__file__).name, 'p5_qwen_classifier_prompt.py',
            'p5_qwen_classifier_run.py', 'serve_qwen_classifier_control.py')}},
        'parent_plans': {k: sha256_file(v) for k,v in paths.items()},
        'purpose': 'Explicit classifier system wrapper only; same 12 states in two label encodings.'}
    output.mkdir(parents=True, exist_ok=False)
    write_json(output/'plan.json', plan)
    print(json.dumps(dict(calls=len(cases), sha256=sha256_file(output/'plan.json'))))


def audit(path, output):
    from transformers import AutoTokenizer
    plan = read_json(path)
    validate(plan)
    manifest_path = ROOT/'models/qwen_p2_manifest.json'
    if sha256_file(manifest_path) != plan['qwen_manifest_sha256']:
        raise ValueError('manifest differs')
    tokenizer = AutoTokenizer.from_pretrained(ROOT/read_json(manifest_path)['path'], local_files_only=True)
    for case in plan['cases']:
        _, ids = qwen_prompt(case['request'], tokenizer, budget=4096)
        case['input_tokens'] = len(ids)
    plan['draft_plan_sha256'] = sha256_file(path)
    output.mkdir(parents=True, exist_ok=False)
    write_json(output/'plan.json', plan)
    print(json.dumps(dict(calls=len(plan['cases']), max_tokens=max(c['input_tokens'] for c in plan['cases']),
                          sha256=sha256_file(output/'plan.json'))))


def score(path, run, output):
    plan=read_json(path); validate(plan); status, rows=sealed_run(run)
    if status['plan_sha256'] != sha256_file(path) or list(rows) != [c['trace_id'] for c in plan['cases']]:
        raise ValueError('sealed output mismatch')
    labels = read_json(ROOT/'results/p5_origin_diagnostic_v1/inputs/synthetic_labels.json')
    scored=[]
    for case in plan['cases']:
        row=rows[case['trace_id']]
        choice=row['response']['answers']['decisive_step']['choice']
        chosen=case.get('label_decode', {}).get(choice, choice)
        scored.append(dict(trace_id=case['trace_id'], variant=case['variant'],
                           choice=chosen, gold=labels[case['parent_id']],
                           correct=chosen==labels[case['parent_id']], latency_ms=row['latency_ms']))
    metrics={v:dict(n=sum(r['variant']==v for r in scored),
                    correct=sum(r['correct'] for r in scored if r['variant']==v),
                    unique_outputs=sorted({r['choice'] for r in scored if r['variant']==v}))
             for v in ('words','codes')}
    output.mkdir(parents=True, exist_ok=False)
    write_json(output/'metrics.json', metrics); write_jsonl(output/'scored.jsonl', scored)
    print(json.dumps(metrics, indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('phase', choices=('prepare','audit','score'))
    p.add_argument('--plan', type=Path); p.add_argument('--output', type=Path, required=True)
    p.add_argument('--run', type=Path); a=p.parse_args()
    if a.phase=='prepare': prepare(a.output)
    elif a.phase=='audit': audit(a.plan, a.output)
    else: score(a.plan, a.run, a.output)
