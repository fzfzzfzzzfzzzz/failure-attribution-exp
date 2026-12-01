"""Audit release metadata paths without printing or forwarding metadata values."""
import argparse
from collections import Counter
import json
from pathlib import Path
from p3f_common import ROOT
from fa_exp.data.ingest import decode
from fa_exp.io import read_jsonl, write_json, sha256_file


def run(output):
    raw = ROOT/'data/raw/whowhen_pro/data/text.jsonl'
    canonical = ROOT/'data/processed/traces.jsonl'
    keys, kinds = Counter(), Counter()
    raw_rows = 0
    suspicious_fields = {'ledger', 'progress_ledger', 'task_ledger', 'is_injected', 'injected', 'phase', 'mode', 'original_content', 'original_output'}
    def walk(obj, path):
        if isinstance(obj, dict):
            for k, v in obj.items():
                if k in suspicious_fields or 'ledger' in k.lower():
                    keys[path+'/'+k] += 1
                if k == 'kind' and isinstance(v, str):
                    kinds[v] += 1
                walk(v, path+'/'+k)
        elif isinstance(obj, list):
            for item in obj:
                walk(item, path+'/*')
    for row in read_jsonl(raw):
        raw_rows += 1
        # No task.answer, ground_truth or extras values are inspected.
        walk(decode(row['trajectory']), 'trajectory')
    markers = ('"progress_ledger"', '"task_ledger"', '"is_injected"', '"original_output"', '"original_content"')
    seen = Counter()
    found = []
    n = 0
    for row in read_jsonl(canonical):
        if row['dataset'] != 'who_when_pro':
            continue
        n += 1
        for step in row['steps']:
            for marker in markers:
                if marker in step['content']:
                    seen[marker] += 1
                    found.append(dict(trace_id=row['trace_id'], step_id=step['step_id'], marker=marker))
    output.mkdir(parents=True, exist_ok=False)
    report = dict(raw_rows=raw_rows, canonical_pro_rows=n, metadata_key_paths=dict(keys), trajectory_kinds=dict(kinds),
                  canonical_marker_counts=dict(seen), marker_locations=found, source_sha256=sha256_file(__file__),
                  input_sha256=dict(raw=sha256_file(raw), canonical=sha256_file(canonical)),
                  scope='Metadata-key structural audit and exact marker scan, not a proof against every possible natural-language leak. No metadata values, benchmark reference answers or attribution labels are emitted or used as inference inputs.')
    write_json(output/'audit.json', report)
    print(json.dumps({k: v for k, v in report.items() if k not in ('input_sha256', 'marker_locations')}, indent=2))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path, required=True)
    run(p.parse_args().output)
