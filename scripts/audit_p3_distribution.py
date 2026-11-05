"""Public-only train/dev distribution audit; no labels or model required."""
import collections
from pathlib import Path
import statistics
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from fa_exp.io import read_jsonl,write_json


def describe(rows):
    def stats(key):
        vals=[r[key] for r in rows]
        return dict(min=min(vals),median=statistics.median(vals),mean=statistics.mean(vals),max=max(vals))
    return dict(n=len(rows),compressed_n=sum(r['truncated'] for r in rows),tokens=stats('input_tokens'),
        full_tokens=stats('full_input_tokens'),candidates=stats('candidate_count'))


def main():
    rows=list(read_jsonl(ROOT/'results/p3_pilot/input_audit.jsonl'));result={}
    for split in ['pilot_train','dev']:
        selected=[r for r in rows if r['split']==split]
        result[split]=dict(overall=describe(selected),by_framework={f:describe([r for r in selected if r['framework']==f]) for f in sorted({r['framework'] for r in selected})})
    write_json(ROOT/'reports/P3_PUBLIC_DISTRIBUTION.json',result)
    print(result)


if __name__=='__main__':main()
