"""Fix only the pending I115 report's duplicate trace_id merge, preserving its protocol."""
import argparse
import json
from pathlib import Path
from p3f_common import ROOT
from fa_exp.io import read_json,write_json,write_jsonl,sha256_file
from p5_context_pilot import sealed_run
from p5_schema_extraction_pilot import sources


def merge_case(case,raw):
    if case['trace_id']!=raw['trace_id']:raise ValueError('case/prediction identity differs')
    return {**raw,**{k:case[k] for k in ('trace_id','population','task','uses','task_sha256')}}


def summarize(root,output):
    f=read_json(root/'freeze.json');plan=read_json(root/'inputs/plan.json')
    if f['source']!=sources():raise ValueError('frozen source changed')
    for p,h in f['parents'].items():
        if sha256_file(ROOT/p)!=h:raise ValueError('public parent changed')
    if plan['unaudited_plan_sha256']!=f['unaudited_plan_sha256']:raise ValueError('CPU audit parent differs')
    status,raw=sealed_run(root/'run')
    if status['plan_sha256']!=sha256_file(root/'inputs/plan.json') or list(raw)!=[c['trace_id'] for c in plan['cases']]:
        raise ValueError('complete extraction run required')
    rows=[merge_case(c,raw[c['trace_id']]) for c in plan['cases']];report={}
    for group in ('mechanism','train'):
        rr=[r for r in rows if r['population']==group]
        report[group]=dict(n=len(rr),finished=sum(r['response']['finished'] for r in rr),
            json_valid=sum(r['response']['parsed']['json_valid'] for r in rr),
            with_accepted_schema=sum(bool(r['response']['parsed']['accepted']) for r in rr),
            accepted_items=sum(len(r['response']['parsed']['accepted']) for r in rr),
            rejected_items=sum(len(r['response']['parsed']['rejected']) for r in rr),
            mean_generation_ms=sum(r['latency_ms'] for r in rr)/len(rr),
            mean_generated_tokens=sum(r['response']['usage']['generated_tokens'] for r in rr)/len(rr))
    result=dict(populations=report,actual_model_calls=len(rows),warmup_calls_excluded=1,
        peak_allocated_mib=max(r['response']['measurement']['peak_vram_mb'] for r in rows),
        prediction_sha256=status['prediction_sha256'],private_labels_read=False,heldout_allowed=False,
        summarizer_sha256=sha256_file(__file__),
        reporting_fix='Original summarizer passed trace_id explicitly and again through **raw. Merge the same identity once. Prompt, generation, parsing, cohort and aggregation formulas unchanged; original frozen script retained.',
        interpretation='A nonempty exact-quote schema is not necessarily the correct or complete property abstraction. No attribution score or automatic promotion is implied. Inspect omitted/core versus boilerplate fields before downstream inference.')
    output.mkdir(parents=True,exist_ok=False);write_jsonl(output/'schemas.jsonl',rows);write_json(output/'metrics.json',result)
    print(json.dumps(result,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();summarize(a.root,a.output)
