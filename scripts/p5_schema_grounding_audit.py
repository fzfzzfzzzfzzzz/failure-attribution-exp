"""Audit nested quotation bindings without changing frozen schema outputs."""
import argparse
import json
from pathlib import Path
from p3f_common import ROOT
from fa_exp.io import read_json,read_jsonl,write_json,write_jsonl,sha256_file


def occurrences(text,quote):
    if not isinstance(quote,str) or not quote:raise ValueError('nonempty literal quote required')
    result=[];at=0
    while True:
        start=text.find(quote,at)
        if start<0:return result
        result.append([start,start+len(quote)]);at=start+1


def bindings(task,item):
    req=item['requirement_quote'];field=item['field_quote'];value=item['required_value_quote']
    local_fields=occurrences(req,field);local_values=occurrences(req,value)
    if not local_fields or not local_values:raise ValueError('field/value is outside requirement quote')
    result=[]
    for start,end in occurrences(task,req):
        result.append(dict(requirement_span=[start,end],field_spans=[[start+a,start+b] for a,b in local_fields],
            required_value_spans=[[start+a,start+b] for a,b in local_values]))
    if not result:raise ValueError('requirement quote absent from task')
    return result


def audit(root,output):
    # These are the frozen extraction outputs, not a replacement parser or a
    # second chance to alter what was generated.
    metrics=read_json(root/'comparison/metrics.json')
    if metrics['private_labels_read'] or metrics['actual_model_calls']!=40:raise ValueError('complete public-only extraction required')
    plan=read_json(root/'inputs/plan.json');tasks={c['trace_id']:c for c in plan['cases']}
    rows=list(read_jsonl(root/'comparison/schemas.jsonl'))
    if [r['trace_id'] for r in rows]!=[c['trace_id'] for c in plan['cases']]:raise ValueError('schema population changed')
    checklist={r['trace_id']:r for r in read_jsonl(ROOT/'results/p5_schema_task_applicability_v1/public_checklist.jsonl')}
    output_rows=[]
    for r in rows:
        task=r['task']
        if task!=tasks[r['trace_id']]['task']:raise ValueError('public task differs')
        quoted=[]
        for item in r['response']['parsed']['accepted']:
            nested=bindings(task,item);spans=item['task_spans'];a,b=spans['requirement_quote']
            original_nested=all(a<=spans[k][0] and spans[k][1]<=b for k in ('field_quote','required_value_quote'))
            quoted.append(dict(item=item,nested_bindings=nested,original_first_occurrence_spans_nested=original_nested,
                ambiguous_requirement_location=len(nested)>1,
                ambiguous_local_field=any(len(x['field_spans'])>1 for x in nested),
                ambiguous_local_value=any(len(x['required_value_spans'])>1 for x in nested)))
        anchors=[]
        for anchor in checklist.get(r['trace_id'],{}).get('anchors',[]):
            quote=anchor['quote']
            anchors.append(dict(**anchor,contained_in_any_requirement_envelope=any(quote in x['item']['requirement_quote'] for x in quoted),
                overlaps_any_selected_field_or_value=any(quote in x['item'][k] or x['item'][k] in quote for x in quoted for k in ('field_quote','required_value_quote'))))
        output_rows.append(dict(trace_id=r['trace_id'],population=r['population'],task_sha256=r['task_sha256'],quotations=quoted,
            public_task_kind=checklist.get(r['trace_id'],{}).get('kind'),diagnostic_anchors=anchors))
    flat=[q for r in output_rows for q in r['quotations']]
    report=dict(source_sha256=sha256_file(__file__),extraction_prediction_sha256=metrics['prediction_sha256'],
        accepted_items=len(flat),individually_valid_first_occurrences_outside_requirement=sum(not q['original_first_occurrence_spans_nested'] for q in flat),
        ambiguous_requirement_locations=sum(q['ambiguous_requirement_location'] for q in flat),
        ambiguous_local_fields=sum(q['ambiguous_local_field'] for q in flat),ambiguous_local_values=sum(q['ambiguous_local_value'] for q in flat),
        changed_model_outputs=0,changed_schema_acceptance=0,new_model_calls=0,private_labels_read=False,heldout_allowed=False,
        scope='The original parser records first global occurrences of each literal. They can be individually valid yet not nested when a phrase repeats. This audit preserves all original outputs and supplies every nested binding for later provenance checks; it does not pick one ambiguous meaning. Checklist overlap is a crude coverage proxy, never semantic accuracy or completeness.')
    output.mkdir(parents=True,exist_ok=False);write_jsonl(output/'bindings.jsonl',output_rows);write_json(output/'audit.json',report)
    print(json.dumps(report,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();audit(a.root,a.output)
