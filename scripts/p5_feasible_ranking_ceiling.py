"""Label-aware OFFLINE ceiling audit, never an inference or model input artifact."""
import argparse
from collections import Counter
import json
from pathlib import Path
from p3f_common import ROOT
from fa_exp.io import read_jsonl,write_json,write_jsonl,sha256_file


def reason(label,choice,roots):
    if choice==label:return 'already_correct'
    if label=='unclear':return 'uncertainty_target_not_selected'
    if label not in roots:return 'true_source_excluded_by_accepted_facts'
    if 'no_failure' in roots:return 'possible_success_requires_abstention'
    return 'rankable_inside_fixed_feasible_set'


def audit(output):
    parents={
        'i113':ROOT/'results/p5_visibility_query_control_v1/comparison/scored.jsonl',
        'i120':ROOT/'results/p5_exact_field_binding_v1/comparison/scored.jsonl'}
    allrows=[];reports={}
    for name,path in parents.items():
        rows=[]
        for r in read_jsonl(path):
            result=r['result'] if name=='i113' else r['methods']['exact_binding_then_native']
            why=reason(r['label'],result['choice'],result['roots'])
            rows.append(dict(group=r['group'],trace_id=r['trace_id'],label=r['label'],choice=result['choice'],
                roots=result['roots'],category=why,queried_facts=result['queries']))
        reports[name]=dict(n=len(rows),correct=sum(r['choice']==r['label'] for r in rows),
            ceiling_with_same_hard_facts_and_abstention=sum(r['category'] in ('already_correct','rankable_inside_fixed_feasible_set') for r in rows),
            categories=dict(Counter(r['category'] for r in rows)),
            group_counts={g:dict(n=sum(r['group']==g for r in rows),correct=sum(r['group']==g and r['choice']==r['label'] for r in rows)) for g in ('old','fresh','confirm')})
        allrows.extend(dict(stage=name,**r) for r in rows)
    output.mkdir(parents=True,exist_ok=False)
    write_jsonl(output/'case_audit.jsonl',allrows)
    report=dict(source_sha256=sha256_file(__file__),parents={p.relative_to(ROOT).as_posix():sha256_file(p) for p in parents.values()},
        stages=reports,labels_read=True,label_use='Offline diagnostic bound only; never deploy this label-aware oracle or upload it with inference inputs.',
        new_model_calls=0,changed_predictions=0,heldout_allowed=False,
        scope='Counts a ranking ceiling conditioned on the already accepted facts and fixed possible-success abstention rule. It does not bound algorithms that obtain different evidence, revise wrong facts, change the model class or relax abstention. These are authored observed mechanisms, not benchmark accuracy.')
    write_json(output/'audit.json',report);print(json.dumps(report,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True)
    audit(p.parse_args().output)
