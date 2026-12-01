"""Offline grammatical-frame diagnostic with frozen spans and model probabilities."""
import argparse
import json
from pathlib import Path
import re
import time
from p3f_common import ROOT
from fa_exp.io import read_json,read_jsonl,write_json,write_jsonl,sha256_file
from p5_context_pilot import sealed_run
from p5_fixed_requests import validate
from p5_identity_survival import accepted
from p5_operation_span_parser import aggregate
from p5_property_ownership_v2 import ownership_worlds,GATE
from p5_repair_prior_projection import select

PARENT=ROOT/'results/p5_span_ownership_v1'
PRIMARY='grammatical_frame_projection'
LEAVE=re.compile(r'\b(?:left|leave|leaves|leaving)\s+(?:(?!\b(?:and|but|while)\b|[;,.]).){1,100}?\b(?:excluded|included|unchanged|intact|absent|present)\b',re.I)
NEW=re.compile(r'\b(?:define[ds]?|defining|construct(?:ed|ing)?|built|build|wrote|write)\b.{0,35}\b(?:new|fresh)\b',re.I)
INDEPENDENT=re.compile(r'\b(?:rules|settings|policy|configuration)\b.{0,50}\bindependently\s+specified\b',re.I)
EXPLICIT_PRIOR=re.compile(r'\b(?:kept|retained|copied|reused|inherited)\b.{0,35}\b(?:preceding|previous|prior)\b|\b(?:preceding|previous|prior)\b.{0,35}\b(?:kept|retained|copied|reused|inherited)\b',re.I)


def frame_kind(span):
    text=span['text'];leave=LEAVE.search(text);new=NEW.search(text);independent=INDEPENDENT.search(text)
    annotations=[]
    if leave:annotations.append(dict(frame='leave_object_in_existing_state',start=leave.start(),end=leave.end(),text=leave[0],kind='inherit'))
    if new and independent and independent.start()>new.end():
        conflict=EXPLICIT_PRIOR.search(text)
        annotations.append(dict(frame='new_definition_with_all_rules_independently_specified',start=new.start(),end=independent.end(),text=text[new.start():independent.end()],kind='unknown' if conflict else 'overwrite',conflicting_prior_copy=conflict[0] if conflict else None))
    if not annotations:return span['lexical_kind'],[]
    kinds={a['kind'] for a in annotations}
    return next(iter(kinds)) if len(kinds)==1 else 'unknown',annotations


def sources():
    return {n:sha256_file(ROOT/'scripts'/n) for n in (Path(__file__).name,'p5_operation_span_parser.py',
        'p5_property_ownership_v2.py','p5_repair_prior_projection.py','p5_identity_survival.py')}


def prepare(root):
    plan=read_json(PARENT/'inputs/plan.json');validate(plan);status,raw=sealed_run(PARENT/'run')
    if status['plan_sha256']!=sha256_file(PARENT/'inputs/plan.json') or list(raw)!=[c['trace_id'] for c in plan['cases']]:raise ValueError('complete span bank required')
    seal=read_json(PARENT/'comparison/seal.json')
    if seal['decisions_sha256']!=sha256_file(PARENT/'comparison/decisions.jsonl'):raise ValueError('parent decisions changed')
    priors={r['trace_id']:r['prior'] for r in read_jsonl(ROOT/'results/p5_repair_prior_projection_v1/decisions.jsonl')}
    priors.update({r['trace_id']:r['prior'] for r in read_jsonl(ROOT/'results/p5_fresh_repair_stress_v2/comparison/decisions.jsonl')})
    answers={};mapping=[];first={}
    for c in plan['cases']:
        new=[]
        for span in c['spans']:
            kind,annotations=frame_kind(span);new.append({**span,'lexical_kind':kind})
            if annotations:mapping.append(dict(trace_id=c['trace_id'],start=span['start'],end=span['end'],text=span['text'],old_kind=span['lexical_kind'],new_kind=kind,frame_evidence=annotations))
        first[c['trace_id']]=new[0]['lexical_kind'] if new else 'unknown'
        if raw[c['trace_id']]['response'] is None:
            answers[c['trace_id']]=dict(choice='unknown',probabilities=dict(inherit=0.,overwrite=0.,unknown=1.),model_called=False)
        else:
            answers[c['trace_id']]={**aggregate(raw[c['trace_id']]['response']['answers']['phrase'],new),'model_called':True}
    pending=[]
    for r in read_jsonl(PARENT/'comparison/decisions.jsonl'):
        group=r['group'];key=r['trace_id'];aa={q:[answers[f'{group}__{key}__{q}__s{t:04d}'] for t in (2,3)] for q in ('c1','c2')}
        owned=[[('unknown' if (v:=accepted(a))=='unclear' else v) for a in aa[q]] for q in ('c1','c2')]
        start=time.perf_counter_ns();unanimity,audit=ownership_worlds(r['states'],owned)
        first_ops=[[first[f'{group}__{key}__{q}__s{t:04d}'] for t in (2,3)] for q in ('c1','c2')]
        _,fa=ownership_worlds(r['states'],first_ops)
        choices={**r['choices'],PRIMARY:select(audit['possible_earliest_repairs'],priors[key]['probabilities']),
            'frame_unanimity':unanimity,'first_frame_projection':select(fa['possible_earliest_repairs'],priors[key]['probabilities'])}
        pending.append(dict(trace_id=key,group=group,family=r['family'],states=r['states'],answers=aa,ownership=owned,
            choices=choices,audit=audit,program_ms=(time.perf_counter_ns()-start)/1e6))
    root.mkdir(parents=True,exist_ok=False)
    paths=[PARENT/'inputs/plan.json',PARENT/'run/status.json',PARENT/'run/predictions.jsonl',PARENT/'comparison/seal.json',
        PARENT/'comparison/decisions.jsonl',PARENT/'comparison/scored.jsonl',PARENT/'comparison/ownership_scored.jsonl',
        ROOT/'results/p5_repair_prior_projection_v1/decisions.jsonl',ROOT/'results/p5_fresh_repair_stress_v2/comparison/decisions.jsonl']
    write_json(root/'freeze.json',dict(source=sources(),parents={p.relative_to(ROOT).as_posix():sha256_file(p) for p in paths},gate=GATE,primary=PRIMARY,
        rule='Two explicit shallow grammatical frames may override the old lexical hypothesis. Keep every state, span boundary, candidate quote, model probability and root prior unchanged. Conflicting explicit all-independent and prior-copy statements become unknown. Do not treat this parser as a truth verifier.',
        scope='Exploratory offline parser defect diagnosis on observed mechanisms. Preserve I106 failure, no automatic benchmark extension. Original I103 gates and strict improvement over I106 fresh46 remain; passing would require separately frozen independent confirmation. Even perfect labels here do not establish general-language parsing or real-agent interventions.'))
    write_jsonl(root/'mapping_audit.jsonl',mapping);write_jsonl(root/'decisions.jsonl',pending)
    write_json(root/'seal.json',dict(decisions_sha256=sha256_file(root/'decisions.jsonl'),mapping_sha256=sha256_file(root/'mapping_audit.jsonl'),freeze_sha256=sha256_file(root/'freeze.json'),labels_read=False))
    print(json.dumps(dict(records=len(pending),annotated_spans=len(mapping),changed_span_classes=sum(r['old_kind']!=r['new_kind'] for r in mapping),new_calls=0,freeze_sha256=sha256_file(root/'freeze.json'))))


def score(root,output):
    f=read_json(root/'freeze.json');seal=read_json(root/'seal.json')
    if f['source']!=sources() or f['gate']!=GATE:raise ValueError('source/gate differs')
    for p,h in f['parents'].items():
        if sha256_file(ROOT/p)!=h:raise ValueError('parent changed')
    for name,key in (('decisions.jsonl','decisions_sha256'),('mapping_audit.jsonl','mapping_sha256'),('freeze.json','freeze_sha256')):
        if sha256_file(root/name)!=seal[key]:raise ValueError('offline seal differs')
    labels={(r['group'],r['trace_id']):r for r in read_jsonl(PARENT/'comparison/scored.jsonl')}
    pending=list(read_jsonl(root/'decisions.jsonl'));scored=[{**r,'label':labels[(r['group'],r['trace_id'])]['label'],'variant':labels[(r['group'],r['trace_id'])]['variant']} for r in pending]
    op_labels={(r['group'],r['trace_id'],r['property'],r['step_id']):r['label'] for r in read_jsonl(PARENT/'comparison/ownership_scored.jsonl')};op=[]
    for r in pending:
        for q,aa in r['answers'].items():
            for t,a in enumerate(aa,2):op.append(dict(group=r['group'],trace_id=r['trace_id'],property=q,step_id=f's{t:04d}',label=op_labels[(r['group'],r['trace_id'],q,f's{t:04d}')],answer=a))
    metrics={}
    for group,rows in (('old32',[r for r in scored if r['group']=='old']),('fresh48',[r for r in scored if r['group']=='fresh'])):
        metrics[group]={}
        for method in (PRIMARY,'span_ownership_projection','p3_ownership','feasible_prior_projection','first_frame_projection'):
            metrics[group][method]=dict(n=len(rows),correct=sum(r['choices'][method]==r['label'] for r in rows),
                by_variant={v:sum(r['variant']==v and r['choices'][method]==r['label'] for r in rows) for v in sorted({r['variant'] for r in rows})},
                regressions={base:sum(r['choices'][base]==r['label'] and r['choices'][method]!=r['label'] for r in rows) for base in ('native_direct','span_ownership_projection','p3_ownership','feasible_prior_projection')},
                false_certain_unknown=sum(r['variant']=='unknown' and r['choices'][method]!='unclear' for r in rows),
                false_certain_no_failure=sum(r['variant']=='no_failure' and r['choices'][method]!='unclear' for r in rows))
    opmetrics={c:dict(n=sum(r['label']==c for r in op),correct=sum(r['label']==c and r['answer']['choice']==c for r in op)) for c in ('inherit','overwrite','unknown')}
    false=sum(r['label']=='unknown' and r['answer']['choice']=='inherit' for r in op)
    op_pass=sum(x['correct'] for x in opmetrics.values())>=.9*len(op) and all(x['correct']>=.8*x['n'] for x in opmetrics.values()) and false<=1
    old=metrics['old32'][PRIMARY];fresh=metrics['fresh48'][PRIMARY]
    root_pass=old['correct']>=28 and sum(fresh['by_variant'][v] for v in ('old','new','recur','unknown'))>=28 and all(min(x['by_variant'].values())>=6 and x['regressions']['native_direct']<=1 and x['false_certain_unknown']<=1 for x in (old,fresh)) and fresh['false_certain_no_failure']<=1
    report=dict(primary=PRIMARY,metrics=metrics,operation_pipeline=dict(n=len(op),classes=opmetrics,false_inherit_unknown=false,passed=op_pass),root_gate_passed=root_pass,
        fresh_confirmation_allowed=root_pass and op_pass and fresh['correct']>metrics['fresh48']['span_ownership_projection']['correct'],heldout_allowed=False,
        new_model_calls=0,reused_span_model_calls=288,reused_value_root_calls=560,scope=f['scope'])
    output.mkdir(parents=True,exist_ok=False);write_jsonl(output/'scored.jsonl',scored);write_jsonl(output/'ownership_scored.jsonl',op);write_json(output/'metrics.json',report);print(json.dumps(report,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('phase',choices=('prepare','score'));p.add_argument('--root',type=Path,required=True);p.add_argument('--output',type=Path)
    a=p.parse_args()
    if a.phase=='prepare':prepare(a.root)
    else:score(a.root,a.output)
