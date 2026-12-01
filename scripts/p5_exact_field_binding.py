"""A strict lexical control for authored field-explicit mechanism snippets.

This is not a general natural-language operation parser. Exact field coverage is
reported separately, so success on a template is not called log generalization.
"""
import argparse
from collections import Counter
import json
from pathlib import Path
import re
import time
from p3f_common import ROOT
from fa_exp.io import read_json,read_jsonl,write_json,write_jsonl,sha256_file
from p5_context_pilot import sealed_run
from p5_operation_frame_control import frame_kind
from p5_operation_span_parser import NEGATIVE
from p5_query_synergy_control import replay

PARENT=ROOT/'results/p5_visibility_query_control_v1'
METHODS=('exact_binding_then_native','exact_binding_only')
GATE=dict(minimum_correct={'old':30,'fresh':47,'confirm':30},maximum_previous_correct_harms=0,
          maximum_false_certain_unknown=0,minimum_total_rescues=1)


def field_from_question(question):
    prefix='Select the verbatim CURRENT operation phrase that establishes how this property is obtained: '
    suffix='. Select the phrase about this property, not a different property modified in the same step. '
    text=question['instructions']
    if not text.startswith(prefix) or suffix not in text:raise ValueError('frozen field question differs')
    return text[len(prefix):].partition(suffix)[0]


def exact_binding(field,spans):
    if not field:return dict(choice='unknown',reason='missing_field',matched_spans=[])
    pattern=re.compile(r'(?<!\w)'+re.escape(field)+r'(?!\w)')
    matches=[i for i,s in enumerate(spans) if pattern.search(s['text'])]
    if len(matches)!=1:return dict(choice='unknown',reason='no_unique_exact_field_span',matched_spans=matches)
    span=spans[matches[0]];kind,frames=frame_kind(span)
    if NEGATIVE.search(span['text']):return dict(choice='unknown',reason='negation_in_span',matched_spans=matches)
    if kind not in ('inherit','overwrite'):return dict(choice='unknown',reason='unestablished_operation_class',matched_spans=matches)
    return dict(choice=kind,reason='unique_verbatim_field_and_existing_operation_frame',matched_spans=matches,
        field=field,phrase=span['text'],span=[span['start'],span['end']],frame_annotations=frames)


def sources():
    return {n:sha256_file(ROOT/'scripts'/n) for n in (Path(__file__).name,'p5_operation_frame_control.py','p5_operation_span_parser.py','p5_query_synergy_control.py')}


def prepare(root):
    paths={'span':'p5_span_ownership_v1','confirm':'p5_selective_confirmation_v1','old_value':'p5_literal_value_v1','old_root':'p5_identity_survival_v1','fresh':'p5_fresh_repair_stress_v2'}
    plans={};banks={};parents={}
    for name,directory in paths.items():
        path=ROOT/'results'/directory;plan=read_json(path/'inputs/plan.json');status,bank=sealed_run(path/'run')
        if status['plan_sha256']!=sha256_file(path/'inputs/plan.json'):raise ValueError('sealed bank plan differs')
        plans[name]={c['trace_id']:c for c in plan['cases']};banks[name]=bank
        for p in (path/'inputs/plan.json',path/'run/status.json',path/'run/predictions.jsonl'):parents[p.relative_to(ROOT).as_posix()]=sha256_file(p)
    for name in ('decisions.jsonl','seal.json','availability_audit.jsonl','comparison/scored.jsonl'):
        p=PARENT/name;parents[p.relative_to(ROOT).as_posix()]=sha256_file(p)
    if read_json(PARENT/'seal.json')['decisions_sha256']!=sha256_file(PARENT/'decisions.jsonl'):raise ValueError('parent differs')
    if read_json(PARENT/'seal.json')['audit_sha256']!=sha256_file(PARENT/'availability_audit.jsonl'):raise ValueError('availability audit differs')
    guard_audit=list(read_jsonl(PARENT/'availability_audit.jsonl'))
    root.mkdir(parents=True,exist_ok=False)
    write_json(root/'freeze.json',dict(source=sources(),parents=parents,gate=GATE,primary=METHODS[0],methods=METHODS,
        rule='Locate the one existing operation span containing the exact public property-field string as a whole token sequence. Use only its frozen I107 operation frame. Missing/ambiguous field, any negation in the span or unknown class yields unknown. Primary uses this rule when determinate, otherwise the original accepted Kev operation. Pure lexical control keeps unknown. Same values, native root prior, I113 availability guard and I112 query policy; schedule may change when operation answers change.',
        scope='Cheap lexical control on observed authored mechanisms, explicitly testing template simplicity. No new model call. Replayed cost includes existing value/root reads and native relation calls only when the rule cannot decide. It is not actual adaptive execution and not a new real-log result. Gate is exploratory zero-harm/net-gain only, no benchmark heldout permission.'))
    def location(g,key,kind,q,t):
        if g=='confirm':return 'confirm',f'{key}__{ "value" if kind=="value" else "span" }__{q}__{t}'
        if kind=='operation':return 'span',f'{g}__{key}__{q}__{t}'
        return 'old_value' if g=='old' else 'fresh',f'{key}__{q}__{t}'
    decisions=[];operations=[]
    for r in read_jsonl(PARENT/'decisions.jsonl'):
        g,key=r['group'],r['trace_id'];n=len(r['guarded_value_answers']);length=len(r['guarded_value_answers'][0]);matches={}
        for q in range(n):
            for t in range(1,length):
                bank,cid=location(g,key,'operation',f'c{q+1}',f's{t+1:04d}');case=plans[bank][cid]
                field=field_from_question(case['request']['questions']['phrase']) if case['request'] else None
                match=exact_binding(field,case['spans']);matches[(q,t)]=match
                operations.append({**match,'group':g,'trace_id':key,'property':f'c{q+1}','step_id':f's{t+1:04d}',
                    'field':field,'native_accepted':r['ownership_answers'][q][t-1]})
        methods={};rootrecord=banks['old_root' if g=='old' else g][key+'__root']
        blocked={(q['property'],q['step_id']) for q in r['result']['queries'] if q.get('availability_guard')}
        # Include guarded positions not selected by the parent's policy as well.
        blocked.update((a['property'],a['step_id']) for a in guard_audit if a['group']==g and a['trace_id']==key)
        for method in METHODS:
            oo=[[matches[(q,t)]['choice'] if matches[(q,t)]['choice']!='unknown' or method=='exact_binding_only' else r['ownership_answers'][q][t-1] for t in range(1,length)] for q in range(n)]
            start=time.perf_counter_ns();result=replay(r['guarded_value_answers'],oo,r['prior']['probabilities'],'source_then_world');cpu=(time.perf_counter_ns()-start)/1e6
            calls=1;ms=rootrecord['latency_ms'];skipped=0
            for query in result['queries']:
                q=int(query['property'][1:])-1;t=int(query['step_id'][1:])-1;kind=query['kind']
                if kind=='operation' and (matches[(q,t)]['choice']!='unknown' or method=='exact_binding_only'):
                    skipped+=1;continue
                if kind=='value' and (query['property'],query['step_id']) in blocked:continue
                bank,cid=location(g,key,kind,query['property'],query['step_id']);record=banks[bank][cid]
                if record['response'] is not None:calls+=1;ms+=record['latency_ms']
            methods[method]=dict(**result,model_calls=calls,replayed_model_ms=ms,program_ms=cpu,lexical_relation_queries=skipped)
        decisions.append(dict(trace_id=key,group=g,previous=r['result']['choice'],methods=methods))
    write_jsonl(root/'decisions.jsonl',decisions);write_jsonl(root/'operation_decisions.jsonl',operations)
    write_json(root/'seal.json',dict(decisions_sha256=sha256_file(root/'decisions.jsonl'),operation_decisions_sha256=sha256_file(root/'operation_decisions.jsonl'),freeze_sha256=sha256_file(root/'freeze.json'),labels_read=False))
    print(json.dumps(dict(records=len(decisions),operation_positions=len(operations),determinate_lexical=sum(r['choice']!='unknown' for r in operations),freeze_sha256=sha256_file(root/'freeze.json'),new_model_calls=0)))


def score(root,output):
    f=read_json(root/'freeze.json');s=read_json(root/'seal.json')
    if f['source']!=sources() or f['gate']!=GATE:raise ValueError('source/gate differs')
    for p,h in f['parents'].items():
        if sha256_file(ROOT/p)!=h:raise ValueError('parent changed')
    for name,key in (('decisions.jsonl','decisions_sha256'),('operation_decisions.jsonl','operation_decisions_sha256'),('freeze.json','freeze_sha256')):
        if sha256_file(root/name)!=s[key]:raise ValueError('seal changed')
    previous={(r['group'],r['trace_id']):r for r in read_jsonl(PARENT/'comparison/scored.jsonl')}
    rows=[dict(**r,label=previous[(r['group'],r['trace_id'])]['label'],variant=previous[(r['group'],r['trace_id'])]['variant']) for r in read_jsonl(root/'decisions.jsonl')]
    oldops={(r['group'],r['trace_id'],r['property'],r['step_id']):r['label'] for r in read_jsonl(ROOT/'results/p5_operation_frames_v1/comparison/ownership_scored.jsonl')}
    confirm=read_json(ROOT/'results/p5_selective_confirmation_v1/local_labels.json');ops=[]
    for r in read_jsonl(root/'operation_decisions.jsonl'):
        if r['group']=='confirm':
            op=confirm[r['trace_id']]['operations'][int(r['step_id'][1:])-1]
            label='unknown' if op is None else 'inherit' if op[int(r['property'][1:])-1] is None else 'overwrite'
        else:label=oldops[(r['group'],r['trace_id'],r['property'],r['step_id'])]
        ops.append(dict(**r,label=label))
    metrics={}
    for method in METHODS:
        groups={}
        for g,n in GATE['minimum_correct'].items():
            rr=[r for r in rows if r['group']==g]
            groups[g]=dict(n=len(rr),correct=sum(r['methods'][method]['choice']==r['label'] for r in rr),
                parent_correct_harms=sum(r['previous']==r['label'] and r['methods'][method]['choice']!=r['label'] for r in rr),
                rescues=sum(r['previous']!=r['label'] and r['methods'][method]['choice']==r['label'] for r in rr),
                false_certain_unknown=sum(r['label']=='unclear' and r['methods'][method]['choice']!='unclear' for r in rr),
                replayed_model_calls=sum(r['methods'][method]['model_calls'] for r in rr),
                mean_replayed_model_ms=sum(r['methods'][method]['replayed_model_ms'] for r in rr)/len(rr))
        passed=all(groups[g]['correct']>=n and groups[g]['parent_correct_harms']==0 and groups[g]['false_certain_unknown']==0 for g,n in GATE['minimum_correct'].items()) and sum(r['rescues'] for r in groups.values())>=1
        metrics[method]=dict(groups=groups,exploratory_gate_passed=passed)
    coverage={}
    for g in ('old','fresh','confirm'):
        rr=[r for r in ops if r['group']==g];determinate=[r for r in rr if r['choice']!='unknown']
        coverage[g]=dict(n=len(rr),determinate=len(determinate),determinate_correct=sum(r['choice']==r['label'] for r in determinate),
            original_native_accepted_correct=sum(r['native_accepted']==r['label'] for r in rr),
            reasons=dict(Counter(r['reason'] for r in rr)))
    report=dict(metrics=metrics,lexical_coverage=coverage,new_model_calls=0,heldout_allowed=False,scope=f['scope'])
    output.mkdir(parents=True,exist_ok=False);write_jsonl(output/'scored.jsonl',rows);write_jsonl(output/'operation_scored.jsonl',ops)
    write_json(output/'metrics.json',report);print(json.dumps(report,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('phase',choices=('prepare','score'));p.add_argument('--root',type=Path,required=True);p.add_argument('--output',type=Path)
    a=p.parse_args()
    if a.phase=='prepare':prepare(a.root)
    else:score(a.root,a.output)
