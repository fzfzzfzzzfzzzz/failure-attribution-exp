"""Guard unobserved operations before adaptive value reads; frozen replay audit."""
import argparse
import json
from pathlib import Path
from p3f_common import ROOT
from fa_exp.io import read_json, read_jsonl, write_json, write_jsonl, sha256_file
from p5_context_pilot import sealed_run
from p5_operation_span_parser import current_body
from p5_explicit_unobserved_guard import unobserved
from p5_query_synergy_control import replay

PARENT=ROOT/'results/p5_query_synergy_control_v1'
PRIMARY='visibility_guard_source_then_world'
GATE=dict(minimum_correct={'old':29,'fresh':47,'confirm':30},maximum_parent_correct_harms=0,
    maximum_total_calls=1078,minimum_accepted_fact_accuracy=.9,maximum_unknown_hard_constraints=1)


def sources():
    return {n:sha256_file(ROOT/'scripts'/n) for n in (Path(__file__).name,'p5_explicit_unobserved_guard.py',
        'p5_query_synergy_control.py','p5_selective_fact_queries.py','p5_repair_chain_dp.py','p5_operation_span_parser.py')}


def prepare(root):
    paths={'old_value':'p5_literal_value_v1','old_root':'p5_identity_survival_v1','fresh':'p5_fresh_repair_stress_v2','span':'p5_span_ownership_v1','confirm':'p5_selective_confirmation_v1'}
    banks={};plans={};parents={}
    for name,directory in paths.items():
        path=ROOT/'results'/directory;_,banks[name]=sealed_run(path/'run')
        plans[name]=read_json(path/'inputs/plan.json')
        for p in (path/'inputs/plan.json',path/'run/status.json',path/'run/predictions.jsonl'):parents[p.relative_to(ROOT).as_posix()]=sha256_file(p)
    for name in ('freeze.json','seal.json','decisions.jsonl','comparison/scored.jsonl'):
        p=PARENT/name;parents[p.relative_to(ROOT).as_posix()]=sha256_file(p)
    if read_json(PARENT/'seal.json')['decisions_sha256']!=sha256_file(PARENT/'decisions.jsonl'):raise ValueError('parent decisions changed')
    cases={name:{c['trace_id']:c for c in plan['cases']} for name,plan in plans.items()}
    def keyfor(group,key,kind,q,t):
        if group=='confirm':return 'confirm',f'{key}__{ "value" if kind=="value" else "span" }__{q}__{t}'
        if kind=='operation':return 'span',f'{group}__{key}__{q}__{t}'
        return 'old_value' if group=='old' else 'fresh',f'{key}__{q}__{t}'
    root.mkdir(parents=True,exist_ok=False)
    write_json(root/'freeze.json',dict(source=sources(),parents=parents,primary=PRIMARY,gate=GATE,
        rule='Only an anchored current-operation declaration of an external/hidden transform with both implementation and output explicitly unavailable, and no supported copy/assignment action, blocks value interpretation. Return unclear without a model call. Keep I112 source-then-world scheduler, all other reader answers, thresholds, priors and inputs unchanged.',
        scope='Engineering guard on an observed authored wrapper, not a learned missing-evidence detector or independent validation. Does not interpret [excerpt] as a missing entire operation. Does not upgrade arbitrary natural-language claims into causal truth. Passing only permits actual adaptive execution parity/cost verification.'))
    pending=[];audit=[]
    for r in read_jsonl(PARENT/'decisions.jsonl'):
        group=r['group'];key=r['trace_id'];values=[list(row) for row in r['value_answers']];blocked=set()
        for q,row in enumerate(values,1):
            for t,_ in enumerate(row,1):
                bank,cid=keyfor(group,key,'value',f'c{q}',f's{t:04d}');case=cases[bank][cid]
                body=current_body(case['request']['state'],f's{t:04d}');evidence=unobserved(body)
                if evidence:
                    audit.append(dict(group=group,trace_id=key,property=f'c{q}',step_id=f's{t:04d}',body=body,old_accepted_value=row[t-1],guard=evidence))
                    row[t-1]='unclear';blocked.add((f'c{q}',f's{t:04d}'))
        out=replay(values,r['ownership_answers'],r['prior']['probabilities'],'source_then_world')
        rootrecord=banks['old_root' if group=='old' else group][key+'__root'];n=1;ms=rootrecord['latency_ms']
        for q in out['queries']:
            q['availability_guard']=q['kind']=='value' and (q['property'],q['step_id']) in blocked
            if q['availability_guard']:continue
            bank,cid=keyfor(group,key,q['kind'],q['property'],q['step_id']);record=banks[bank][cid]
            if record['response'] is not None:n+=1;ms+=record['latency_ms']
        out.update(model_calls=n,replayed_total_ms=ms)
        pending.append(dict(trace_id=key,group=group,family=r['family'],prior=r['prior'],original_value_answers=r['value_answers'],
            guarded_value_answers=values,ownership_answers=r['ownership_answers'],previous=r['methods']['source_then_world']['choice'],result=out))
    write_jsonl(root/'availability_audit.jsonl',audit);write_jsonl(root/'decisions.jsonl',pending)
    write_json(root/'seal.json',dict(decisions_sha256=sha256_file(root/'decisions.jsonl'),audit_sha256=sha256_file(root/'availability_audit.jsonl'),freeze_sha256=sha256_file(root/'freeze.json'),labels_read=False))
    print(json.dumps(dict(records=len(pending),guarded_value_queries=len(audit),changed_accepted_values=sum(r['old_accepted_value']!='unclear' for r in audit),freeze_sha256=sha256_file(root/'freeze.json'),new_calls=0)))


def score(root,output):
    f=read_json(root/'freeze.json');s=read_json(root/'seal.json')
    if f['source']!=sources() or f['gate']!=GATE:raise ValueError('source/gate differs')
    for p,h in f['parents'].items():
        if sha256_file(ROOT/p)!=h:raise ValueError('parent changed')
    for p,k in (('decisions.jsonl','decisions_sha256'),('availability_audit.jsonl','audit_sha256'),('freeze.json','freeze_sha256')):
        if sha256_file(root/p)!=s[k]:raise ValueError('seal changed')
    labels={(r['group'],r['trace_id']):r for r in read_jsonl(PARENT/'comparison/scored.jsonl')}
    old={r['trace_id']:r for r in read_jsonl(ROOT/'results/p5_literal_value_v1/comparison/scored.jsonl')}
    fresh=read_json(ROOT/'results/p5_fresh_repair_stress_v2/local_labels.json');confirm=read_json(ROOT/'results/p5_selective_confirmation_v1/local_labels.json')
    oldops={(r['group'],r['trace_id'],r['property'],r['step_id']):r['label'] for r in read_jsonl(ROOT/'results/p5_operation_frames_v1/comparison/ownership_scored.jsonl')}
    rows=[{**r,'label':labels[(r['group'],r['trace_id'])]['label'],'variant':labels[(r['group'],r['trace_id'])]['variant']} for r in read_jsonl(root/'decisions.jsonl')];queries=[]
    for r in rows:
        g=r['group'];key=r['trace_id']
        for query in r['result']['queries']:
            q=int(query['property'][1:])-1;t=int(query['step_id'][1:])-1
            if query['kind']=='value':
                if g=='old':truth=old[key]['presence_labels'][query['property']][t]
                elif g=='fresh':truth=fresh[key]['presence'][query['property']][t]
                else:truth='unclear' if confirm[key]['history'][t] is None else 'yes' if confirm[key]['history'][t][q] else 'no'
            elif g in ('old','fresh'):truth=oldops[(g,key,query['property'],query['step_id'])]
            else:
                op=confirm[key]['operations'][t];truth='unknown' if op is None else 'inherit' if op[q] is None else 'overwrite'
            queries.append(dict(group=g,trace_id=key,**query,label=truth))
    groups={}
    for g in ('old','fresh','confirm'):
        rr=[r for r in rows if r['group']==g]
        groups[g]=dict(n=len(rr),correct=sum(r['result']['choice']==r['label'] for r in rr),
            parent_correct_harms=sum(r['previous']==r['label'] and r['result']['choice']!=r['label'] for r in rr),
            rescues=sum(r['previous']!=r['label'] and r['result']['choice']==r['label'] for r in rr),
            false_certain_unknown=sum(r['label']=='unclear' and r['result']['choice']!='unclear' for r in rr),
            model_calls=sum(r['result']['model_calls'] for r in rr),mean_replayed_ms=sum(r['result']['replayed_total_ms'] for r in rr)/len(rr))
    hard=[q for q in queries if q['answer'] not in ('unknown','unclear')];facts=dict(n=len(hard),correct=sum(q['answer']==q['label'] for q in hard),false_on_unknown=sum(q['label'] in ('unknown','unclear') for q in hard))
    calls=sum(g['model_calls'] for g in groups.values());passed=all(groups[g]['correct']>=n and groups[g]['parent_correct_harms']==0 for g,n in GATE['minimum_correct'].items()) and calls<=1078 and facts['correct']>=.9*facts['n'] and facts['false_on_unknown']<=1
    report=dict(primary=PRIMARY,groups=groups,accepted_constraints=facts,model_calls=calls,new_model_calls=0,
        actual_adaptive_execution_allowed=passed,heldout_allowed=False,scope=f['scope'])
    output.mkdir(parents=True,exist_ok=False);write_jsonl(output/'scored.jsonl',rows);write_jsonl(output/'selected_queries.jsonl',queries)
    write_json(output/'metrics.json',report);print(json.dumps(report,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('phase',choices=('prepare','score'));p.add_argument('--root',type=Path,required=True);p.add_argument('--output',type=Path)
    a=p.parse_args()
    if a.phase=='prepare':prepare(a.root)
    else:score(a.root,a.output)
