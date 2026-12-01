"""Joint active value/ownership replay with frozen evidence and reader outputs."""
import argparse
import hashlib
import json
from pathlib import Path
import random
from p3f_common import ROOT
from fa_exp.io import read_json, read_jsonl, write_json, write_jsonl, sha256_file
from p5_context_pilot import sealed_run
from p5_repair_chain_dp import counted_roots
from p5_repair_prior_projection import select
from p5_identity_survival import accepted

PRIMARY='source_selective_facts'
METHODS=(PRIMARY,'terminal_backward','world_balance','chronological','random_0','random_1','random_2')
GATE=dict(minimum_correct={'old':29,'fresh':47,'confirm':30},maximum_previous_correct_harms=0,
    maximum_total_model_call_fraction=.7,accepted_constraint_accuracy=.9,maximum_false_constraint_on_unknown=1)


def branch_counts(values,ownership,query):
    kind,q,t=query;branches={}
    for answer in (('yes','no') if kind=='value' else ('inherit','overwrite')):
        vv=[list(r) for r in values];oo=[list(r) for r in ownership]
        if kind=='value':vv[q][t]=answer
        else:oo[q][t-1]=answer
        branches[answer]=counted_roots(vv,oo)
    return branches


def replay(value_answers,ownership_answers,prior,method,key):
    p=len(value_answers);length=len(value_answers[0]);vv=[['unclear']*length for _ in range(p)];oo=[['unknown']*(length-1) for _ in range(p)]
    terminal=[('value',q,length-1) for q in range(p)]
    ops=[('operation',q,t) for t in reversed(range(1,length)) for q in range(p)]
    earlier=[('value',q,t) for t in reversed(range(length-1)) for q in range(p)]
    order=terminal+ops+earlier
    if method=='chronological':order=[('value',q,t) for t in range(length) for q in range(p)]+list(reversed(ops))
    if method.startswith('random_'):
        random.Random(int.from_bytes(hashlib.sha256((key+'|'+method).encode()).digest()[:8],'big')).shuffle(order)
    remaining=list(order);current=counted_roots(vv,oo);initial=sum(current.values());queries=[]
    while len(current)>1:
        choices=[]
        for query in remaining:
            branches=branch_counts(vv,oo,query)
            if not all(branches.values()):continue
            counts=[len(b) for b in branches.values()]
            if method==PRIMARY:
                if min(counts)==len(current):continue
                rank=(max(counts),sum(counts),max(sum(b.values()) for b in branches.values()),order.index(query))
            elif method=='world_balance':rank=(max(sum(b.values()) for b in branches.values()),order.index(query))
            else:rank=(order.index(query),)
            choices.append((rank,query,branches))
        if not choices:break
        _,query,branches=min(choices,key=lambda x:(x[0],x[1]));kind,q,t=query
        answer=value_answers[q][t] if kind=='value' else ownership_answers[q][t-1]
        before=sorted(current)
        if answer not in ('unclear','unknown'):
            if answer not in branches:raise ValueError('invalid accepted fact')
            if kind=='value':vv[q][t]=answer
            else:oo[q][t-1]=answer
            current=branches[answer]
        queries.append(dict(kind=kind,property=f'c{q+1}',step_id=f's{t+1:04d}',answer=answer,roots_before=before,roots_after=sorted(current),worlds_remaining=sum(current.values())))
        remaining.remove(query)
    return dict(choice=select(current,prior),roots=sorted(current),queries=queries,initial_worlds=initial,remaining_worlds=sum(current.values()))


def sources():
    return {n:sha256_file(ROOT/'scripts'/n) for n in (Path(__file__).name,'p5_repair_chain_dp.py','p5_repair_prior_projection.py','p5_identity_survival.py')}


def prepare(root):
    paths={
        'old_value':ROOT/'results/p5_literal_value_v1/run',
        'old_root':ROOT/'results/p5_identity_survival_v1/run',
        'fresh':ROOT/'results/p5_fresh_repair_stress_v2/run',
        'span':ROOT/'results/p5_span_ownership_v1/run',
        'confirm':ROOT/'results/p5_selective_confirmation_v1/run'}
    banks={};parents={}
    for name,path in paths.items():
        status,banks[name]=sealed_run(path)
        for p in (path/'status.json',path/'predictions.jsonl'):parents[p.relative_to(ROOT).as_posix()]=sha256_file(p)
    parent_paths=[ROOT/'results/p5_operation_frames_v1/decisions.jsonl',ROOT/'results/p5_operation_frames_v1/seal.json',
        ROOT/'results/p5_selective_ownership_v1/decisions.jsonl',ROOT/'results/p5_selective_ownership_v1/seal.json',
        ROOT/'results/p5_selective_confirmation_v1/comparison/decisions.jsonl',ROOT/'results/p5_selective_confirmation_v1/comparison/seal.json',
        ROOT/'results/p5_literal_value_v1/comparison/decisions.jsonl',ROOT/'results/p5_fresh_repair_stress_v2/comparison/decisions.jsonl',
        ROOT/'results/p5_repair_prior_projection_v1/decisions.jsonl']
    for p in parent_paths:parents[p.relative_to(ROOT).as_posix()]=sha256_file(p)
    for directory in (ROOT/'results/p5_operation_frames_v1',ROOT/'results/p5_selective_ownership_v1',ROOT/'results/p5_selective_confirmation_v1/comparison'):
        if read_json(directory/'seal.json')['decisions_sha256']!=sha256_file(directory/'decisions.jsonl'):raise ValueError('sealed decisions differ')
    frames=list(read_jsonl(ROOT/'results/p5_operation_frames_v1/decisions.jsonl'))
    previous={(r['group'],r['trace_id']):r['methods']['source_selective']['choice'] for r in read_jsonl(ROOT/'results/p5_selective_ownership_v1/decisions.jsonl')}
    priors={r['trace_id']:r['prior'] for r in read_jsonl(ROOT/'results/p5_repair_prior_projection_v1/decisions.jsonl')}
    priors.update({r['trace_id']:r['prior'] for r in read_jsonl(ROOT/'results/p5_fresh_repair_stress_v2/comparison/decisions.jsonl')})
    inputs=[{**r,'prior':priors[r['trace_id']],'previous':previous[(r['group'],r['trace_id'])]} for r in frames]
    inputs += [{**r,'group':'confirm','previous':r['methods']['source_selective']['choice']} for r in read_jsonl(ROOT/'results/p5_selective_confirmation_v1/comparison/decisions.jsonl')]
    def record(group,key,kind,q,t):
        if group=='confirm':return banks['confirm'][f'{key}__{ "value" if kind=="value" else "span" }__{q}__{t}']
        if kind=='operation':return banks['span'][f'{group}__{key}__{q}__{t}']
        return banks['old_value' if group=='old' else 'fresh'][f'{key}__{q}__{t}']
    root.mkdir(parents=True,exist_ok=False)
    write_json(root/'freeze.json',dict(source=sources(),parents=parents,gate=GATE,primary=PRIMARY,methods=METHODS,
        rule='Start with no accepted current-value or ownership facts. Use exact chain DP and query only binary outcomes both compatible with current facts. Primary requires one outcome to remove a possible earliest repair, minimizes worst root count then total root count then largest branch count. Stable terminal-value, latest-operation, earlier-value order breaks ties. Unknown answers do not constrain; all old .55/.15 readouts remain fixed. Stop at a singleton or no source-distinguishing query. Native prior only ranks feasible failure roots; possible no-failure always abstains.',
        gate_meaning='Exploratory NEW joint-query hypothesis on all seen mechanisms. Preserve every previous source-correct case in all three groups, reach29/47/30, total root+selected calls at most70% of full bank, accepted constraints >=90% correct and at most1 hard constraint on authored unknown. Passing permits an actual adaptive execution parity/cost check, not benchmark heldout or independent generalization.',
        limitations='Known active model diagnosis, not a novelty claim. Manual schemas and independent copy/constant chain semantics remain. Replayed calls were already executed; adaptive latency is not yet measured. Initial value facts are no longer assumed perfect, but accepted noisy answers can still eliminate truth.'))
    pending=[]
    for r in inputs:
        group=r['group'];key=r['trace_id'];nprops=len(r['states']);length=len(r['states'][0]);methods={}
        rootrecord=banks['old_root' if group=='old' else group][key+'__root']
        allrecords=[record(group,key,kind,f'c{q+1}',f's{t+1:04d}') for kind in ('value','operation') for q in range(nprops) for t in range(0 if kind=='value' else 1,length)]
        fullcalls=1+sum(x['response'] is not None for x in allrecords)
        for method in METHODS:
            out=replay(r['states'],r['ownership'],r['prior']['probabilities'],method,group+'__'+key)
            selected=[record(group,key,q['kind'],q['property'],q['step_id']) for q in out['queries']]
            out['selected_model_calls']=1+sum(x['response'] is not None for x in selected)
            out['replayed_total_ms']=rootrecord['latency_ms']+sum(x['latency_ms'] for x in selected if x['response'] is not None)
            methods[method]=out
        pending.append(dict(trace_id=key,group=group,family=r['family'],value_answers=r['states'],ownership_answers=r['ownership'],
            prior=r['prior'],previous=r['previous'],full_model_calls=fullcalls,
            full_measured_sum_ms=rootrecord['latency_ms']+sum(x['latency_ms'] for x in allrecords),methods=methods))
    write_jsonl(root/'decisions.jsonl',pending);write_json(root/'seal.json',dict(decisions_sha256=sha256_file(root/'decisions.jsonl'),freeze_sha256=sha256_file(root/'freeze.json'),labels_read=False))
    print(json.dumps(dict(records=len(pending),freeze_sha256=sha256_file(root/'freeze.json'),new_model_calls=0)))


def score(root,output):
    f=read_json(root/'freeze.json');seal=read_json(root/'seal.json')
    if f['source']!=sources() or f['gate']!=GATE:raise ValueError('source/gate differs')
    for p,h in f['parents'].items():
        if sha256_file(ROOT/p)!=h:raise ValueError('parent changed')
    if seal['freeze_sha256']!=sha256_file(root/'freeze.json') or seal['decisions_sha256']!=sha256_file(root/'decisions.jsonl'):raise ValueError('seal changed')
    old={r['trace_id']:r for r in read_jsonl(ROOT/'results/p5_literal_value_v1/comparison/scored.jsonl')}
    fresh=read_json(ROOT/'results/p5_fresh_repair_stress_v2/local_labels.json')
    confirm=read_json(ROOT/'results/p5_selective_confirmation_v1/local_labels.json')
    oldops={(r['group'],r['trace_id'],r['property'],r['step_id']):r['label'] for r in read_jsonl(ROOT/'results/p5_operation_frames_v1/comparison/ownership_scored.jsonl')}
    rows=[];truths={}
    for r in read_jsonl(root/'decisions.jsonl'):
        g=r['group'];key=r['trace_id'];label=old[key]['label'] if g=='old' else (fresh if g=='fresh' else confirm)[key]['source']
        variant=label if g=='old' else (fresh if g=='fresh' else confirm)[key]['variant']
        rows.append({**r,'label':label,'variant':variant})
        for kind in ('value','operation'):
            for q in range(len(r['value_answers'])):
                for t in range(0 if kind=='value' else 1,len(r['value_answers'][0])):
                    prop=f'c{q+1}';step=f's{t+1:04d}'
                    if kind=='value':
                        if g=='old':truth=old[key]['presence_labels'][prop][t]
                        elif g=='fresh':truth=fresh[key]['presence'][prop][t]
                        else:truth='unclear' if confirm[key]['history'][t] is None else 'yes' if confirm[key]['history'][t][q] else 'no'
                    elif g in ('old','fresh'):truth=oldops[(g,key,prop,step)]
                    else:
                        op=confirm[key]['operations'][t];truth='unknown' if op is None else 'inherit' if op[q] is None else 'overwrite'
                    truths[(g,key,kind,prop,step)]=truth
    metrics={};queries=[]
    for method in METHODS:
        selected=[]
        for r in rows:
            for q in r['methods'][method]['queries']:
                selected.append(dict(method=method,group=r['group'],trace_id=r['trace_id'],**q,label=truths[(r['group'],r['trace_id'],q['kind'],q['property'],q['step_id'])]))
        queries.extend(selected);hard=[q for q in selected if q['answer'] not in ('unclear','unknown')]
        groups={}
        for group in ('old','fresh','confirm'):
            rr=[r for r in rows if r['group']==group]
            groups[group]=dict(n=len(rr),correct=sum(r['methods'][method]['choice']==r['label'] for r in rr),
                previous_correct_harms=sum(r['previous']==r['label'] and r['methods'][method]['choice']!=r['label'] for r in rr),
                rescues=sum(r['previous']!=r['label'] and r['methods'][method]['choice']==r['label'] for r in rr),
                false_certain_unknown=sum(r['label']=='unclear' and r['methods'][method]['choice']!='unclear' for r in rr),
                model_calls=sum(r['methods'][method]['selected_model_calls'] for r in rr),
                mean_replayed_total_ms=sum(r['methods'][method]['replayed_total_ms'] for r in rr)/len(rr))
        metrics[method]=dict(groups=groups,model_calls=sum(r['methods'][method]['selected_model_calls'] for r in rows),
            accepted_constraints=dict(n=len(hard),correct=sum(q['answer']==q['label'] for q in hard),
                false_on_unknown=sum(q['label'] in ('unknown','unclear') for q in hard),
                by_kind={k:dict(n=sum(q['kind']==k for q in hard),correct=sum(q['kind']==k and q['answer']==q['label'] for q in hard)) for k in ('value','operation')}))
    fullcalls=sum(r['full_model_calls'] for r in rows);m=metrics[PRIMARY];a=m['accepted_constraints']
    passed=all(m['groups'][g]['correct']>=n and m['groups'][g]['previous_correct_harms']==0 for g,n in GATE['minimum_correct'].items()) and m['model_calls']<=.7*fullcalls and a['n']>0 and a['correct']>=.9*a['n'] and a['false_on_unknown']<=1
    report=dict(primary=PRIMARY,metrics=metrics,full_bank_model_calls=fullcalls,new_model_calls=0,
        actual_adaptive_execution_allowed=passed,heldout_allowed=False,limitations=f['limitations'])
    output.mkdir(parents=True,exist_ok=False);write_jsonl(output/'scored.jsonl',rows);write_jsonl(output/'selected_queries.jsonl',queries)
    write_jsonl(output/'failure_cases.jsonl',[r for r in rows if r['methods'][PRIMARY]['choice']!=r['label']]);write_json(output/'metrics.json',report)
    print(json.dumps(report,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('phase',choices=('prepare','score'));p.add_argument('--root',type=Path,required=True);p.add_argument('--output',type=Path)
    a=p.parse_args()
    if a.phase=='prepare':prepare(a.root)
    else:score(a.root,a.output)
