"""Use already-queried uncertain readings only to rank hard-compatible roots.

Scores are minimum reader disagreement, not probabilities or causal confidence.
All hard constraints, possible-success abstention and query sequences are fixed.
"""
import argparse
import json
import math
from pathlib import Path
import time
from p3f_common import ROOT
from fa_exp.io import read_json,read_jsonl,write_json,write_jsonl,sha256_file
from p5_repair_prior_projection import select

PARENT=ROOT/'results/p5_visibility_query_control_v1'
METHODS=('minimum_sum_disagreement','minimum_worst_disagreement')
GATE=dict(minimum_correct={'old':30,'fresh':47,'confirm':30},maximum_parent_correct_harms=0,
          maximum_false_certain_unknown=0,minimum_total_rescues=1)


def costs(answer,kind):
    names=('yes','no') if kind=='value' else ('inherit','overwrite')
    unknown='unclear' if kind=='value' else 'unknown'
    pp=answer['probabilities']
    if set(pp)!=set(names)|{unknown}:raise ValueError('readout classes differ')
    if any(v<0 or not math.isfinite(v) for v in pp.values()):raise ValueError('invalid nonnegative score')
    support={k:pp[k]+pp[unknown]/2 for k in names};maximum=max(support.values())
    if maximum==0:raise ValueError('all-zero readout')
    return {k:-math.log(max(v/maximum,1e-12)) for k,v in support.items()}


def root_costs(values,ownership,value_costs,operation_costs,mode):
    if mode not in METHODS:raise ValueError('unknown ranking mode')
    if not values or len(values)!=len(ownership) or len({len(v) for v in values})!=1:
        raise ValueError('rectangular property matrices required')
    length=len(values[0]);combine=(lambda a,b:a+b) if mode==METHODS[0] else max
    marginals=[]
    for vv,oo,vc,oc in zip(values,ownership,value_costs,operation_costs,strict=True):
        if len(oo)!=length-1 or len(vc)!=length or len(oc)!=length-1:raise ValueError('cost dimensions differ')
        if any(v not in ('yes','no','unclear') for v in vv) or any(o not in ('inherit','overwrite','unknown') for o in oo):raise ValueError('invalid hard observation')
        allowed=lambda v:(0,1) if v=='unclear' else (int(v=='yes'),)
        states={bit:vc[0]['yes' if bit else 'no'] for bit in allowed(vv[0])}
        for t,(v,op) in enumerate(zip(vv[1:],oo),2):
            after={}
            for previous,score in states.items():
                for bit in allowed(v):
                    options=[]
                    if op in ('inherit','unknown') and bool(previous)==bool(bit):options.append((previous,'inherit'))
                    if op in ('overwrite','unknown'):options.append((t if bit else 0,'overwrite'))
                    for origin,kind in options:
                        value=combine(combine(score,vc[t-1]['yes' if bit else 'no']),oc[t-2][kind])
                        after[origin]=min(after.get(origin,float('inf')),value)
            states=after
        marginals.append(states)
    joint={0:0.}
    for marginal in marginals:
        merged={}
        for before,a in joint.items():
            for current,b in marginal.items():
                origin=max(before,current);score=combine(a,b)
                merged[origin]=min(merged.get(origin,float('inf')),score)
        joint=merged
    return {'no_failure' if r==0 else f's{r:04d}':v for r,v in joint.items()}


def choose(scores,prior):
    if not scores or 'no_failure' in scores:return 'unclear'
    best=min(scores.values())
    tied=[r for r,v in scores.items() if math.isclose(v,best,rel_tol=0.,abs_tol=1e-12)]
    return select(tied,prior)


def sources():
    return {n:sha256_file(ROOT/'scripts'/n) for n in (Path(__file__).name,'p5_repair_prior_projection.py')}


def prepare(root):
    if read_json(PARENT/'seal.json')['decisions_sha256']!=sha256_file(PARENT/'decisions.jsonl'):raise ValueError('parent changed')
    value_paths={'old':'p5_literal_value_v1/comparison/decisions.jsonl','fresh':'p5_fresh_repair_stress_v2/comparison/decisions.jsonl','confirm':'p5_selective_confirmation_v1/comparison/decisions.jsonl'}
    op_path=ROOT/'results/p5_operation_frames_v1/decisions.jsonl'
    value_rows={g:{r['trace_id']:r for r in read_jsonl(ROOT/'results'/p)} for g,p in value_paths.items()}
    op_rows={(r['group'],r['trace_id']):r for r in read_jsonl(op_path)}
    paths=[PARENT/n for n in ('decisions.jsonl','seal.json','comparison/scored.jsonl')]+[ROOT/'results'/p for p in value_paths.values()]+[op_path]
    root.mkdir(parents=True,exist_ok=False)
    write_json(root/'freeze.json',dict(source=sources(),parents={p.relative_to(ROOT).as_posix():sha256_file(p) for p in paths},
        methods=METHODS,primary=METHODS[0],gate=GATE,
        rule='Keep I113 queried facts, hard acceptance and all compatibility sets. Only for already-queried, non-guarded, unaccepted readings assign cost=-log((p_physical+p_unknown/2)/max_physical_support), floor ratio1e-12. Sum costs in the primary and maximize costs in the robustness control, then minimize over compatible copy/constant worlds for each root. Rank roots by minimum cost, native prior only breaks exact numerical ties. Possible no-failure always abstains. No unqueried answer, new fact, threshold fitting or new model call.',
        scope='Exploratory ranking diagnosis on all observed mechanisms. Scores are reader disagreement, not independent likelihoods, calibrated probabilities or causal confidence. Same text induces correlated reader errors. Hard wrong observations remain capable of excluding truth. Passing only motivates downstream automatic-schema comparison; no real benchmark or heldout promotion.'))
    pending=[]
    for row in read_jsonl(PARENT/'decisions.jsonl'):
        g,key=row['group'],row['trace_id'];p=len(row['guarded_value_answers']);length=len(row['guarded_value_answers'][0])
        vv=[['unclear']*length for _ in range(p)];oo=[['unknown']*(length-1) for _ in range(p)]
        vc=[[dict(yes=0.,no=0.) for _ in range(length)] for _ in range(p)]
        oc=[[dict(inherit=0.,overwrite=0.) for _ in range(length-1)] for _ in range(p)];used=[]
        vr=value_rows[g][key];orr=vr if g=='confirm' else op_rows[(g,key)]
        for query in row['result']['queries']:
            q=int(query['property'][1:])-1;t=int(query['step_id'][1:])-1;kind=query['kind'];answer=query['answer']
            if kind=='value':vv[q][t]=answer
            else:oo[q][t-1]=answer
            if query.get('availability_guard') or answer not in ('unclear','unknown'):continue
            if kind=='value':
                matrix=vr['matrix'];a=matrix[q][t] if isinstance(matrix,list) else matrix[f'c{q+1}'][t]
                vc[q][t]=costs(a,kind);used.append(dict(**query,readout=a,ranking_cost=vc[q][t]))
            else:
                matrix=orr['answers'];a=matrix[q][t-1] if isinstance(matrix,list) else matrix[f'c{q+1}'][t-1]
                oc[q][t-1]=costs(a,kind);used.append(dict(**query,readout=a,ranking_cost=oc[q][t-1]))
        methods={}
        for mode in METHODS:
            start=time.perf_counter_ns();scores=root_costs(vv,oo,vc,oc,mode)
            if sorted(scores)!=row['result']['roots']:raise AssertionError('hard feasible root set changed')
            methods[mode]=dict(choice=choose(scores,row['prior']['probabilities']),root_disagreement_costs=scores,program_ms=(time.perf_counter_ns()-start)/1e6)
        pending.append(dict(trace_id=key,group=g,previous=row['result']['choice'],queries=row['result']['queries'],
            model_calls=row['result']['model_calls'],replayed_model_ms=row['result']['replayed_total_ms'],
            ambiguous_readings_used=used,methods=methods))
    write_jsonl(root/'decisions.jsonl',pending);write_json(root/'seal.json',dict(decisions_sha256=sha256_file(root/'decisions.jsonl'),freeze_sha256=sha256_file(root/'freeze.json'),labels_read=False))
    print(json.dumps(dict(records=len(pending),ambiguous_readings=sum(len(r['ambiguous_readings_used']) for r in pending),freeze_sha256=sha256_file(root/'freeze.json'),new_model_calls=0)))


def score(root,output):
    f=read_json(root/'freeze.json');s=read_json(root/'seal.json')
    if f['source']!=sources() or f['gate']!=GATE:raise ValueError('source/gate differs')
    for p,h in f['parents'].items():
        if sha256_file(ROOT/p)!=h:raise ValueError('parent differs')
    if s['freeze_sha256']!=sha256_file(root/'freeze.json') or s['decisions_sha256']!=sha256_file(root/'decisions.jsonl'):raise ValueError('seal differs')
    labels={(r['group'],r['trace_id']):r for r in read_jsonl(PARENT/'comparison/scored.jsonl')}
    rows=[dict(**r,label=labels[(r['group'],r['trace_id'])]['label'],variant=labels[(r['group'],r['trace_id'])]['variant']) for r in read_jsonl(root/'decisions.jsonl')];metrics={}
    for method in METHODS:
        groups={}
        for g,n in GATE['minimum_correct'].items():
            rr=[r for r in rows if r['group']==g]
            groups[g]=dict(n=len(rr),correct=sum(r['methods'][method]['choice']==r['label'] for r in rr),
                parent_correct_harms=sum(r['previous']==r['label'] and r['methods'][method]['choice']!=r['label'] for r in rr),
                rescues=sum(r['previous']!=r['label'] and r['methods'][method]['choice']==r['label'] for r in rr),
                false_certain_unknown=sum(r['label']=='unclear' and r['methods'][method]['choice']!='unclear' for r in rr),
                mean_cpu_ms=sum(r['methods'][method]['program_ms'] for r in rr)/len(rr))
        passed=all(groups[g]['correct']>=n and groups[g]['parent_correct_harms']==0 and groups[g]['false_certain_unknown']==0 for g,n in GATE['minimum_correct'].items()) and sum(r['rescues'] for r in groups.values())>=1
        metrics[method]=dict(groups=groups,exploratory_ranking_gate_passed=passed)
    output.mkdir(parents=True,exist_ok=False);write_jsonl(output/'scored.jsonl',rows)
    report=dict(metrics=metrics,primary=METHODS[0],new_model_calls=0,replayed_model_calls=sum(r['model_calls'] for r in rows),
        changed_query_sequences=0,changed_feasible_root_sets=0,heldout_allowed=False,scope=f['scope'])
    write_json(output/'metrics.json',report);write_jsonl(output/'changed_cases.jsonl',[r for r in rows if any(v['choice']!=r['previous'] for v in r['methods'].values())])
    print(json.dumps(report,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('phase',choices=('prepare','score'));p.add_argument('--root',type=Path,required=True);p.add_argument('--output',type=Path)
    a=p.parse_args()
    if a.phase=='prepare':prepare(a.root)
    else:score(a.root,a.output)
