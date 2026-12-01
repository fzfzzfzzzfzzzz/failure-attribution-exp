"""Original Kev checkpoint control for the fixed I103 ownership interface."""
import argparse
from itertools import product
import json
from pathlib import Path
import time
from p3f_common import ROOT,frozen
from fa_exp.io import read_json,read_jsonl,write_json,write_jsonl,sha256_file
from fa_exp.prompts.build import Encoder
from p2_common import body_hash
from p5_fixed_requests import validate
from p5_context_pilot import sealed_run
from p5_identity_survival import accepted
from p5_repair_frontier_control import first_repair
from p5_repair_prior_projection import select

OLD=ROOT/'results/p5_literal_value_v1'
FRESH=ROOT/'results/p5_fresh_repair_stress_v2'
OPERATION=ROOT/'results/p5_operation_dataflow_v2'
PRIMARY='stock_ownership_projection'
CONTROL=ROOT/'results/p5_property_ownership_v2'
STOCK=ROOT/'results/p5_target_binding_stock_v1/inputs/plan.json'
GATE=dict(old_root_correct=28,old_minimum_class=6,fresh_original_correct=28,
    fresh_minimum_variant=6,maximum_native_correct_regressions=1,
    maximum_false_certain_unknown=1,maximum_false_certain_no_failure=1,
    operation_accuracy=.9,minimum_operation_class_accuracy=.8,
    maximum_false_inherit_unknown=1)


def question(field):
    return dict(type='choice',instructions='Inspect only how the CURRENT operation obtains this property: '+field+'. '
        'Separate the origin of the setting from its resulting value or task correctness. '
        'Explicit retention or copying is inherit, even if the retained value is spelled out. '
        'A local assignment or restoration is overwrite, even if it happens to equal the old value. '
        'Changing a different property does not establish an overwrite of this property. '
        'Use the immediate predecessor only to resolve an explicit reference. Do not invent an unseen operation.',
        criteria=dict(inherit='The current operation explicitly carries forward the preceding setting of this property without assigning a replacement setting.',
            overwrite='The current operation explicitly assigns, restores, or independently specifies a replacement setting for this property.',
            unknown='The visible operation does not establish whether this property is inherited or overwritten; the relevant operation or output may be missing.'))


def ownership_worlds(values,ownership):
    """Explicit binary copy/constant worlds; never silently repair inconsistent facts."""
    if not values or len(values)!=len(ownership) or len({len(v) for v in values})!=1:
        raise ValueError('property matrices differ')
    count=len(values[0])
    if any(len(v)!=count-1 for v in ownership):raise ValueError('one ownership per visible edge required')
    if any(a not in ('inherit','overwrite','unknown') for row in ownership for a in row):raise ValueError('unknown ownership class')
    roots=set();worlds=0;rejected=0
    for bits in product(*[(0,1) if v=='unclear' else (int(v=='yes'),) for row in values for v in row]):
        history=[tuple(bits[q*count+t] for q in range(len(values))) for t in range(count)]
        fixed=[];optional=[];inconsistent=False
        for q,row in enumerate(ownership):
            for t,op in enumerate(row,1):
                equal=history[t-1][q]==history[t][q]
                if op=='inherit' and not equal:inconsistent=True
                if equal and history[t][q]==1:
                    if op=='overwrite':fixed.append((t,q))
                    elif op=='unknown':optional.append((t,q))
        if inconsistent:rejected+=1;continue
        for flags in product((False,True),repeat=len(optional)):
            resets=fixed+[edge for edge,use in zip(optional,flags,strict=True) if use]
            roots.add(first_repair(history,resets));worlds+=1
    unanimous=next(iter(roots)) if len(roots)==1 and 'no_failure' not in roots else 'unclear'
    return unanimous,dict(possible_earliest_repairs=sorted(roots),compatible_transition_worlds=worlds,
        inconsistent_value_completions=rejected,empty_consistency_set=not bool(roots))


def sources():
    return {n:sha256_file(ROOT/'scripts'/n) for n in (Path(__file__).name,'p5_fresh_repair_stress_v2.py',
        'p5_repair_frontier_control.py','p5_repair_prior_projection.py','p5_literal_value_control.py',
        'p5_identity_survival.py','p5_property_ownership_v2.py','p5_fixed_requests_wholehost.py')}


def prepare(root):
    encoder=Encoder(ROOT/frozen()['prompt_config']['tokenizer_json']);cases=[]
    oldpublic={r['trace_id']:r for r in read_json(ROOT/'results/p5_identity_survival_v1/public_fixture.json')}
    fields=read_json(ROOT/'research/fixtures/p5_operation_fields_v1.json')
    freshpublic={r['trace_id']:r for r in read_json(FRESH/'public_fixture.json')}
    templates={group:read_json(path/'inputs/plan.json') for group,path in (('old',OLD),('fresh',FRESH))}
    for group,plan in templates.items():
        validate(plan)
        for c in plan['cases']:
            if c.get('kind')=='root' or c['step_id']=='s0001':continue
            q=int(c['requirement'][1:])-1
            field=(fields[oldpublic[c['parent_id']]['family']] if group=='old' else freshpublic[c['parent_id']]['fields'])[q]['field']
            req=dict(model='kev-4b',state=c['request']['state'],questions={'ownership':question(field)})
            n=encoder.count_request(req)
            if n>plan['budget']:raise ValueError('unchanged budget exceeded')
            cases.append(dict(trace_id=group+'__'+c['trace_id'],parent_id=c['parent_id'],group=group,
                requirement=c['requirement'],step_id=c['step_id'],request=req,request_sha256=body_hash(req),
                input_tokens=n,paired_value_request_sha256=c['request_sha256']))
    if len(cases)!=320:raise ValueError('fixed old128 and fresh192 ownership calls required')
    control_plan=read_json(CONTROL/'inputs/plan.json');validate(control_plan)
    stock=read_json(STOCK)
    if stock['tag']!='zs_unmerged':raise ValueError('original Kev checkpoint required')
    for new,old in zip(cases,control_plan['cases'],strict=True):
        if new!=old:raise ValueError('original-checkpoint control must preserve all320 cases exactly')
    root.mkdir(parents=True,exist_ok=False);(root/'inputs').mkdir()
    plan={**templates['old'],'cases':cases,'source':{**templates['old']['source'],**templates['fresh']['source'],**sources()},
        'scope':'Same literal-reader state bytes, same property schema and root pools. Separate three-way operational ownership from resulting value. No new raw evidence or finetuning.'}
    plan.update(tag=stock['tag'],checkpoint=stock['checkpoint'])
    plan.pop('public_fixture_sha256',None)
    plan['public_fixtures_sha256']={'old':sha256_file(ROOT/'results/p5_identity_survival_v1/public_fixture.json'),'fresh':sha256_file(FRESH/'public_fixture.json')}
    write_json(root/'inputs/plan.json',plan)
    parents=[OLD/'inputs/plan.json',OLD/'run/status.json',OLD/'run/predictions.jsonl',OLD/'comparison/decisions.jsonl',
        STOCK,CONTROL/'inputs/plan.json',CONTROL/'run/status.json',CONTROL/'run/predictions.jsonl',CONTROL/'comparison/seal.json',CONTROL/'comparison/decisions.jsonl',
        FRESH/'inputs/plan.json',FRESH/'freeze.json',FRESH/'public_fixture.json',FRESH/'local_labels.json',
        ROOT/'results/p5_identity_survival_v1/public_fixture.json',OPERATION/'local_operation_labels.json',ROOT/'results/p5_repair_prior_projection_v1/decisions.jsonl',
        ROOT/'results/p5_identity_survival_v1/local_labels.json',ROOT/'research/fixtures/p5_operation_fields_v1.json']
    write_json(root/'freeze.json',dict(source=sources(),parents={p.relative_to(ROOT).as_posix():sha256_file(p) for p in parents},
        primary=PRIMARY,gate=GATE,prepared_before_fresh_model_run=False,original_checkpoint=stock['checkpoint'],
        rule='Use unchanged .55/.15 acceptance for values and ownership. Enumerate binary histories; inherit requires equal adjacent values, overwrite permits independent same-value reset, unknown retains both responses. Contradictory accepted facts yield an empty set and abstention, never silent fact repair. Select original native prior only inside feasible earliest repairs when every world has failure; otherwise unclear.',
        comparison='Retain frozen native/literal/persistent/prior and relaxed-prior controls; add ownership unanimity. Both populations already observed. Change only ownership-reader checkpoint to original Kev; all P3 value states and native root priors remain fixed. This hybrid diagnoses adaptation damage of this interface, not all-stock algorithm performance.',
        gate_meaning='Both old and fresh original32 need >=28, each represented source/variant>=6, <=1 native-correct regression per population, <=1 uncertain false certainty; each additional stress variant>=6, no-failure false certainty<=1. Ownership >=90% overall and >=80% per class, false inherit on unknown<=1. Passing original gates, no lower root count in either population than P3 I103, and strictly higher summed count permits only a separately frozen new mechanism confirmation, never benchmark heldout directly.',
        limitations='Binary independent-property copy/constant abstraction and manual schema; not unrestricted agent counterfactuals. Separate value/provenance readers and constrained diagnosis are known ideas, not a novelty claim. Reused calls charged explicitly; per-edge adaptive scheduling is not claimed here.'))
    print(json.dumps(dict(calls=len(cases),max_tokens=max(c['input_tokens'] for c in cases),plan_sha256=sha256_file(root/'inputs/plan.json'),freeze_sha256=sha256_file(root/'freeze.json'))))


def score(root,output):
    f=read_json(root/'freeze.json');plan=read_json(root/'inputs/plan.json');validate(plan)
    if f['source']!=sources() or f['gate']!=GATE or plan['checkpoint']!=f['original_checkpoint'] or plan['tag']!='zs_unmerged':raise ValueError('source, gate or checkpoint changed')
    for path,h in f['parents'].items():
        if sha256_file(ROOT/path)!=h:raise ValueError('parent changed: '+path)
    status,raw=sealed_run(root/'run')
    if status['plan_sha256']!=sha256_file(root/'inputs/plan.json') or list(raw)!=[c['trace_id'] for c in plan['cases']]:raise ValueError('complete ownership run required')
    fresh_status,fresh_raw=sealed_run(FRESH/'run')
    if fresh_status['plan_sha256']!=sha256_file(FRESH/'inputs/plan.json'):raise ValueError('fresh value run not sealed')
    fresh_seal=read_json(FRESH/'comparison/seal.json')
    if fresh_seal['decisions_sha256']!=sha256_file(FRESH/'comparison/decisions.jsonl'):raise ValueError('fresh decisions changed')
    old_decisions={r['trace_id']:r for r in read_jsonl(OLD/'comparison/decisions.jsonl')}
    projection={r['trace_id']:r for r in read_jsonl(ROOT/'results/p5_repair_prior_projection_v1/decisions.jsonl')}
    fresh_decisions={r['trace_id']:r for r in read_jsonl(FRESH/'comparison/decisions.jsonl')};pending=[]
    control_seal=read_json(CONTROL/'comparison/seal.json')
    if control_seal['decisions_sha256']!=sha256_file(CONTROL/'comparison/decisions.jsonl'):raise ValueError('P3 ownership control seal differs')
    control={(r['group'],r['trace_id']):r for r in read_jsonl(CONTROL/'comparison/decisions.jsonl')}
    for group,records in (('old',old_decisions),('fresh',fresh_decisions)):
        for key,row in records.items():
            prior=projection[key]['prior'] if group=='old' else row['prior']
            choices=projection[key]['choices'] if group=='old' else row['choices']
            states=[[accepted(a) for a in row['matrix'][q]] for q in ('c1','c2')]
            answers={q:[raw[f'{group}__{key}__{q}__s{t:04d}']['response']['answers']['ownership'] for t in (2,3)] for q in ('c1','c2')}
            ownership=[[('unknown' if (v:=accepted(a))=='unclear' else v) for a in answers[q]] for q in ('c1','c2')]
            start=time.perf_counter_ns();chosen,audit=ownership_worlds(states,ownership)
            decided={**choices,'p3_ownership':control[(group,key)]['choices']['ownership_feasible_projection'],'ownership_unanimity':chosen,PRIMARY:select(audit['possible_earliest_repairs'],prior['probabilities'])}
            pending.append(dict(trace_id=key,group=group,family=row['family'],states=states,answers=answers,
                ownership=ownership,choices=decided,audit=audit,program_ms=(time.perf_counter_ns()-start)/1e6))
    output.mkdir(parents=True,exist_ok=False);write_jsonl(output/'decisions.jsonl',pending)
    write_json(output/'seal.json',dict(decisions_sha256=sha256_file(output/'decisions.jsonl'),prediction_sha256=status['prediction_sha256'],fresh_prediction_sha256=fresh_status['prediction_sha256'],labels_read=False))
    oldlabels=read_json(ROOT/'results/p5_identity_survival_v1/local_labels.json');oldops=read_json(OPERATION/'local_operation_labels.json');freshlabels=read_json(FRESH/'local_labels.json')
    scored=[];operation_rows=[]
    for r in pending:
        key=r['trace_id'];label=(oldlabels if r['group']=='old' else freshlabels)[key]
        variant=label.get('variant',{'s0001':'old','s0002':'new','s0003':'recur','unclear':'unknown'}[label['source']])
        scored.append({**r,'label':label['source'],'variant':variant})
        for q in (0,1):
            for t in (1,2):
                if r['group']=='old':
                    op=oldops[key][q][t];expected='inherit' if op=='keep' else 'unknown' if op=='unknown' else 'overwrite'
                else:
                    op=label['declared_operations'][t];expected='unknown' if op is None else 'inherit' if op[q] is None else 'overwrite'
                answer=r['answers'][f'c{q+1}'][t-1]
                operation_rows.append(dict(trace_id=key,group=r['group'],property=f'c{q+1}',step_id=f's{t+1:04d}',label=expected,answer=answer))
    groups={'old32':[r for r in scored if r['group']=='old'],'fresh48':[r for r in scored if r['group']=='fresh'],
        'fresh_original32':[r for r in scored if r['group']=='fresh' and r['variant'] in ('old','new','recur','unknown')]}
    metrics={}
    for group,rows in groups.items():
        names=set.intersection(*(set(r['choices']) for r in rows));metrics[group]={}
        for name in sorted(names):
            metrics[group][name]=dict(n=len(rows),correct=sum(r['choices'][name]==r['label'] for r in rows),
                by_variant={v:dict(n=sum(r['variant']==v for r in rows),correct=sum(r['variant']==v and r['choices'][name]==r['label'] for r in rows)) for v in sorted({r['variant'] for r in rows})},
                regressions={base:sum(r['choices'][base]==r['label'] and r['choices'][name]!=r['label'] for r in rows) for base in ('native_direct','literal_value_lineage','repair_persistent','feasible_prior_projection')},
                false_certain_unknown=sum(r['variant']=='unknown' and r['choices'][name]!='unclear' for r in rows),
                false_certain_no_failure=sum(r['variant']=='no_failure' and r['choices'][name]!='unclear' for r in rows))
    opmetrics={c:dict(n=sum(r['label']==c for r in operation_rows),correct=sum(r['label']==c and r['answer']['choice']==c for r in operation_rows)) for c in ('inherit','overwrite','unknown')}
    falseinherit=sum(r['label']=='unknown' and r['answer']['choice']=='inherit' for r in operation_rows)
    op_pass=sum(r['correct'] for r in opmetrics.values())/len(operation_rows)>=GATE['operation_accuracy'] and all(r['correct']/r['n']>=GATE['minimum_operation_class_accuracy'] for r in opmetrics.values()) and falseinherit<=GATE['maximum_false_inherit_unknown']
    old=metrics['old32'][PRIMARY];fresh=metrics['fresh48'][PRIMARY];original=metrics['fresh_original32'][PRIMARY]
    root_pass=(old['correct']>=28 and original['correct']>=28 and all(min(v['correct'] for v in m['by_variant'].values())>=6 and m['regressions']['native_direct']<=1 and m['false_certain_unknown']<=1 for m in (old,fresh)) and fresh['false_certain_no_failure']<=1)
    costs={group:sum(r['latency_ms'] for k,r in raw.items() if k.startswith(group+'__'))/n for group,n in (('old',32),('fresh',48))}
    result=dict(primary=PRIMARY,metrics=metrics,ownership=dict(n=len(operation_rows),classes=opmetrics,false_inherit_unknown=falseinherit,passed=op_pass),
        root_gate_passed=root_pass,fresh_confirmation_allowed=root_pass and op_pass and old['correct']>=metrics['old32']['p3_ownership']['correct'] and fresh['correct']>=metrics['fresh48']['p3_ownership']['correct'] and old['correct']+fresh['correct']>metrics['old32']['p3_ownership']['correct']+metrics['fresh48']['p3_ownership']['correct'],heldout_allowed=False,
        actual_new_calls=len(raw),mean_new_ownership_ms=costs,reused_value_and_root_calls=32*7+48*7,
        cost_scope='New ownership latency is additive to six value calls and one native-root call per episode; reused work is not free. See parent metrics for measured parent latency.',
        peak_allocated_mib=max(r['response']['measurement']['peak_vram_mb'] for r in raw.values()),
        empty_consistency_sets=sum(r['audit']['empty_consistency_set'] for r in pending),limitations=f['limitations'])
    write_jsonl(output/'scored.jsonl',scored);write_jsonl(output/'ownership_scored.jsonl',operation_rows);write_json(output/'metrics.json',result);print(json.dumps(result,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('phase',choices=('prepare','score'));p.add_argument('--root',type=Path,required=True);p.add_argument('--output',type=Path)
    a=p.parse_args()
    if a.phase=='prepare':prepare(a.root)
    else:score(a.root,a.output)


