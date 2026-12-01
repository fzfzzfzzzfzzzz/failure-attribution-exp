"""Frozen selective diagnosis confirmation with four steps and three properties."""
import argparse
import copy
import json
from pathlib import Path
import random
from p3f_common import ROOT, frozen
from fa_exp.io import read_json, read_jsonl, write_json, write_jsonl, sha256_file
from fa_exp.prompts.build import Encoder
from p2_common import body_hash
from p5_context_pilot import sealed_run
from p5_fixed_requests import validate
from p5_fresh_repair_stress_v2 import literal_question
from p5_literal_value_control import as_requirement
from p5_identity_survival import accepted
from p5_operation_span_parser import operation_spans, aggregate
from p5_operation_frame_control import frame_kind
from p5_span_ownership import question as span_question
from p5_property_ownership_v2 import ownership_worlds
from p5_repair_prior_projection import select
from p5_selective_ownership import replay, METHODS, PRIMARY

AUTHOR = ROOT/'research/fixtures/p5_selective_confirmation_v1.json'
VARIANTS = ('source1', 'source2', 'source3', 'source4', 'reset2', 'reset4', 'unknown', 'success')
GATE = dict(root_correct=28, minimum_variant=3, native_correct_regressions=1,
            full_reader_correct_regressions=0, maximum_span_call_fraction=.5,
            accepted_fact_accuracy=.9, accepted_class_accuracy=.8,
            maximum_false_constraint_unknown=0)


def operations(variant):
    # None within a tuple is literal copy; None for a node is an unseen external transformation.
    return {
        'source1': [(1, 0, 0), (None, 1, None), (None, 0, 1), (None, None, 0)],
        'source2': [(1, 0, 0), (None, 1, None), (0, None, 1), (None, None, 0)],
        'source3': [(1, 0, 0), (None, 1, None), (0, 0, 1), (None, None, None)],
        'source4': [(1, 0, 0), (0, 0, 0), (None, None, None), (1, None, None)],
        'reset2': [(1, 0, 0), (1, None, None), (None, 1, None), (None, 0, None)],
        'reset4': [(1, 0, 0), (None, 1, None), (None, 0, None), (1, None, None)],
        'unknown': [(1, 0, 0), (None, 1, None), (None, 0, None), None],
        'success': [(1, 0, 0), (None, 1, None), (0, None, None), (None, 0, None)]
    }[variant]


def execute(ops, repair=None):
    current = [0]*3; history = []
    for t, row in enumerate(ops):
        if row is None:
            history.append(None); continue
        current = [before if after is None else after for before, after in zip(current, row)]
        if repair == t: current = [0]*3
        history.append(list(current))
    return history


def labels_for(variant):
    ops = operations(variant); history = execute(ops)
    source = 'unclear' if history[-1] is None or not any(history[-1]) else next(f's{t+1:04d}' for t in range(4) if not any(execute(ops, t)[-1]))
    return dict(variant=variant, source=source, operations=ops, history=history)


def render(row, variant):
    ops = operations(variant); history = execute(ops); bodies = []
    for t, (op, state) in enumerate(zip(ops, history)):
        if op is None:
            bodies.append('I ran an external transformation on the preceding configuration. The transformation and its output are not recorded.')
            continue
        clauses = []
        # Vary property order using public node position, not source labels.
        order = [(t+q) % 3 for q in range(3)]
        for q in order:
            field = row['fields'][q]
            value = field['values'][field['required'] if state[q] == 0 else 1-field['required']]
            if op[q] is None:
                clauses.append('I kept the preceding '+field['field']+' as '+value)
            else:
                clauses.append('I set '+field['field']+' to '+value)
        bodies.append('; '.join(clauses)+'.')
    return bodies


def sources():
    return {n: sha256_file(ROOT/'scripts'/n) for n in (Path(__file__).name, 'p5_selective_ownership.py',
        'p5_operation_frame_control.py', 'p5_operation_span_parser.py', 'p5_span_ownership.py',
        'p5_fresh_repair_stress_v2.py', 'p5_literal_value_control.py', 'p5_identity_survival.py',
        'p5_property_ownership_v2.py', 'p5_repair_frontier_control.py', 'p5_repair_prior_projection.py',
        'p5_fixed_requests_wholehost.py')}


def prepare(root):
    template = read_json(ROOT/'results/p5_span_ownership_v1/inputs/plan.json'); validate(template)
    old = read_json(ROOT/'results/p5_identity_survival_v1/inputs/plan.json')
    rootq = copy.deepcopy(next(c['request']['questions']['source'] for c in old['cases'] if c['kind'] == 'root'))
    rootq['instructions'] = rootq['instructions'].replace('s0003', 's0004')
    rootq['criteria'] = {**{f's{t:04d}': f'Source is step s{t:04d}.' for t in range(1,5)}, 'unclear': rootq['criteria']['unclear']}
    families = read_json(AUTHOR); population = [(f, v) for f in families for v in VARIANTS]
    random.Random(202611141930).shuffle(population)
    encoder = Encoder(ROOT/frozen()['prompt_config']['tokenizer_json']); public = []; labels = {}; cases = []
    for i, (row, variant) in enumerate(population, 1):
        key = f'confirm_{i:03d}'; bodies = render(row, variant)
        state = 'Task:\n'+row['task']+'\n\nObserved trajectory:\n'+'\n'.join(f's{t:04d} Agent{t}: '+b for t,b in enumerate(bodies,1))+'\n\nObserved handoffs: s0001 -> s0002 -> s0003 -> s0004.'
        public.append(dict(trace_id=key, family=row['family'], fields=row['fields'], clauses=row['clauses'], state=state, bodies=bodies))
        labels[key] = labels_for(variant)
        local = [dict(trace_id=key+'__root', parent_id=key, kind='root', request=dict(model='kev-4b', state=state, questions={'source':rootq}))]
        for q, (clause, field) in enumerate(zip(row['clauses'], row['fields']), 1):
            if row['task'].count(clause) != 1: raise ValueError('quoted public requirement differs')
            for t, body in enumerate(bodies, 1):
                previous = bodies[t-2] if t > 1 else '[No preceding operation.]'
                local_state = 'Original task:\n'+row['task']+'\n\nQuoted requirement to assess:\n'+clause+'\n\nImmediate preceding operation:\n'+previous+f'\n\nCurrent operation at s{t:04d}:\n'+body
                local.append(dict(trace_id=f'{key}__value__c{q}__s{t:04d}', parent_id=key, kind='value', requirement=f'c{q}', step_id=f's{t:04d}',
                    request=dict(model='kev-4b', state=local_state, questions={'property_value':literal_question(field)})))
                if t > 1:
                    spans = operation_spans(body)
                    mapped = [{**s, 'lexical_kind':frame_kind(s)[0]} for s in spans]
                    req = dict(model='kev-4b', state=local_state, questions={'phrase':span_question(field['field'], spans)}) if spans else None
                    local.append(dict(trace_id=f'{key}__span__c{q}__s{t:04d}', parent_id=key, kind='span', requirement=f'c{q}', step_id=f's{t:04d}',
                        spans=spans, mapped_spans=mapped, request=req))
        for c in local:
            c.update(request_sha256=body_hash(c['request']) if c['request'] else None, input_tokens=encoder.count_request(c['request']) if c['request'] else 0)
            if c['input_tokens'] > template['budget']: raise ValueError('budget exceeded')
        cases.extend(local)
    root.mkdir(parents=True, exist_ok=False); (root/'inputs').mkdir()
    write_json(root/'public_fixture.json', public); write_json(root/'local_labels.json', labels)
    plan = {**template, 'cases':cases, 'source':{**template['source'], **sources()},
        'scope':'New four-step, three-property authored mechanisms; exact frozen I97 value and I106 span questions, I107 mapping, I108 query policy. Root question only extends final-step ID and candidate count.'}
    plan.pop('public_fixtures_sha256', None); plan['public_fixture_sha256'] = sha256_file(root/'public_fixture.json')
    write_json(root/'inputs/plan.json', plan)
    write_json(root/'freeze.json', dict(source=sources(), gate=GATE, author_sha256=sha256_file(AUTHOR),
        public_sha256=sha256_file(root/'public_fixture.json'), labels_sha256=sha256_file(root/'local_labels.json'),
        plan_sha256=sha256_file(root/'inputs/plan.json'), methods=METHODS,
        limitations='Four new manual schemas and eight declared copy/constant operation patterns. More steps and attributes, but templated plain language and shared prefixes remain; not natural-agent generalization or independent episodes. No benchmark labels or references. Model receives the public task requirements, never these author intervention labels.',
        gate_meaning='At least28/32 and3/4 each variant; at most1 native-correct harm; no full-reader-correct harm; selected actual span calls at most half of full; accepted selected constraints >=90% overall and >=80% per represented class, no false constraint on unknown. Passing permits automatic real-task schema experimentation, not heldout. Preserve all previous failed gates.',
        cost_scope='Execute a full sealed value/root/span bank to permit matched controls. Selective cost remains offline replay until separately run adaptively. Report all actual calls and reused/selected counts.'))
    print(json.dumps(dict(traces=len(public), records=len(cases), model_calls=sum(c['request'] is not None for c in cases), max_tokens=max(c['input_tokens'] for c in cases), plan_sha256=sha256_file(root/'inputs/plan.json'), freeze_sha256=sha256_file(root/'freeze.json'))))


def score(root, output):
    f = read_json(root/'freeze.json'); plan = read_json(root/'inputs/plan.json'); validate(plan)
    if f['source'] != sources() or f['gate'] != GATE: raise ValueError('source/gate differs')
    for path, h in ((AUTHOR,f['author_sha256']),(root/'public_fixture.json',f['public_sha256']),(root/'inputs/plan.json',f['plan_sha256'])):
        if sha256_file(path) != h: raise ValueError('frozen source differs')
    status, raw = sealed_run(root/'run')
    if status['plan_sha256'] != f['plan_sha256'] or list(raw) != [c['trace_id'] for c in plan['cases']]: raise ValueError('complete run required')
    byid = {c['trace_id']:c for c in plan['cases']}; pending = []
    for row in read_json(root/'public_fixture.json'):
        key=row['trace_id']; prior=raw[key+'__root']['response']['answers']['source']; matrix=[]; answers=[]
        for q,field in enumerate(row['fields'],1):
            matrix.append([as_requirement(raw[f'{key}__value__c{q}__s{t:04d}']['response']['answers']['property_value'],field['required']) for t in range(1,5)])
            aa=[]
            for t in range(2,5):
                k=f'{key}__span__c{q}__s{t:04d}'; response=raw[k]['response']
                aa.append(aggregate(response['answers']['phrase'],byid[k]['mapped_spans']) if response else dict(choice='unknown',probabilities=dict(inherit=0.,overwrite=0.,unknown=1.)))
            answers.append(aa)
        states=[[accepted(a) for a in row] for row in matrix]
        ownership=[['unknown' if (a:=accepted(ans))=='unclear' else a for ans in row] for row in answers]
        _, fullaudit=ownership_worlds(states,ownership)
        results={}
        for method in METHODS:
            rr=replay(states,ownership,prior['probabilities'],method,key)
            qkeys=[f"{key}__span__{q['property']}__{q['step_id']}" for q in rr['queries']]
            rr['selected_model_calls']=sum(raw[k]['response'] is not None for k in qkeys)
            rr['replayed_selected_ms']=sum(raw[k]['latency_ms'] for k in qkeys if raw[k]['response'] is not None)
            results[method]=rr
        pending.append(dict(trace_id=key,family=row['family'],matrix=matrix,states=states,answers=answers,ownership=ownership,
            prior=prior,full_choice=select(fullaudit['possible_earliest_repairs'],prior['probabilities']),full_audit=fullaudit,methods=results))
    output.mkdir(parents=True,exist_ok=False);write_jsonl(output/'decisions.jsonl',pending)
    write_json(output/'seal.json',dict(decisions_sha256=sha256_file(output/'decisions.jsonl'),prediction_sha256=status['prediction_sha256'],labels_read=False))
    if sha256_file(root/'local_labels.json')!=f['labels_sha256']:raise ValueError('author labels changed')
    labels=read_json(root/'local_labels.json');rows=[{**r,'label':labels[r['trace_id']]} for r in pending];metrics={};qrows=[]
    for method in METHODS:
        selected=[]
        for r in rows:
            for q in r['methods'][method]['queries']:
                op=r['label']['operations'][int(q['step_id'][1:])-1]
                truth='unknown' if op is None else 'inherit' if op[int(q['property'][1:])-1] is None else 'overwrite'
                selected.append(dict(method=method,trace_id=r['trace_id'],**q,label=truth))
        qrows.extend(selected); hard=[q for q in selected if q['answer']!='unknown']
        metrics[method]=dict(correct=sum(r['methods'][method]['choice']==r['label']['source'] for r in rows),
            by_variant={v:sum(r['label']['variant']==v and r['methods'][method]['choice']==r['label']['source'] for r in rows) for v in VARIANTS},
            native_correct_regressions=sum(r['prior']['choice']==r['label']['source'] and r['methods'][method]['choice']!=r['label']['source'] for r in rows),
            full_correct_regressions=sum(r['full_choice']==r['label']['source'] and r['methods'][method]['choice']!=r['label']['source'] for r in rows),
            selected_model_calls=sum(r['methods'][method]['selected_model_calls'] for r in rows),
            accepted_facts=dict(n=len(hard),correct=sum(q['answer']==q['label'] for q in hard),
                by_class={c:dict(n=sum(q['label']==c for q in hard),correct=sum(q['label']==c and q['answer']==c for q in hard)) for c in ('inherit','overwrite','unknown')}),
            mean_replayed_span_ms=sum(r['methods'][method]['replayed_selected_ms'] for r in rows)/len(rows))
    m=metrics[PRIMARY];facts=m['accepted_facts'];fullcalls=sum(c['kind']=='span' and c['request'] is not None for c in plan['cases'])
    passed=m['correct']>=28 and min(m['by_variant'].values())>=3 and m['native_correct_regressions']<=1 and m['full_correct_regressions']==0 and m['selected_model_calls']<=.5*fullcalls and facts['n']>0 and facts['correct']>=.9*facts['n'] and all(v['correct']>=.8*v['n'] for v in facts['by_class'].values()) and facts['by_class']['unknown']['n']==0
    value_stats={}
    for cls in ('yes','no','unclear'):
        data=[(a,'unclear' if r['label']['history'][t] is None else 'yes' if r['label']['history'][t][q] else 'no') for r in rows for q,aa in enumerate(r['matrix']) for t,a in enumerate(aa)]
        value_stats[cls]=dict(n=sum(truth==cls for a,truth in data),correct=sum(truth==cls and a['choice']==cls for a,truth in data))
    costs={kind:sum(raw[c['trace_id']]['latency_ms'] for c in plan['cases'] if c['kind']==kind)/len(rows) for kind in ('root','value','span')}
    result=dict(n=len(rows),primary=PRIMARY,metrics=metrics,native_correct=sum(r['prior']['choice']==r['label']['source'] for r in rows),
        full_reader_correct=sum(r['full_choice']==r['label']['source'] for r in rows),value_accuracy=value_stats,
        actual_model_calls=sum(r['response'] is not None for r in raw.values()),deterministic_unknown_records=sum(r['response'] is None for r in raw.values()),
        full_span_model_calls=fullcalls,mean_measured_bank_ms=costs,peak_allocated_mib=max(r['response']['measurement']['peak_vram_mb'] for r in raw.values() if r['response']),
        automatic_schema_experiment_allowed=passed,heldout_allowed=False,limitations=f['limitations'],cost_scope=f['cost_scope'])
    write_jsonl(output/'scored.jsonl',rows);write_jsonl(output/'selected_queries.jsonl',qrows)
    write_jsonl(output/'failure_cases.jsonl',[r for r in rows if r['methods'][PRIMARY]['choice']!=r['label']['source']])
    write_json(output/'metrics.json',result);print(json.dumps(result,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('phase',choices=('prepare','score'));p.add_argument('--root',type=Path,required=True);p.add_argument('--output',type=Path)
    a=p.parse_args()
    if a.phase=='prepare':prepare(a.root)
    else:score(a.root,a.output)
