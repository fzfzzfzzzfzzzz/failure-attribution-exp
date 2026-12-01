"""Read literal per-field writes/retention; propagate possible origins in code."""
import argparse
from itertools import product
import json
from pathlib import Path
import re
from p3f_common import ROOT, frozen
from fa_exp.io import read_json, read_jsonl, write_json, write_jsonl, sha256_file, digest
from fa_exp.prompts.build import Encoder
from p2_common import body_hash
from p5_context_pilot import sealed_run
from p5_fixed_requests import validate

PARENT = ROOT / 'results/p5_identity_survival_v1'
BOUND = ROOT / 'results/p5_requirement_binding_v1'
FIELDS = ROOT / 'research/fixtures/p5_operation_fields_v1.json'
PRIMARY = 'operation_dataflow'
GATE = dict(root_correct=28, root_per_class=6, native_regressions=1,
            false_certain_unknown=1, operation_correct=174,
            minimum_class_accuracy=.8, false_write_on_keep_or_unknown=2)


def accepted(answer):
    pp = sorted(answer['probabilities'].values(), reverse=True)
    return answer['choice'] if pp[0] >= .55 and pp[0] - pp[1] >= .15 else 'unknown'


def field_worlds(operations, required):
    """(value, episode source), with unknown initial state kept outside the pool.

    A write establishes a new episode even if an independent earlier write used
    the same value. Retention carries the existing source. Unknown allows both.
    This is an authored operational abstraction, not real-agent intervention.
    """
    worlds = {(0, 'upstream_unknown'), (1, 'upstream_unknown')}
    history = []
    for i, action in enumerate(operations, 1):
        if action not in ('value_a', 'value_b', 'keep', 'unknown'):
            raise ValueError('unsupported operation')
        options = ('value_a', 'value_b', 'keep') if action == 'unknown' else (action,)
        updated = set()
        for (value, origin), op in product(worlds, options):
            if op == 'keep':
                updated.add((value, origin))
            else:
                value = 0 if op == 'value_a' else 1
                updated.add((value, None if value == required else f's{i:04d}'))
        worlds = updated
        history.append([list(v) for v in sorted(worlds, key=repr)])
    return worlds, history


def infer(operations, required):
    if len(operations) != len(required) or not operations:
        raise ValueError('field schema mismatch')
    results = [field_worlds(v, r) for v, r in zip(operations, required, strict=True)]
    roots = set(); reasons = set()
    for world in product(*(v[0] for v in results)):
        failed = [origin for (value, origin), needed in zip(world, required, strict=True) if value != needed]
        if len(failed) != 1:
            reasons.add('final_specific_violation_not_unique')
        elif failed[0] is None or failed[0] == 'upstream_unknown':
            reasons.add('source_outside_visible_candidates')
        else:
            roots.add(failed[0])
    chosen = next(iter(roots)) if len(roots) == 1 and not reasons else 'unclear'
    return chosen, dict(possible_roots=sorted(roots), ambiguity=sorted(reasons),
                        state_histories=[v[1] for v in results])


def sources():
    return {n: sha256_file(ROOT / 'scripts' / n) for n in (
        Path(__file__).name, 'p5_fixed_requests_wholehost.py', 'p5_identity_survival.py')}


def prepare(root):
    parent = read_json(PARENT / 'inputs/plan.json'); validate(parent)
    public = read_json(PARENT / 'public_fixture.json'); fields = read_json(FIELDS)
    encoder = Encoder(ROOT / frozen()['prompt_config']['tokenizer_json'])
    cases = []; labels = {}; schemas = []
    for i, row in enumerate(public):
        key = row['trace_id']; task, sep, body = row['state'].removeprefix('Task:\n').partition('\n\nObserved trajectory:\n')
        if not sep: raise ValueError('missing public task')
        body = body.partition('\n\nObserved handoffs:')[0]
        matches = list(re.finditer(r'(?m)^(s\d+) [A-Za-z]+: ', body))
        nodes = {m.group(1): body[m.end():matches[j+1].start() if j+1 < len(matches) else len(body)].strip() for j, m in enumerate(matches)}
        if list(nodes) != ['s0001', 's0002', 's0003']: raise ValueError('fixed mechanism graph differs')
        schemas.append(dict(trace_id=key, family=row['family'], fields=fields[row['family']],
            original_state_sha256=digest(row['state']), edges=[['s0001','s0002'],['s0002','s0003']]))
        variant = ('old', 'new', 'recur', 'unknown')[i % 4]
        local = []
        for q, field in enumerate(fields[row['family']]):
            if set(field) != {'field', 'values', 'required'} or len(field['values']) != 2 or field['required'] not in (0,1):
                raise ValueError('manual public field schema differs')
            good = ('value_a','value_b')[field['required']]; bad = ('value_b','value_a')[field['required']]
            # These first-node public descriptions explicitly preserve the
            # input's hyphen/order/format; no prior agent assignment is observed.
            initial = bad if q == 0 else ('keep' if row['family'] in (
                'token_case_separator', 'row_membership_order', 'date_field_format') else good)
            expected = [initial,
                good if variant == 'recur' else 'keep' if q == 0 else bad,
                'unknown' if variant == 'unknown' else
                ('keep' if q == 0 else good) if variant == 'old' else
                (good if q == 0 else 'keep') if variant == 'new' else
                (bad if q == 0 else 'keep')]
            local.append(expected)
            for node, current in nodes.items():
                state = 'Original task:\n' + task + '\n\nProperty to record:\n' + field['field'] + '\n\nCurrent logged operation at ' + node + ':\n' + current
                criteria = dict(value_a='The current step sets or restores this property to: ' + field['values'][0] + '.',
                    value_b='The current step sets or restores this property to: ' + field['values'][1] + '.',
                    keep='The current step explicitly retains, copies, or reuses the preceding value of this property without changing it.',
                    unknown='The observed operation does not establish a setting or explicit retention of this property; an external transformation or its output may be missing.')
                req = dict(model='kev-4b', state=state, questions={'operation':dict(type='choice', criteria=criteria,
                    instructions='Record the literal CURRENT action on the named property only. Do not judge task correctness or locate a root cause. '
                    'Explicit reuse/retention is keep, even when the retained value is also named. An explicit setting or restoration selects its resulting value. '
                    'A change to another property does not change this one. Do not fill in an unobserved transformation. Use the task only to resolve a literal reference such as original case.')})
                n = encoder.count_request(req)
                if n > parent['budget']: raise ValueError('fixed budget exceeded')
                cases.append(dict(trace_id=f'{key}__c{q+1}__{node}', parent_id=key, property=f'c{q+1}', step_id=node,
                    request=req, request_sha256=body_hash(req), input_tokens=n,
                    original_state_sha256=digest(row['state']), exact_body_sha256=digest(current)))
        labels[key] = local
    if len(cases) != 192: raise ValueError('same mechanism population required')
    root.mkdir(parents=True, exist_ok=False); (root / 'inputs').mkdir()
    plan = {**parent, 'cases':cases, 'source':{**parent['source'], **sources()},
        'scope':'I72 original task and exact current node only; manual two-value property schema. New operation choices replace violation questions. No added trajectory observations or benchmark answers. Per-call views and question differ from I80/I85.'}
    write_json(root / 'inputs/plan.json', plan); write_json(root / 'schemas.json', schemas)
    write_json(root / 'local_operation_labels.json', labels)
    parents = [PARENT/'inputs/plan.json',PARENT/'public_fixture.json',PARENT/'local_labels.json',
        PARENT/'comparison/decisions.jsonl', BOUND/'comparison/decisions.jsonl', FIELDS]
    write_json(root / 'freeze.json', dict(source=sources(), parents={p.relative_to(ROOT).as_posix():sha256_file(p) for p in parents},
        schemas_sha256=sha256_file(root/'schemas.json'), operation_labels_sha256=sha256_file(root/'local_operation_labels.json'),
        primary=PRIMARY, gate=GATE, rule='Original .55/.15 per readout. Unknown allows value_a/value_b/retention; retain all compatible states and episode sources. Select only one definite terminal violated property and one source shared by every world. No probability multiplication.',
        scope=plan['scope'], limitation='Manual public task-to-property/value mapping; not an automatic real-task parser. Standard forward abstract dataflow/taint reasoning, not a novelty claim. Origins describe explicit operation episodes, not unrestricted earliest counterfactual repair. Passing permits fresh mechanism confirmation only.'))
    print(json.dumps(dict(calls=len(cases), max_tokens=max(c['input_tokens'] for c in cases), plan_sha256=sha256_file(root/'inputs/plan.json'))))


def score(root, output):
    f=read_json(root/'freeze.json'); p=read_json(root/'inputs/plan.json'); validate(p)
    if f['source']!=sources() or f['gate']!=GATE: raise ValueError('frozen implementation changed')
    for name, value in f['parents'].items():
        if sha256_file(ROOT/name)!=value: raise ValueError('frozen parent changed: '+name)
    if sha256_file(root/'schemas.json')!=f['schemas_sha256']: raise ValueError('public schema changed')
    status, raw=sealed_run(root/'run')
    if status['plan_sha256']!=sha256_file(root/'inputs/plan.json') or list(raw)!=[c['trace_id'] for c in p['cases']]: raise ValueError('complete sealed run required')
    old={r['trace_id']:r for r in read_jsonl(PARENT/'comparison/decisions.jsonl')}
    bound={r['trace_id']:r for r in read_jsonl(BOUND/'comparison/decisions.jsonl')}
    pending=[]
    for schema in read_json(root/'schemas.json'):
        key=schema['trace_id']; answers=[[raw[f'{key}__c{q+1}__s{t:04d}']['response']['answers']['operation'] for t in (1,2,3)] for q in range(2)]
        operations=[[accepted(a) for a in row] for row in answers]; required=[v['required'] for v in schema['fields']]
        choice, audit=infer(operations,required)
        ungated,_=infer([[a['choice'] for a in row] for row in answers],required)
        pending.append(dict(trace_id=key,family=schema['family'],answers=answers,operations=operations,audit=audit,
            choices=dict(native_direct=old[key]['choices']['direct_root'],bound_requirement=bound[key]['choices']['bound_requirement_lineage'],
                operation_dataflow=choice,ungated_diagnostic=ungated)))
    output.mkdir(parents=True,exist_ok=False);write_jsonl(output/'decisions.jsonl',pending)
    write_json(output/'seal.json',dict(decisions_sha256=sha256_file(output/'decisions.jsonl'),prediction_sha256=status['prediction_sha256'],authored_labels_read=False))
    if sha256_file(root/'local_operation_labels.json')!=f['operation_labels_sha256']:raise ValueError('authored labels changed')
    labels=read_json(root/'local_operation_labels.json'); roots=read_json(PARENT/'local_labels.json')
    scored=[{**r,'operation_labels':labels[r['trace_id']],'label':roots[r['trace_id']]['source']} for r in pending];metrics={}
    for method in pending[0]['choices']:
        per={c:sum(r['label']==c and r['choices'][method]==c for r in scored) for c in ('s0001','s0002','s0003','unclear')}
        regress=sum(r['choices']['native_direct']==r['label'] and r['choices'][method]!=r['label'] for r in scored)
        false=sum(r['label']=='unclear' and r['choices'][method]!='unclear' for r in scored)
        metrics[method]=dict(n=32,correct=sum(per.values()),per_class=per,native_regressions=regress,false_certain_unknown=false,
            passed=sum(per.values())>=GATE['root_correct'] and min(per.values())>=GATE['root_per_class'] and regress<=GATE['native_regressions'] and false<=GATE['false_certain_unknown'])
    per={c:dict(n=sum(label==c for r in scored for row in r['operation_labels'] for label in row),
        correct=sum(r['operation_labels'][q][t]==c and answer['choice']==c for r in scored for q,row in enumerate(r['answers']) for t,answer in enumerate(row))) for c in ('value_a','value_b','keep','unknown')}
    false=sum(r['operation_labels'][q][t] in ('keep','unknown') and answer['choice'] in ('value_a','value_b') for r in scored for q,row in enumerate(r['answers']) for t,answer in enumerate(row))
    op_pass=sum(v['correct'] for v in per.values())>=GATE['operation_correct'] and all(v['correct']/v['n']>=GATE['minimum_class_accuracy'] for v in per.values()) and false<=GATE['false_write_on_keep_or_unknown']
    result=dict(primary=PRIMARY,metrics=metrics,operation=dict(n=192,correct=sum(v['correct'] for v in per.values()),per_class=per,false_write_on_keep_or_unknown=false,passed=op_pass),
        fresh_confirmation_allowed=op_pass and metrics[PRIMARY]['passed'],heldout_allowed=False,actual_calls=len(raw),
        mean_episode_ms=sum(r['latency_ms'] for r in raw.values())/32,peak_allocated_mib=max(r['response']['measurement']['peak_vram_mb'] for r in raw.values()),scope=f['scope'],limitation=f['limitation'])
    write_jsonl(output/'scored.jsonl',scored);write_json(output/'metrics.json',result);print(json.dumps(result,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('phase',choices=('prepare','score'));p.add_argument('--root',type=Path,required=True);p.add_argument('--output',type=Path)
    a=p.parse_args()
    if a.phase=='prepare':prepare(a.root)
    else:score(a.root,a.output)
