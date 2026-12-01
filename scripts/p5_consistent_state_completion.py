"""Complete unknown property states only with matching operation and edge evidence."""
import argparse
import json
from pathlib import Path
from p3f_common import ROOT
from fa_exp.io import read_json,read_jsonl,write_json,write_jsonl,sha256_file
from p5_context_pilot import sealed_run
from p5_fixed_requests import validate
from p5_identity_survival import accepted
from p5_requirement_identity import possible_sources,GATE
from p5_operation_dataflow_v2 import accepted as accepted_op

VALUE=ROOT/'results/p5_literal_value_v1'
OPS=ROOT/'results/p5_operation_dataflow_v2'
EDGE=ROOT/'results/p5_requirement_edges_v2'
IDENTITY=ROOT/'results/p5_identity_survival_v1'
PRESENCE=ROOT/'results/p5_requirement_identity_v1/local_presence_labels.json'
PRIMARY='cross_checked_completion'


def infer(values):
    final=[row[-1] for row in values]
    if 'unclear' in final or final.count('yes')!=1:return 'unclear'
    possible=possible_sources(values[final.index('yes')])
    return possible[0] if len(possible)==1 else 'unclear'


def complete(values,operations,relations,required,mode):
    result=[list(row) for row in values];fills=[]
    for q,row in enumerate(values):
        for t,current in enumerate(row):
            if current!='unclear':continue
            op=accepted_op(operations[q][t]);proposal=None
            if op in ('value_a','value_b'):
                proposal='no' if (0 if op=='value_a' else 1)==required[q] else 'yes'
            # Always use the ORIGINAL independently read predecessor, not a
            # recursively filled value. Never infer inversion from changed alone.
            previous=row[t-1] if t else 'unclear'
            relation=accepted(relations[q][t-1]) if t else 'unclear'
            choice=None;reason=None
            if mode=='operation_only' and proposal:
                choice=proposal;reason='explicit_value_component'
            elif t and previous!='unclear':
                if mode=='relation_only' and relation=='same':
                    choice=previous;reason='same_edge'
                elif mode==PRIMARY:
                    if op=='keep' and relation=='same':choice=previous;reason='retention_and_same_edge'
                    elif proposal and ((relation=='same' and proposal==previous) or (relation=='changed' and proposal!=previous)):
                        choice=proposal;reason='explicit_value_and_consistent_edge'
            if choice:
                result[q][t]=choice;fills.append(dict(property=q,position=t,value=choice,reason=reason))
    return result,fills


def source():return {Path(__file__).name:sha256_file(__file__)}


def bank(root):
    p=read_json(root/'inputs/plan.json');validate(p);status,raw=sealed_run(root/'run')
    if status['plan_sha256']!=sha256_file(root/'inputs/plan.json') or list(raw)!=[c['trace_id'] for c in p['cases']]:raise ValueError('parent bank incomplete')
    return raw


def prepare(root):
    bank(VALUE);operations=bank(OPS);edges=bank(EDGE)
    rows=list(read_jsonl(VALUE/'comparison/decisions.jsonl'));schemas={r['trace_id']:r for r in read_json(OPS/'schemas.json')}
    pending=[]
    for row in rows:
        key=row['trace_id'];values=[[accepted(a) for a in row['matrix'][q]] for q in ('c1','c2')]
        oo=[[operations[f'{key}__c{q}__s{t:04d}']['response']['answers']['operation'] for t in (1,2,3)] for q in (1,2)]
        ee=[[edges[f'{key}__c{q}__s{t:04d}']['response']['answers']['relation'] for t in (2,3)] for q in (1,2)]
        required=[f['required'] for f in schemas[key]['fields']]
        if infer(values)!=row['choices']['literal_value_lineage']:raise ValueError('literal parent decision parity failed')
        choices=dict(native_direct=row['choices']['native_direct'],literal_value_lineage=row['choices']['literal_value_lineage'])
        audits={}
        for mode in (PRIMARY,'operation_only','relation_only'):
            updated,fills=complete(values,oo,ee,required,mode);choices[mode]=infer(updated)
            audits[mode]=dict(states=updated,fills=fills)
        pending.append(dict(trace_id=key,family=row['family'],original_states=values,choices=choices,audits=audits))
    root.mkdir(parents=True,exist_ok=False)
    paths=[VALUE/'comparison/decisions.jsonl',OPS/'schemas.json',PRESENCE,IDENTITY/'local_labels.json']
    for parent in (VALUE,OPS,EDGE):paths.extend(parent/name for name in ('inputs/plan.json','run/status.json','run/predictions.jsonl'))
    write_json(root/'freeze.json',dict(source=source(),parents={p.relative_to(ROOT).as_posix():sha256_file(p) for p in paths},primary=PRIMARY,root_gate=GATE,
        gate='Original source gate: >=28/32, each source>=6, <=1 native-correct regression, <=1 false-certain unknown; additionally no regression from I97 and >=90% correct added state fills with at least one fill. Raw single-reader presence gates are not reinterpreted as combination results.',
        rule='Only fill originally unclear states. Require original known predecessor and agreement of I96 operation/value component with I88 same/changed relation. Keep needs same; explicit value must be consistent with relation and known predecessor. Changed alone never flips a state. Do not alter known I97 states or recursively use fills as parents.',
        scope='Offline combination of already observed mechanism predictions, zero new calls. Standard evidence consistency/constraint propagation, not a new causal theorem. Correlated reader errors can agree; no coverage guarantee. Manual schema and state-episode limitation remain. Only fresh confirmation can follow a pass.'))
    write_jsonl(root/'decisions.jsonl',pending)
    write_json(root/'seal.json',dict(decisions_sha256=sha256_file(root/'decisions.jsonl'),freeze_sha256=sha256_file(root/'freeze.json'),authored_labels_read=False))
    changed=sum(r['choices'][PRIMARY]!=r['choices']['literal_value_lineage'] for r in pending)
    write_json(root/'public_action_audit.json',dict(changed_source_decisions=changed,
        parent_previously_reported_correct=24,best_possible_correct_without_scoring=min(32,24+changed),
        scope='Upper bound from a fixed previously scored parent and new public decision differences; no new labels read. This is not achieved accuracy.'))
    print(json.dumps(dict(records=len(pending),changed_source_decisions=changed,
        best_possible_correct_without_scoring=min(32,24+changed),freeze_sha256=sha256_file(root/'freeze.json'),new_calls=0)))


def score(root,output):
    f=read_json(root/'freeze.json');s=read_json(root/'seal.json')
    if f['source']!=source() or f['root_gate']!=GATE:raise ValueError('source/gate changed')
    for name,h in f['parents'].items():
        if sha256_file(ROOT/name)!=h:raise ValueError('parent changed: '+name)
    if s['decisions_sha256']!=sha256_file(root/'decisions.jsonl') or s['freeze_sha256']!=sha256_file(root/'freeze.json'):raise ValueError('seal changed')
    pending=list(read_jsonl(root/'decisions.jsonl'));labels=read_json(IDENTITY/'local_labels.json');presence=read_json(PRESENCE)
    scored=[{**r,'label':labels[r['trace_id']]['source'],'state_labels':presence[r['trace_id']]} for r in pending];metrics={};fills={}
    for mode in pending[0]['choices']:
        per={c:sum(r['label']==c and r['choices'][mode]==c for r in scored) for c in ('s0001','s0002','s0003','unclear')}
        regress={base:sum(r['choices'][base]==r['label'] and r['choices'][mode]!=r['label'] for r in scored) for base in ('native_direct','literal_value_lineage')}
        false=sum(r['label']=='unclear' and r['choices'][mode]!='unclear' for r in scored)
        metrics[mode]=dict(n=32,correct=sum(per.values()),per_class=per,regressions=regress,false_certain_unknown=false,
            passed=sum(per.values())>=GATE['root_correct'] and min(per.values())>=GATE['root_per_class'] and regress['native_direct']<=GATE['regressions_from_i72_direct'] and regress['literal_value_lineage']==0 and false<=GATE['false_certain_unknown'])
        if mode in (PRIMARY,'operation_only','relation_only'):
            ff=[dict(trace_id=r['trace_id'],**v,correct=v['value']==r['state_labels'][f'c{v["property"]+1}'][v['position']]) for r in scored for v in r['audits'][mode]['fills']]
            fills[mode]=dict(n=len(ff),correct=sum(v['correct'] for v in ff),rows=ff)
    main=fills[PRIMARY];allowed=metrics[PRIMARY]['passed'] and main['n']>0 and main['correct']/main['n']>=.9
    costs={name:dict(calls=len(bank(parent)),total_ms=sum(r['latency_ms'] for r in bank(parent).values())) for name,parent in (('state',VALUE),('operation',OPS),('edge',EDGE))}
    report=dict(primary=PRIMARY,metrics=metrics,fills=fills,fresh_confirmation_allowed=allowed,heldout_allowed=False,new_calls=0,reused_executed_bank_cost=costs,scope=f['scope'])
    output.mkdir(parents=True,exist_ok=False);write_jsonl(output/'scored.jsonl',scored);write_json(output/'metrics.json',report)
    print(json.dumps({**report,'fills':{k:{a:b for a,b in v.items() if a!='rows'} for k,v in fills.items()}},indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('phase',choices=('prepare','score'));p.add_argument('--root',type=Path,required=True);p.add_argument('--output',type=Path)
    a=p.parse_args()
    if a.phase=='prepare':prepare(a.root)
    else:score(a.root,a.output)
