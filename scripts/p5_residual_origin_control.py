"""Selective source verification of frozen prefix-consensus residual proposals."""
import argparse
import json
from pathlib import Path
import time
from p3f_common import ROOT, frozen
from fa_exp.io import read_json, read_jsonl, write_json, write_jsonl, sha256_file, digest
from fa_exp.prompts.build import Encoder
from p2_common import body_hash
from p5_context_pilot import sealed_run
from p5_fixed_requests import validate as nv
from p5_prefix_run import validate as qv
from p5_scoped_prefix_control import audit as budget_audit

PARENT=ROOT/'results/p5_prefix_consensus_v1/comparison'
FEATURES=ROOT/'results/p5_transport_v1/features'
COMPONENT=ROOT/'results/p5_scoped_prefix_v1/comparison/metrics.json'
PRIMARY='strict_graph_verified'


def sources():
    return {n:sha256_file(ROOT/'scripts'/n) for n in (Path(__file__).name,
        'p5_scoped_prefix_control.py','p5_reasoning_prompt_scoped.py','p5_scoped_prefix_engine.py',
        'serve_qwen_scoped.py','p5_prefix_run_scoped.py')}


def upstream(row, challenger):
    observed=set(row['observed_nodes'])
    earlier=sorted(n for n in observed if n<challenger)
    if challenger not in observed or not earlier:return None,False
    previous=earlier[-1]
    incoming={e['source'] for e in row['edges'] if e['accepted'] and e['target']==challenger and e['source'] in observed}
    if incoming and incoming!={previous}:
        raise ValueError('This frozen control requires paired nearest and credible parent; do not silently drop another parent')
    return previous,bool(incoming)


def decisions(row, old, record, native=None, thinking=None):
    base=row['base_answer']['choice'];strict=old['selected']['strict_text_local_position']
    proposal=old['selected']['consensus'];eligible=record is not None
    guard=eligible and native!='unclear' and native is not None and thinking=='introduced'
    edge=eligible and record['credible_parent']
    select=lambda accept: proposal if strict==base and accept else strict
    return dict(p3_kev=base,strict_text_local_position=strict,
        original_strict_then_consensus=old['selected']['strict_then_consensus'],
        strict_edge_gate=select(edge),strict_verified_without_edge=select(guard),
        strict_graph_verified=select(edge and guard),
        strict_native_origin=select(edge and native=='introduced'),
        strict_scoped_origin_unguarded=select(edge and thinking=='introduced'))


def prepare(root):
    if not read_json(COMPONENT)['development_control_allowed']:raise ValueError('scoped origin component did not pass')
    root.mkdir(parents=True,exist_ok=False)
    parents={};plans={};encoder=Encoder(ROOT/frozen()['prompt_config']['tokenizer_json'])
    question=read_json(ROOT/'results/p5_origin_confirmation_v1/qwen_inputs/plan.json')['cases'][0]['request']['questions']['decisive_step']
    nt=read_json(ROOT/'results/p5_origin_confirmation_v1/native_inputs/plan.json')
    qt=read_json(ROOT/'results/p5_scoped_prefix_v1/inputs/plan.json')
    for split in ('train','dev'):
        feature_path=FEATURES/f'{split}_features.jsonl';old_path=PARENT/f'{split}_decisions.jsonl'
        rows=list(read_jsonl(feature_path));old={r['trace_id']:r for r in read_jsonl(old_path)}
        if split=='train':
            view_path=FEATURES/'train_public_views.jsonl'
            views={r['trace_id']:r['path_request'] for r in read_jsonl(view_path)}
        else:
            view_path=ROOT/'results/p5_root_prefix_control_v1/inputs/plan.json'
            views={c['original_id']:c['request'] for c in read_json(view_path)['cases']}
        for path in (feature_path,old_path,view_path):parents[str(path.relative_to(ROOT))]=sha256_file(path)
        nc=[];qc=[];review=[];parity=[]
        for row in rows:
            key=row['trace_id'];o=old[key]['selected'];base=row['base_answer']['choice']
            selected=o['consensus'];request=views.get(key)
            residual=o['strict_text_local_position']==base and selected!=base
            previous,edge=upstream(row,selected) if residual else (None,False)
            if residual and row['route']!='review':raise ValueError('parent changed routing')
            if previous is not None:
                if request is None:raise ValueError('visible source comparison has no state')
                if digest(request['state'])!=row['state_sha256']:raise ValueError('original path state changed')
                q={**question,'instructions':question['instructions'].replace('s0002 relative to s0001',f'{selected} relative to {previous}')}
                nr=dict(model='kev-4b',state=request['state'],questions={'error_origin':q})
                qr=dict(model='qwen3.5-4b:think',state=request['state'],questions={'decisive_step':q})
                tokens=encoder.count_request(nr)
                if tokens>4096:raise ValueError('fixed state exceeds native budget; no truncation')
                record=dict(trace_id=key,challenger=selected,previous=previous,credible_parent=edge,state_sha256=__import__('hashlib').sha256(request['state'].encode()).hexdigest())
                review.append(record)
                nc.append(dict(trace_id=key,request=nr,request_sha256=body_hash(nr),input_tokens=tokens))
                qc.append(dict(trace_id=key+'__think',original_id=key,mode='think',request=qr,request_sha256=body_hash(qr)))
            parity.append(dict(trace_id=key,pool=row['pool'],route=row['route'],residual=residual,
                challenger=selected,previous=previous,credible_parent=edge,request_state_unchanged=previous is None or nr['state']==request['state']))
        np={**nt,'cases':nc,'source':{**nt['source'],**sources()},'split':split}
        qp={**qt,'cases':qc,'source':{**qt['source'],**sources()},'split':split,
            'primary':PRIMARY,
            'scope':'Frozen residual source verification. Unchanged path state; original four-class origin criterion with queried IDs substituted. Scoped framing,4096 total,1024 thoughts.'}
        np.pop('public_fixture_sha256',None);qp.pop('public_fixture_sha256',None)
        for folder,p in [(f'{split}_native_inputs',np),(f'{split}_qwen_draft',qp)]:
            target=root/folder;target.mkdir();write_json(target/('plan.json' if 'native' in folder else 'draft_plan.json'),p)
        write_json(root/f'{split}_eligibility.json',dict(records=review,parity=parity))
        plans[split]=dict(native_calls=len(nc),thinking_calls=len(qc),credible_parent_calls=sum(r['credible_parent'] for r in review),full_denominator=len(rows))
    write_json(root/'freeze.json',dict(source=sources(),parents=parents,component_sha256=sha256_file(COMPONENT),primary=PRIMARY,
        eligibility={s:sha256_file(root/f'{s}_eligibility.json') for s in ('train','dev')},
        rule='Keep strict local+position replacements. For its residual unanimous-prefix proposals, require a visible immediate credible predecessor, native origin not unclear, and scoped fixed1024 origin introduced. The original proposal .55/.15 gate remains. No new probability threshold. Missing predecessor or invalid output abstains.',
        training_gate='Calibration primary Step strictly above strict control, Joint nonlower; internal validation Step/Joint nonlower. Zero additional strict-correct regressions in each partition. This is a new verifier protocol, not retroactive passage of I74.',
        development_gate='Only after train gate, primary Step strictly above strict control and base, Joint nonlower and zero base-correct harm; at least as accurate as edge-only and no-edge verifier controls. A separate heldout plan is required after passing.',
        cost='Report full measured parent thought bank and all new verification controls; hypothetical conditional deployment savings are not measured latency.',
        scope='Known verification and dependency filtering on repeatedly used splits. Not a novel graph algorithm, causal identification or blind confirmation. No changed candidates, path text, model weights, benchmark labels or reference answers as inputs.',plans=plans))
    print(json.dumps(dict(plans=plans,freeze_sha256=sha256_file(root/'freeze.json')),indent=2))


def check(root):
    f=read_json(root/'freeze.json')
    if sources()!=f['source'] or sha256_file(COMPONENT)!=f['component_sha256']:raise ValueError('frozen source/component changed')
    for name,h in f['parents'].items():
        if sha256_file(ROOT/name)!=h:raise ValueError('parent changed: '+name)
    for s,h in f['eligibility'].items():
        if sha256_file(root/f'{s}_eligibility.json')!=h:raise ValueError('frozen eligibility changed')
    return f


def activate_dev(root,output):
    check(root)
    if not read_json(root/'train_comparison/metrics.json')['development_allowed']:raise ValueError('training gate failed')
    output.mkdir(parents=True,exist_ok=False)
    write_json(output/'activation.json',dict(training_metrics_sha256=sha256_file(root/'train_comparison/metrics.json'),
        freeze_sha256=sha256_file(root/'freeze.json'),development_allowed=True))
    print('development_activated')


def score(root,split,output):
    from prepare_p3_pilot import selected_labels
    from p5_transport_calibrate import evaluate
    f=check(root)
    if split=='dev':
        a=read_json(root/'dev_activation/activation.json')
        if not read_json(root/'train_comparison/metrics.json')['development_allowed'] or a['training_metrics_sha256']!=sha256_file(root/'train_comparison/metrics.json'):raise ValueError('unactivated development')
    raw={};seals={};cost={}
    for name,validator in [('native',nv),('qwen',qv)]:
        path=root/f'{split}_{name}_inputs/plan.json';p=read_json(path);validator(p)
        status,records=sealed_run(root/f'{split}_{name}_run')
        if status['plan_sha256']!=sha256_file(path) or list(records)!=[c['trace_id'] for c in p['cases']]:raise ValueError('complete sealed run required')
        raw[name]=records;seals[name]=status['prediction_sha256'];cost[name]=dict(calls=len(records),total_ms=sum(r['latency_ms'] for r in records.values()),
            peak_allocated_mib=max(r['response']['measurement']['peak_vram_mb'] for r in records.values()))
    rows=list(read_jsonl(FEATURES/f'{split}_features.jsonl'));old={r['trace_id']:r for r in read_jsonl(PARENT/f'{split}_decisions.jsonl')}
    eligibility={r['trace_id']:r for r in read_json(root/f'{split}_eligibility.json')['records']};pending=[]
    for row in rows:
        start=time.perf_counter_ns();key=row['trace_id'];n=t=None
        if key in eligibility:
            n=raw['native'][key]['response']['answers']['error_origin']['choice'];r=raw['qwen'][key+'__think']['response']
            t=r['answers']['decisive_step']['choice'] if r['valid_output'] else None
        selected=decisions(row,old[key],eligibility.get(key),n,t)
        if any(v not in row['pool'] for v in selected.values()):raise ValueError('pool changed')
        if row['route']!='review' and any(v!=row['base_answer']['choice'] for v in selected.values()):raise ValueError('gate changed')
        pending.append(dict(trace_id=key,selected=selected,origin_native=n,origin_scoped=t,eligibility=eligibility.get(key),cpu_ms=(time.perf_counter_ns()-start)/1e6))
    output.mkdir(parents=True,exist_ok=False);write_jsonl(output/'decisions.jsonl',pending)
    write_json(output/'seal.json',dict(decisions_sha256=sha256_file(output/'decisions.jsonl'),prediction_seals=seals,freeze_sha256=sha256_file(root/'freeze.json'),private_labels_read=False))
    labels=selected_labels({r['trace_id'] for r in rows});metrics={};safety={};scored=[]
    partitions=('calibration','validation') if split=='train' else ('dev',)
    for partition in partitions:
        rr=[r for r in rows if r.get('calibration_partition')==partition] if split=='train' else rows
        metrics[partition]={};ss={}
        for method in pending[0]['selected']:
            metrics[partition][method],out=evaluate(rr,{r['trace_id']:r['selected'][method] for r in pending},labels)
            ss[method]={r['trace_id']:r for r in out};scored.extend({**r,'method':method,'partition':partition} for r in out)
        regress=[k for k,v in ss['strict_text_local_position'].items() if v['step_correct'] and not ss[PRIMARY][k]['step_correct']]
        main=metrics[partition][PRIMARY];st=metrics[partition]['strict_text_local_position']
        passed=not regress and main['step']>=st['step'] and main['joint']>=st['joint']
        if partition in ('calibration','dev'):passed=passed and main['step']>st['step']
        if split=='dev':
            passed=passed and main['harmed']==0 and all(main['step']>=metrics[partition][c]['step'] and main['joint']>=metrics[partition][c]['joint'] for c in ('p3_kev','strict_edge_gate','strict_verified_without_edge'))
        safety[partition]=dict(passed=bool(passed),strict_correct_regressions=regress)
    result=dict(primary=PRIMARY,metrics=metrics,safety=safety,development_allowed=split=='train' and all(s['passed'] for s in safety.values()),
        heldout_allowed=split=='dev' and all(s['passed'] for s in safety.values()),new_verification_cost=cost,full_denominator=len(rows),
        mean_verification_ms=sum(v['total_ms'] for v in cost.values())/len(rows),
        reused_parent_cost=read_json(PARENT/'metrics.json')['parents'][split],mean_cpu_ms=sum(r['cpu_ms'] for r in pending)/len(pending),scope=f['scope'])
    write_jsonl(output/'scored.jsonl',scored);write_json(output/'metrics.json',result);print(json.dumps(result,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('phase',choices=('prepare','audit','activate-dev','score'))
    p.add_argument('--root',type=Path);p.add_argument('--output',type=Path);p.add_argument('--plan',type=Path);p.add_argument('--split',choices=('train','dev'))
    a=p.parse_args()
    if a.phase=='prepare':prepare(a.root)
    elif a.phase=='audit':budget_audit(a.plan,a.output)
    elif a.phase=='activate-dev':activate_dev(a.root,a.output)
    else:score(a.root,a.split,a.output)
