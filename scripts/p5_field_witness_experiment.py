"""Freeze inputs, replay two-source ambiguity, and score the field-evidence audit."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import statistics
from p3f_common import ROOT, frozen
from fa_exp.io import read_json, read_jsonl, write_json, write_jsonl, sha256_file, digest
from fa_exp.prompts.build import Encoder
from p2_common import body_hash
from p5_local_goal import extract
from p5_pair_consistency import development_records
from p5_field_witness import named_operations, unique_events, relation, literal
from p5_query_synergy_control import replay
from p5_transport_calibrate import evaluate, verify_features
from p5_context_pilot import sealed_run

OUT=ROOT/'results/p5_field_witness_v1'
FEATURES=ROOT/'results/p5_transport_v1/features'
COMP=ROOT/'results/p5_fixed_text_components_v1/comparison'
CODE=ROOT/'scripts/p5_field_witness.py'

def by_id(path):
    return {r['trace_id']:r for r in read_jsonl(path)}

def mechanism():
    inputs=ROOT/'results/p5_selective_confirmation_v1/public_fixture.json'
    parent=ROOT/'results/p5_visibility_query_control_v1'
    stock=ROOT/'results/p5_literal_stock_control_v1/comparison'
    for folder in (parent,stock):
        assert read_json(folder/'seal.json')['decisions_sha256']==sha256_file(folder/'decisions.jsonl')
    values={r['trace_id']:r for r in read_jsonl(stock/'decisions.jsonl') if r['group']=='confirm'}
    history={r['trace_id']:r for r in read_jsonl(parent/'decisions.jsonl') if r['group']=='confirm'}
    outputs=[]
    for example in read_json(inputs):
        key=example['trace_id']
        parsed=[unique_events(named_operations(b)) for b in example['bodies']]
        old=history[key]
        ownership=[row[:] for row in old['ownership_answers']]
        witnesses=[]
        for q,field in enumerate(example['fields']):
            name=literal(field['field'])
            required=field['values'][field['required']]
            for t in range(1,len(parsed)):
                current,prior=parsed[t].get(name),parsed[t-1].get(name)
                if current is None or prior is None:
                    continue
                op=relation(prior,current,required)
                kind='overwrite' if op=='correction' else op
                witnesses.append(dict(step=t+1,field=name,relation=op,prior=prior,current=current,
                                      original=ownership[q][t-1]))
                if ownership[q][t-1]=='unknown' and kind in ('inherit','overwrite'):
                    ownership[q][t-1]=kind
        result=replay(values[key]['values'],ownership,old['prior']['probabilities'],'source_then_world')
        outputs.append(dict(trace_id=key,baseline=values[key]['result']['choice'],selected=result['choice'],
                            previous_roots=values[key]['result']['roots'],roots=result['roots'],witnesses=witnesses))
    dest=OUT/'mechanism_predictions.jsonl'
    write_jsonl(dest,outputs)
    seal=sha256_file(dest)
    labels=read_json(ROOT/'results/p5_selective_confirmation_v1/local_labels.json')
    write_json(OUT/'mechanism_metrics.json',dict(prediction_sha256=seal,n=len(outputs),
        baseline=sum(r['baseline']==labels[r['trace_id']]['source'] for r in outputs),
        correct=sum(r['selected']==labels[r['trace_id']]['source'] for r in outputs),
        focus=[r for r in outputs if r['trace_id'] in ('confirm_001','confirm_016')]))

def prepare():
    OUT.mkdir(exist_ok=False)
    verify_features()
    mechanism()
    _,dev=development_records()
    views={'dev':{r['trace_id']:r['path_request'] for r in dev},
           'train':{k:r['path_request'] for k,r in by_id(FEATURES/'train_public_views.jsonl').items()}}
    enc=Encoder(ROOT/frozen()['prompt_config']['tokenizer_json'])
    seal=read_json(COMP/'seal.json')
    all_data={}
    for split in views:
        assert sha256_file(COMP/f'{split}_decisions.jsonl')==seal[f'{split}_decisions_sha256']
        selected=by_id(COMP/f'{split}_decisions.jsonl')
        rows=[]
        for key,f in by_id(FEATURES/f'{split}_features.jsonl').items():
            s=selected[key]['selected'];req=views[split][key]
            assert body_hash(req)==f['path_request_sha256']
            assert (req is not None)==(f['route']=='review')
            row=dict(trace_id=key,route=f['route'],pool=f['pool'],base=s['p3_kev'],strict=s['strict_text_local_position'],
                     proposal=s['typed_margin'],bodies={},edges=[],task='',path_request_sha256=f['path_request_sha256'],
                     input_tokens=0)
            if req:
                assert digest(req['state'])==f['state_sha256'] and set(req['questions']['decisive_step']['criteria'])==set(f['pool'])
                tokens=enc.count_request(req)
                assert tokens<=4096
                row['input_tokens']=tokens
                for n in f['nodes']:
                    task,body,_=extract(req['state'],n)
                    row['task']=task
                    row['bodies'][n]=body
                row['edges']=[[e['source'],e['target']] for e in f['edges'] if e['accepted']]
            rows.append(row)
        all_data[split]=rows
    # Sample groups in existing training calibration only, without looking at outcomes.
    features=by_id(FEATURES/'train_features.jsonl')
    groups=defaultdict(list)
    for r in all_data['train']:
        f=features[r['trace_id']]
        if r['route']=='review' and f['calibration_partition']=='calibration':
            groups[f['framework']].append(r)
    ordered={k:sorted(v,key=lambda r:hashlib.sha256(('field-pilot-v1:'+r['trace_id']).encode()).digest()) for k,v in groups.items()}
    pilot=[]
    while len(pilot)<18:
        for key in sorted(ordered):
            if ordered[key] and len(pilot)<18:pilot.append(ordered[key].pop(0))
    phases=dict(pilot=pilot,train=all_data['train'],dev=all_data['dev'])
    for phase,rs in phases.items():
        write_json(OUT/f'{phase}.json',rs)
    write_json(OUT/'freeze.json',dict(input_sha={k:sha256_file(OUT/f'{k}.json') for k in phases},
        worker_sha=sha256_file(CODE),driver_sha=sha256_file(__file__),n={k:len(v) for k,v in phases.items()},
        parents={f'{k}_decisions_sha256':seal[f'{k}_decisions_sha256'] for k in views},
        pilot='18 review traces from existing training calibration, round-robin framework and hash order; validate spans and manually inspect coverage before development. Full train scoring includes this pilot once.',
        scope='No additional model input. The same frozen 4096-token path request, candidates, strict and path proposals are reused. Worker receives public excerpts and previous choices only. Semantics on tool arguments concern the named action, not factual answer correctness.',
        gate='Calibration Step strictly higher than strict, validation Step nonlower, both Joint nonlower and zero strict-correct harms. Descriptive development always reported after pilot. To promote require Step strictly above strict and prior graph composition, Joint nonlower vs both and no base/strict correct harms.'))
    print(read_json(OUT/'freeze.json')['input_sha'])

def latency():
    raw=by_id(ROOT/'results/p3_formal_v1/evaluation/lr2e-5_s42/dev/predictions.jsonl')
    costs={k:dict(base=r['latency_ms'],local=0.,path=0.) for k,r in raw.items()}
    for name in ('p5_local_goal_v1','p5_request_coverage_v1'):
        folder=ROOT/'results'/name
        _,pred=sealed_run(folder/'run')
        for c in read_json(folder/'inputs/plan.json')['cases']:
            costs[c['parent_id']]['local']+=pred[c['trace_id']]['latency_ms']
    _,orig=sealed_run(ROOT/'results/p5_path_evidence_v1/dev_run')
    for key,r in orig.items():
        if r['route']=='review':
            costs[key]['path']=r['review_calls'][r['review_call_source']['path_review']]['call_ms']
    _,more=sealed_run(ROOT/'results/p5_origin_validation_v1/remaining_dev_review')
    for key,r in more.items():
        if key.endswith('__path_review') and r['response'] is not None:
            costs[key.removesuffix('__path_review')]['path']=r['latency_ms']
    assert len(costs)==140 and sum(c['path']>0 for c in costs.values())==17
    return costs

def score(phase):
    from prepare_p3_pilot import selected_labels
    f=read_json(OUT/'freeze.json')
    assert sha256_file(CODE)==f['worker_sha'] and sha256_file(__file__)==f['driver_sha']
    assert sha256_file(OUT/f'{phase}.json')==f['input_sha'][phase]
    inputs=read_json(OUT/f'{phase}.json')
    pred=list(read_jsonl(OUT/f'{phase}_predictions.jsonl'))
    assert [r['trace_id'] for r in inputs]==[r['trace_id'] for r in pred]
    split='dev' if phase=='dev' else 'train'
    features=by_id(FEATURES/f'{split}_features.jsonl')
    ref=by_id(COMP/f'{split}_decisions.jsonl')
    assert sha256_file(COMP/f'{split}_decisions.jsonl')==f['parents'][f'{split}_decisions_sha256']
    choices={};relations=Counter();unique_event_traces=0;links_by_trace=0
    for row,p in zip(inputs,pred,strict=True):
        key=row['trace_id']
        assert p['selected'] in row['pool'] and (row['route']=='review' or p['selected']==row['base'])
        for step,es in p['events'].items():
            for e in es.values():
                a,b=e['span']
                assert row['bodies'][step][a:b]==e['quote']
        for edge in p['links']:
            assert [edge['source'],edge['dest']] in row['edges']
            relations[edge['relation']]+=1
        unique_event_traces+=any(p['events'].values())
        links_by_trace+=bool(p['links'])
        choices[key]=dict(base=row['base'],strict=row['strict'],prior_graph=ref[key]['selected']['strict_and_typed_margin'],field=p['selected'])
    write_json(OUT/f'{phase}_seal.json',dict(prediction_sha256=sha256_file(OUT/f'{phase}_predictions.jsonl'),new_model_calls=0))
    labels=selected_labels(set(choices)); partitions=defaultdict(list); scored=[]; metrics={}
    for key in choices:
        part=features[key]['calibration_partition'] if phase=='train' else phase
        partitions[part].append(features[key])
    for part,rows in partitions.items():
        stats={};details={}
        for m in ('base','strict','prior_graph','field'):
            stats[m],detail=evaluate(rows,{k:v[m] for k,v in choices.items()},labels)
            details[m]={x['trace_id']:x for x in detail}
            scored.extend(dict(**x,method=m,partition=part) for x in detail)
        stats['strict_correct_harms']=sum(x['step_correct'] and not details['field'][k]['step_correct'] for k,x in details['strict'].items())
        metrics[part]=stats
    costs=latency() if phase=='dev' else None
    report=dict(metrics=metrics,n=len(pred),review=sum(p['route']=='review' for p in pred),
        event_traces=unique_event_traces,link_traces=links_by_trace,relations=dict(relations),
        supported_traces=sum(bool(p.get('candidate_evidence')) for p in pred),
        mean_new_cpu_ms=statistics.mean(p['cpu_wall_ms'] for p in pred))
    if costs:
        inv=[]
        for p in pred:
            k=p['trace_id'];c=costs[k];strict=c['base']+c['local']
            inv.append(dict(trace_id=k,base=c['base'],strict=strict,prior_graph=strict+c['path'],field=strict+c['path']+p['cpu_wall_ms']))
        write_jsonl(OUT/'dev_costs.jsonl',inv)
        report['mean_archived_request_ms_plus_new_cpu']={m:statistics.mean(i[m] for i in inv) for m in ('base','strict','prior_graph','field')}
        report['cost_scope']='Serial sum of previous measured native requests plus actual new CPU worker time for field. Graph/view setup and replay I/O excluded. These are reconstructed costs across runs, not a fresh online deployment.'
        train=read_json(OUT/'train_metrics.json')['metrics']
        def passes(s,strict_gain):
            return ((s['field']['step']>s['strict']['step'] if strict_gain else s['field']['step']>=s['strict']['step'])
                    and s['field']['joint']>=s['strict']['joint'] and s['strict_correct_harms']==0)
        dev=metrics['dev']
        report['heldout_allowed']=bool(passes(train['calibration'],True) and passes(train['validation'],False)
            and passes(dev,True) and dev['field']['step']>dev['prior_graph']['step']
            and dev['field']['joint']>=dev['prior_graph']['joint'] and dev['field']['harmed']==0)
    write_jsonl(OUT/f'{phase}_scored.jsonl',scored)
    write_json(OUT/f'{phase}_metrics.json',report)
    print(json.dumps(report,ensure_ascii=False))

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('phase',choices=['prepare','pilot','train','dev'])
    phase=parser.parse_args().phase
    if phase=='prepare':prepare()
    else:score(phase)
