"""Re-evaluate I126 with typed browser arguments and lazy path-proposal access."""
import argparse
from collections import Counter
import json
from pathlib import Path
import statistics
from p3f_common import ROOT
from fa_exp.io import read_json, read_jsonl, write_json, write_jsonl, sha256_file
from p5_field_witness_experiment import OUT as PREV, FEATURES, by_id, latency, COMP
from p5_transport_calibrate import evaluate

OUT=ROOT/'results/p5_field_witness_v2b'
WORKERS=['p5_field_witness_v2.py','p5_field_witness.py','p5_field_witness_followup.py']

def prepare():
    parent=read_json(PREV/'freeze.json')
    OUT.mkdir(exist_ok=False)
    inputs={}
    for phase,h in parent['input_sha'].items():
        path=PREV/f'{phase}.json'
        assert sha256_file(path)==h
        records=read_json(path)
        proposals={}
        for r in records:
            proposal=r.pop('proposal')
            if r['route']=='review':
                proposals[r['trace_id']]=proposal
        write_json(OUT/f'{phase}.json',dict(records=records,path_proposals=proposals))
        inputs[phase]=sha256_file(OUT/f'{phase}.json')
    write_json(OUT/'freeze.json',dict(parent_sha=sha256_file(PREV/'freeze.json'),input_sha=inputs,
        source={n:sha256_file(ROOT/'scripts'/n) for n in WORKERS},gate=parent['gate'],
        rationale='Prior pilot/full-train showed search query rewrites and a typed URL categorized as search. Existing dev outcomes already observed. Retain same named-field decision criteria. Split URL/generic widget roles; call archived path proposal only for a unique nonbase candidate supported by field evidence. The cost ablation is replay-based.'))
    print(inputs)

def score(phase):
    from prepare_p3_pilot import selected_labels
    freeze=read_json(OUT/'freeze.json'); host=read_json(OUT/f'{phase}_host.json')
    assert freeze['parent_sha']==sha256_file(PREV/'freeze.json')
    assert all(sha256_file(ROOT/'scripts'/k)==v for k,v in freeze['source'].items())
    input_file=OUT/f'{phase}.json'; predfile=OUT/f'{phase}_predictions.jsonl'
    assert host['completed'] and not host['own_live_children'] and host['prediction_sha256']==sha256_file(predfile)
    assert host['input_sha']==sha256_file(input_file)==freeze['input_sha'][phase]
    prior_host=read_json(PREV/f'{phase}_host.json')
    assert prior_host['prediction_sha256']==sha256_file(PREV/f'{phase}_predictions.jsonl') and not prior_host['own_live_children']
    data=read_json(input_file); rs=data['records']; pred=list(read_jsonl(predfile))
    assert [r['trace_id'] for r in rs]==[r['trace_id'] for r in pred]
    prior=by_id(PREV/f'{phase}_predictions.jsonl')
    split='dev' if phase=='dev' else 'train'
    features=by_id(FEATURES/f'{split}_features.jsonl')
    graph=by_id(COMP/f'{split}_decisions.jsonl')
    choices={};evidence=[];counts=Counter()
    for r,x in zip(rs,pred,strict=True):
        k=x['trace_id']
        assert x['selected'] in r['pool'] and (r['route']=='review' or x['selected']==r['base'])
        origins=x['candidate_evidence']
        eager=data['path_proposals'].get(k,r['base'])
        reference=eager if origins==[eager] and eager!=r['base'] and eager in r['pool'] else r['strict']
        assert x['selected']==reference
        for step,es in x['events'].items():
            for e in es.values():
                a,b=e['span'];assert r['bodies'][step][a:b]==e['quote']
        for edge in x['links']:
            assert [edge['source'],edge['dest']] in r['edges']
            evidence.append(dict(trace_id=k,**edge));counts[edge['relation']]+=1
        choices[k]=dict(base=r['base'],strict=r['strict'],prior_graph=graph[k]['selected']['strict_and_typed_margin'],
                        field_v1=prior[k]['selected'],field_v2=x['selected'])
    write_json(OUT/f'{phase}_seal.json',dict(prediction_sha256=sha256_file(predfile),public_evidence_verified=True))
    labels=selected_labels(set(choices));metrics={};scored=[]
    for part in (('calibration','validation') if phase=='train' else (phase,)):
        subset=[features[k] for k in choices if phase!='train' or features[k]['calibration_partition']==part]
        metrics[part]={}
        for method in next(iter(choices.values())):
            m,rows=evaluate(subset,{k:v[method] for k,v in choices.items()},labels)
            metrics[part][method]=m
            scored.extend(dict(**s,method=method,partition=part) for s in rows)
        stric={x['trace_id'] for x in scored if x['partition']==part and x['method']=='strict' and x['step_correct']}
        metrics[part]['strict_correct_harms']=sum(x['trace_id'] in stric and not x['step_correct'] for x in rows)
    report=dict(metrics=metrics,relations=dict(counts),link_traces=len({e['trace_id'] for e in evidence}),field_traces=sum(any(x['events'].values()) for x in pred),
                path_reads=sum(x['path_reads'] for x in pred),mean_cpu_ms=statistics.mean(x['cpu_wall_ms'] for x in pred),
                new_model_calls=0,new_gpu_allocation_mib=0)
    if phase=='dev':
        costs=latency();previous=by_id(PREV/'dev_costs.jsonl')
        inv=[{**previous[p['trace_id']],'field_v2':costs[p['trace_id']]['base']+costs[p['trace_id']]['local']+
              p['path_reads']*costs[p['trace_id']]['path']+p['cpu_wall_ms']} for p in pred]
        write_jsonl(OUT/'dev_costs.jsonl',inv)
        report['average_reconstructed_ms']={m:statistics.mean(i[m] for i in inv) for m in ('base','strict','prior_graph','field','field_v2')}
        ts=read_json(OUT/'train_metrics.json')['metrics']
        def ok(group,gain):
            s=group['strict'];v=group['field_v2']
            return v['step']>=s['step']+gain and v['joint']>=s['joint'] and group['strict_correct_harms']==0
        d=metrics['dev'];v=d['field_v2'];g=d['prior_graph']
        report['heldout_allowed']=ok(ts['calibration'],1) and ok(ts['validation'],0) and ok(d,1) and v['step']>g['step'] and v['joint']>=g['joint'] and v['harmed']==0
    write_jsonl(OUT/f'{phase}_evidence.jsonl',evidence);write_jsonl(OUT/f'{phase}_scored.jsonl',scored)
    write_json(OUT/f'{phase}_metrics.json',report);print(json.dumps(report))

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('phase',choices=('prepare','pilot','train','dev'))
    phase=parser.parse_args().phase
    if phase=='prepare':prepare()
    else:score(phase)
