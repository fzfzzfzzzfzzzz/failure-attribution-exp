"""Seal fixed access-block decisions on train/dev, then score without tuning."""
import argparse
from collections import Counter
import json
from pathlib import Path
import time
from p3f_common import ROOT,OUT
from fa_exp.io import read_jsonl,write_json,write_jsonl,sha256_file
from p5_transport_calibrate import verify_features,evaluate
from p5_pair_consistency import development_records
from p5_observation_formats import observations
from p5_observation_position import select
from p5_blocker_identity import diagnose


def run(output):
    from prepare_p3_pilot import selected_labels
    verify_features();output.mkdir(parents=True,exist_ok=False)
    features={s:list(read_jsonl(ROOT/f'results/p5_transport_v1/features/{s}_features.jsonl')) for s in ('train','dev')}
    train_views={r['trace_id']:r['path_request'] for r in read_jsonl(ROOT/'results/p5_transport_v1/features/train_public_views.jsonl')}
    _,dev=development_records();views=dict(train=train_views,dev={r['trace_id']:r['path_request'] for r in dev})
    prior={r['trace_id']:r for r in read_jsonl(ROOT/'results/p5_request_coverage_v1/comparison/decisions.jsonl')}
    position_prior={r['trace_id']:r for r in read_jsonl(ROOT/'results/p5_observation_position_v1/development/decisions.jsonl')}
    pending={}
    for split,rows in features.items():
        result=[]
        for r in rows:
            started=time.perf_counter_ns();key=r['trace_id'];base=r['base_answer']['choice'];request=views[split][key]
            state=request['state'] if request else None
            if r['route']!='review' and state:raise ValueError('unrouted view unexpectedly present')
            d=diagnose(state,base,r['pool']);position=select(base,r['pool'],observations(state))
            selected=dict(p3_kev=base,first_observation=position,first_explicit_block=d['first_block'],carried_block=d['carried_block'])
            if split=='dev':
                semantic=prior[key]['selected']['expanded_combined']
                selected.update(expanded_combined=semantic,observation_combined=position_prior[key]['selected']['observation_combined'],
                    block_combined=semantic if semantic!=base else d['carried_block'])
            result.append(dict(trace_id=key,selected=selected,diagnosis=d,added_cpu_ms=(time.perf_counter_ns()-started)/1e6))
        pending[split]=result;write_jsonl(output/f'{split}_decisions.jsonl',result)
    write_json(output/'seal.json',dict(source={n:sha256_file(ROOT/'scripts'/n) for n in (Path(__file__).name,'p5_blocker_identity.py','p5_observation_formats.py','p5_local_goal.py')},
        decisions={s:sha256_file(output/f'{s}_decisions.jsonl') for s in pending},new_model_calls=0))
    reports={}
    for split,decisions in pending.items():
        rows=features[split];labels=selected_labels({r['trace_id'] for r in rows}) if split=='train' else {r['trace_id']:r for r in read_jsonl(OUT/'evaluation/lr2e-5_s42/dev/scored_predictions.jsonl')}
        metrics={};scored=[];partitions={}
        for method in decisions[0]['selected']:
            chosen={r['trace_id']:r['selected'][method] for r in decisions};metrics[method],ss=evaluate(rows,chosen,labels)
            scored.extend({**r,'method':method} for r in ss)
            if split=='train':partitions[method]={p:evaluate([r for r in rows if r['calibration_partition']==p],chosen,labels)[0] for p in ('calibration','validation')}
        reports[split]=dict(metrics=metrics,partitions=partitions,reasons=dict(Counter(r['diagnosis']['reason'] for r in decisions)),mean_cpu_ms=sum(r['added_cpu_ms'] for r in decisions)/len(decisions))
        write_jsonl(output/f'{split}_scored.jsonl',scored)
    validation=reports['train']['partitions'];a=validation['carried_block']['validation'];b=validation['p3_kev']['validation']
    dev=reports['dev']['metrics'];x=dev['block_combined'];y=dev['expanded_combined']
    allowed=a['step']>b['step'] and a['joint']>=b['joint'] and a['harmed']==0 and x['step']>y['step'] and x['joint']>=y['joint'] and x['harmed']==0
    report=dict(results=reports,heldout_allowed=allowed,new_model_calls=0,scope='Exact observed access errors, not complete causal proof. Fixed evidence/candidates/gates; labels only post-seal. Existing I35 costs remain for combination.')
    write_json(output/'metrics.json',report);print(json.dumps(report,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True);a=p.parse_args();run(a.output)
