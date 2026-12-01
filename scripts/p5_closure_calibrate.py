"""Seal graph-grid outputs before train-only selection; never tune on development labels."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import time
import numpy as np
from p3f_common import ROOT, OUT
from fa_exp.io import read_json, read_jsonl, write_json, write_jsonl, sha256_file, digest
from fa_exp.eval.score import score_pair
from p2_common import public_actor
from p5_transport_operator import transition,diffusion,observation_matrix,inversion,accumulated,choose


DEST=ROOT/'results/p5_closure_transport_v1'
CONFIG=ROOT/'configs/p5_transport_v1.json'


def setting_key(method,setting):
    return method+'__'+json.dumps(setting,sort_keys=True,separators=(',',':'))


def settings(config):
    return [dict(alpha=a,depth=d,beta=b) for a in config['alpha_grid'] for d in config['depth_grid'] for b in config['beta_grid'] if a or d==1]


def configuration():
    config=read_json(CONFIG)
    if config['operator_sha256']!=sha256_file(ROOT/'scripts/p5_transport_operator.py'):raise ValueError('operator changed after configuration freeze')
    if config['replacement_confidence']!=.55 or config['replacement_margin']!=.15:raise ValueError('original replacement threshold differs')
    return config


def verify_features():
    manifest=read_json(DEST/'features/manifest.json')
    for name,h in manifest['source'].items():
        if sha256_file(ROOT/'scripts'/name)!=h:raise ValueError('feature source changed')
    for split,name in [('train','training_feature_sha256'),('dev','development_feature_sha256')]:
        if sha256_file(DEST/f'features/{split}_features.jsonl')!=manifest[name]:raise ValueError('features changed')
    return manifest


def infer(row,method,setting,config,seed=None):
    start=time.perf_counter_ns();base=row['base_answer']['choice']
    result=dict(selected=base,reason=row['route'],scores=None,solver=None)
    if row['route']!='review':return result
    if row['observation_mass']<config['minimum_observed_probability_mass']:
        result['reason']='insufficient_visible_probability_mass';return result
    nodes=row['nodes'];pool=row['pool'];observed_nodes=row['observed_nodes'];prob=row['base_answer']['probabilities']
    observed=np.array([prob[n] for n in observed_nodes]);observed/=observed.sum()
    prior=np.array([max(prob[n],1e-12) for n in pool]);prior/=prior.sum()
    permutation=None
    if seed is not None:
        numeric=int(hashlib.sha256((str(seed)+':'+row['trace_id']).encode()).hexdigest()[:16],16)
        permutation=np.random.default_rng(numeric).permutation(nodes).tolist()
    p=transition(nodes,row['edges'],typed=method!='untyped_accumulation',permutation=permutation)
    k=diffusion(p,setting['alpha'],setting['depth']);a=observation_matrix(k,nodes,observed_nodes,pool,config['noise'])
    valid=True
    if method=='typed_inversion':
        scores,solver=inversion(a,observed,prior,setting['beta'],max_iterations=config['max_iterations'],tolerance=config['tolerance'])
        valid=solver['converged'];result['solver']=solver
    else:scores=accumulated(a,observed,prior,setting['beta'])
    result.update(selected=choose(pool,scores,base,valid=valid),scores={n:float(s) for n,s in zip(pool,scores,strict=True)},
        reason='computed' if valid else 'solver_did_not_converge',cpu_ms=(time.perf_counter_ns()-start)/1e6)
    return result


def grid(output):
    config=configuration();manifest=verify_features();rows=list(read_jsonl(DEST/'features/train_features.jsonl'))
    output.mkdir(parents=True,exist_ok=False);start=time.perf_counter();counter=Counter()
    with (output/'grid_predictions.jsonl').open('x',encoding='utf8') as stream:
        for i,row in enumerate(rows):
            choices={}
            for method in config['methods']:
                for setting in settings(config):
                    key=setting_key(method,setting);choices[key]=infer(row,method,setting,config)
                    counter[choices[key]['reason']]+=1
            stream.write(json.dumps(dict(trace_id=row['trace_id'],choices=choices))+'\n');stream.flush()
            if i%100==0:print(f'{i+1}/{len(rows)} graph grid sealed row',flush=True)
    seal=dict(config_sha256=sha256_file(CONFIG),features_manifest_sha256=sha256_file(DEST/'features/manifest.json'),
        source_sha256=sha256_file(__file__),predictions_sha256=sha256_file(output/'grid_predictions.jsonl'),
        n=len(rows),configurations=len(settings(config))*len(config['methods']),private_labels_read=False,
        elapsed_seconds=time.perf_counter()-start,reasons=dict(counter),new_model_calls=0)
    write_json(output/'grid_seal.json',seal);print(json.dumps(seal,indent=2))


def evaluate(rows,choices,labels):
    scored=[]
    for row in rows:
        key=row['trace_id'];actors={h['step_id']:public_actor(h['agent_id']) for h in row['headers']};base=row['base_answer']['choice'];step=choices[key]
        def one(s):return score_pair(dict(pred_step_id=s,pred_agent_id=actors[s],valid_output=True),labels[key])
        current=one(step);original=one(base)
        scored.append(dict(trace_id=key,framework=row['framework'],selected=step,base=base,**current,
            replaced=step!=base,harmed=original['step_correct'] and not current['step_correct'],
            rescued=not original['step_correct'] and current['step_correct'],wrong_replacement=step!=base and not current['step_correct']))
    frameworks=sorted({r['framework'] for r in rows})
    metrics=dict(n=len(scored),step=sum(r['step_correct'] for r in scored),joint=sum(r['joint_correct'] for r in scored),
        harmed=sum(r['harmed'] for r in scored),rescued=sum(r['rescued'] for r in scored),replacements=sum(r['replaced'] for r in scored),wrong_replacements=sum(r['wrong_replacement'] for r in scored),
        framework_macro_joint=sum(sum(r['joint_correct'] for r in scored if r['framework']==f)/sum(r['framework']==f for r in scored) for f in frameworks)/len(frameworks))
    return metrics,scored


def calibrate(output):
    from prepare_p3_pilot import selected_labels
    config=configuration();manifest=verify_features();seal=read_json(DEST/'grid/grid_seal.json')
    if (seal['source_sha256']!=sha256_file(__file__) or seal['config_sha256']!=sha256_file(CONFIG)
        or seal['features_manifest_sha256']!=sha256_file(DEST/'features/manifest.json') or seal['predictions_sha256']!=sha256_file(DEST/'grid/grid_predictions.jsonl')):raise ValueError('grid not sealed under current algorithm')
    rows=list(read_jsonl(DEST/'features/train_features.jsonl'));raw={r['trace_id']:r['choices'] for r in read_jsonl(DEST/'grid/grid_predictions.jsonl')}
    if set(raw)!={r['trace_id'] for r in rows}:raise ValueError('grid membership differs')
    output.mkdir(parents=True,exist_ok=False)
    partitions={part:[r for r in rows if r['calibration_partition']==part] for part in ('calibration','validation')}
    adequate=(sum(r['route']=='review' for r in rows)>=config['minimum_total_review'] and all(sum(r['route']=='review' for r in partitions[p])>=config['minimum_'+p+'_review'] for p in partitions))
    if not adequate:
        write_json(output/'stopped.json',dict(reason='insufficient public routing coverage',private_labels_read=False,partitions=manifest['partitions']));print('Stopped before labels: insufficient routing coverage');return
    labels=selected_labels(set(raw));base={r['trace_id']:r['base_answer']['choice'] for r in rows}
    baseline={part:evaluate(rr,base,labels)[0] for part,rr in partitions.items()};all_metrics=[];selected={}
    for method in config['methods']:
        eligible=[]
        for setting in settings(config):
            key=setting_key(method,setting);choices={i:raw[i][key]['selected'] for i in raw};metrics,_=evaluate(partitions['calibration'],choices,labels)
            all_metrics.append(dict(method=method,setting=setting,metrics=metrics))
            if metrics['harmed']==0:eligible.append((setting,metrics))
        best,cal=max(eligible,key=lambda x:(x[1]['framework_macro_joint'],x[1]['step'],-x[1]['harmed'],-x[0]['alpha'],x[0]['beta'],-x[0]['depth']))
        key=setting_key(method,best);choices={i:raw[i][key]['selected'] for i in raw};validation,scored=evaluate(partitions['validation'],choices,labels)
        b=baseline['validation'];allowed=validation['step']>b['step'] and validation['joint']>=b['joint'] and validation['harmed']==0
        selected[method]=dict(calibration_setting=best,calibration_metrics=cal,validation_metrics=validation,validation_gate=allowed,
            applied_setting=best if allowed else dict(alpha=0,depth=1,beta=4))
        write_jsonl(output/f'{method}_internal_validation_cases.jsonl',scored)
    write_json(output/'calibration_grid_metrics.json',all_metrics)
    lock=dict(selected=selected,baseline=baseline,training_labels_sha256=digest(labels),config_sha256=sha256_file(CONFIG),
        feature_manifest_sha256=sha256_file(DEST/'features/manifest.json'),grid_seal_sha256=sha256_file(DEST/'grid/grid_seal.json'),source_sha256=sha256_file(__file__),
        scope='Parameters selected on grouped original training rows only. P3 weights previously saw training rows; these metrics are not model generalization evidence.')
    write_json(output/'selection.json',lock);print(json.dumps(lock,indent=2))


def development(output):
    config=configuration();verify_features();lock=read_json(DEST/'calibration/selection.json')
    if lock['config_sha256']!=sha256_file(CONFIG) or lock['source_sha256']!=sha256_file(__file__) or lock['feature_manifest_sha256']!=sha256_file(DEST/'features/manifest.json'):raise ValueError('selection changed')
    rows=list(read_jsonl(DEST/'features/dev_features.jsonl'))
    old={r['trace_id']:r for r in read_jsonl(ROOT/'results/p5_observation_position_v1/development/decisions.jsonl')};pending=[]
    for row in rows:
        key=row['trace_id'];choices={m:infer(row,m,selection['applied_setting'],config) for m,selection in lock['selected'].items()}
        for seed in config['permutation_seeds']:choices[f'permuted_{seed}']=infer(row,'typed_inversion',lock['selected']['typed_inversion']['applied_setting'],config,seed)
        selected={m:old[key]['selected'][m] for m in ('p3_kev','excerpt_review','expanded_combined','observation_combined')}
        selected.update({m:c['selected'] for m,c in choices.items()});pending.append(dict(trace_id=key,selected=selected,details=choices))
    output.mkdir(parents=True,exist_ok=False);write_jsonl(output/'decisions.jsonl',pending)
    write_json(output/'seal.json',dict(selection_sha256=sha256_file(DEST/'calibration/selection.json'),decisions_sha256=sha256_file(output/'decisions.jsonl'),source_sha256=sha256_file(__file__)))
    labels={r['trace_id']:r for r in read_jsonl(OUT/'evaluation/lr2e-5_s42/dev/scored_predictions.jsonl')};metrics={};scored=[]
    for method in pending[0]['selected']:
        metrics[method],cases=evaluate(rows,{r['trace_id']:r['selected'][method] for r in pending},labels)
        scored.extend({**r,'method':method} for r in cases)
    primary=metrics['typed_inversion'];allowed=primary['harmed']==0 and all(primary['step']>metrics[m]['step'] and primary['joint']>=metrics[m]['joint'] for m in ('p3_kev','excerpt_review'))
    report=dict(metrics=metrics,heldout_allowed=allowed,new_model_calls=0,
        mean_cpu_solver_ms={m:sum(r['details'][m].get('cpu_ms',0) for r in pending)/len(pending) for m in pending[0]['details']},
        mean_public_view_setup_ms=read_json(DEST/'features/manifest.json')['mean_development_view_setup_ms'],
        zero_propagation_selected=lock['selected']['typed_inversion']['applied_setting']['alpha']==0,
        scope='Frozen train-selected deterministic graph postprocessing. Base inference cost remains; graph preparation and numeric solving are CPU work. Zero propagation makes permutation controls uninformative.')
    write_jsonl(output/'scored.jsonl',scored);write_json(output/'metrics.json',report);print(json.dumps(report,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('phase',choices=('grid','calibrate','development'));p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    {'grid':grid,'calibrate':calibrate,'development':development}[a.phase](a.output)
