"""Freeze, fit and validate a standard postprocessor without changing model weights."""
import argparse
import json
from pathlib import Path
import time
import numpy as np
from p3f_common import ROOT
from fa_exp.io import read_json, read_jsonl, write_json, write_jsonl, sha256_file, digest
from p5_context_pilot import sealed_run
from p5_prefix_run import validate
from p5_root_risk_operator import feature_vectors, group_fold, fit, predict, choose
from p5_transport_calibrate import evaluate

DEST=ROOT/'results/p5_root_risk_v1'
CONFIG=ROOT/'configs/p5_root_risk_v1.json'
FEATURES=ROOT/'results/p5_transport_v1/features'
DEV=ROOT/'results/p5_root_prefix_control_v1'
STRICT=ROOT/'results/p5_evidence_envelope_v1/comparison/decisions.jsonl'


def sources():
    return {n:sha256_file(ROOT/'scripts'/n) for n in (
        Path(__file__).name,'p5_root_risk_operator.py','p5_transport_calibrate.py','p5_train_root_prefix.py')}


def freeze(path):
    p=read_json(path);validate(p)
    if p['risk_config_sha256']!=sha256_file(CONFIG):
        raise ValueError('configuration changed since inference preparation')
    output=DEST/'analysis_freeze.json'
    if output.exists():raise FileExistsError(output)
    f=dict(source=sources(),config_sha256=sha256_file(CONFIG),train_plan=str(path.resolve().relative_to(ROOT)),
        train_plan_sha256=sha256_file(path),dev_plan_sha256=sha256_file(DEV/'inputs/plan.json'),
        dev_predictions_sha256=sha256_file(DEV/'run/predictions.jsonl'),
        strict_control_sha256=sha256_file(STRICT),feature_manifest_sha256=sha256_file(FEATURES/'manifest.json'),
        source_scope='Frozen before new training predictions and before postprocessor label access. Standard logistic regression, no backbone finetuning.')
    write_json(output,f);print(json.dumps(f,indent=2))


def check():
    f=read_json(DEST/'analysis_freeze.json')
    if f['source']!=sources() or f['config_sha256']!=sha256_file(CONFIG):raise ValueError('analysis source or configuration changed')
    for path,key in [(ROOT/f['train_plan'],'train_plan_sha256'),(DEV/'inputs/plan.json','dev_plan_sha256'),
        (DEV/'run/predictions.jsonl','dev_predictions_sha256'),(STRICT,'strict_control_sha256'),(FEATURES/'manifest.json','feature_manifest_sha256')]:
        if sha256_file(path)!=f[key]:raise ValueError('parent artifact changed: '+key)
    manifest=read_json(FEATURES/'manifest.json')
    for split,key in [('train','training_feature_sha256'),('dev','development_feature_sha256')]:
        if sha256_file(FEATURES/f'{split}_features.jsonl')!=manifest[key]:raise ValueError('feature rows changed')
    return f,read_json(CONFIG)


def features(output):
    f,config=check();runs={};parents={}
    for split,path,run in [('train',ROOT/f['train_plan'],DEST/'run'),('dev',DEV/'inputs/plan.json',DEV/'run')]:
        p=read_json(path);validate(p);status,raw=sealed_run(run)
        if status['plan_sha256']!=sha256_file(path) or list(raw)!=[c['trace_id'] for c in p['cases']]:
            raise ValueError('complete sealed root readouts missing')
        runs[split]=raw
        parents[split]=dict(plan_sha256=status['plan_sha256'],prediction_sha256=status['prediction_sha256'],
            actual_parent_requests=len(raw),actual_think_requests=sum(k.endswith('__think') for k in raw),
            measured_think_ms=sum(r['latency_ms'] for k,r in raw.items() if k.endswith('__think')),
            peak_allocated_mib=max(r['response']['measurement']['peak_vram_mb'] for r in raw.values()),
            budget_fallbacks=p.get('budget_fallbacks',[]))
    output.mkdir(parents=True,exist_ok=False);counts={}
    for split in ('train','dev'):
        rows=[]
        for row in read_jsonl(FEATURES/f'{split}_features.jsonl'):
            start=time.perf_counter_ns();response=runs[split].get(row['trace_id']+'__think',{}).get('response')
            answer=response['answers']['decisive_step'] if response and response['valid_output'] else None
            if answer and row['route']!='review':raise ValueError('review outside frozen route')
            x=feature_vectors(row,answer,config) if answer else None
            permuted={str(seed):feature_vectors(row,answer,config,seed)['with_graph'] for seed in config['permutation_seeds']} if answer and split=='dev' else {}
            rows.append({**row,'qwen_answer':answer,'vectors':x,'permuted_graph_vectors':permuted,
                         'feature_cpu_ms':(time.perf_counter_ns()-start)/1e6})
        write_jsonl(output/f'{split}.jsonl',rows)
        counts[split]=dict(n=len(rows),usable=sum(r['vectors'] is not None for r in rows),
            mean_feature_cpu_ms=sum(r['feature_cpu_ms'] for r in rows)/len(rows))
    write_json(output/'seal.json',dict(source=sources(),config_sha256=sha256_file(CONFIG),
        freeze_sha256=sha256_file(DEST/'analysis_freeze.json'),rows_sha256={s:sha256_file(output/f'{s}.jsonl') for s in ('train','dev')},
        parent_runs=parents,counts=counts,private_labels_read=False))
    print(json.dumps(counts,indent=2))


def read_features():
    f,config=check();directory=DEST/'features';seal=read_json(directory/'seal.json')
    if seal['source']!=sources() or seal['config_sha256']!=sha256_file(CONFIG) or seal['freeze_sha256']!=sha256_file(DEST/'analysis_freeze.json'):
        raise ValueError('feature seal differs')
    for split,h in seal['rows_sha256'].items():
        if sha256_file(directory/f'{split}.jsonl')!=h:raise ValueError('feature file differs')
    return config,seal,{s:list(read_jsonl(directory/f'{s}.jsonl')) for s in ('train','dev')}


def matrix(rows,arm,labels):
    x=[];y=[];w=[]
    for row in rows:
        if row['vectors'] is None:continue
        for candidate in row['pool']:
            x.append(row['vectors'][arm][candidate]);y.append(float(candidate in labels[row['trace_id']]['gold_step_ids']));w.append(1/len(row['pool']))
    if not x:raise ValueError('no candidates available for fitting')
    return x,y,w


def decisions(rows,models,config):
    pending=[]
    for row in rows:
        started=time.perf_counter_ns()
        base=row['base_answer']['choice'];selected={'p3_kev':base};scores={}
        for arm,model in models.items():
            if row['vectors'] is None:
                values={}
            else:
                pp=predict(model,[row['vectors'][arm][c] for c in row['pool']]);values=dict(zip(row['pool'],pp,strict=True))
            scores[arm]=values;selected[arm]=choose(row['pool'],values,base,config)
        pending.append(dict(trace_id=row['trace_id'],selected=selected,scores=scores,
            inference_cpu_ms=(time.perf_counter_ns()-started)/1e6))
    return pending


def calibrate(output):
    from prepare_p3_pilot import selected_labels
    started=time.perf_counter()
    config,seal,rows=read_features();train=rows['train']
    calibration=[r for r in train if r['calibration_partition']=='calibration']
    validation=[r for r in train if r['calibration_partition']=='validation']
    if {r['group_id'] for r in calibration}&{r['group_id'] for r in validation}:raise ValueError('task split leakage')
    output.mkdir(parents=True,exist_ok=False)
    write_json(output/'fit_entry_seal.json',dict(source=sources(),config_sha256=sha256_file(CONFIG),feature_seal_sha256=sha256_file(DEST/'features/seal.json'),
        calibration_ids=[r['trace_id'] for r in calibration],validation_ids=[r['trace_id'] for r in validation]))
    # Only calibration labels are opened before selecting regularization and fitting.
    labels=selected_labels({r['trace_id'] for r in calibration})
    models={};cv=[]
    for arm in config['feature_arms']:
        candidates=[]
        for l2 in config['l2_grid']:
            numerator=0.;denominator=0.;fold_results=[]
            for fold in range(config['grouped_inner_folds']):
                fit_rows=[r for r in calibration if group_fold(r['group_id'],config)!=fold]
                eval_rows=[r for r in calibration if group_fold(r['group_id'],config)==fold]
                if {r['group_id'] for r in fit_rows}&{r['group_id'] for r in eval_rows}:raise ValueError('inner group leakage')
                x,y,w=matrix(fit_rows,arm,labels);model=fit(x,y,w,l2,config)
                xx,yy,ww=matrix(eval_rows,arm,labels);pred=np.asarray(predict(model,xx));weights=np.asarray(ww)
                error=float(np.dot(weights,(pred-np.array(yy))**2));mass=float(weights.sum())
                numerator+=error;denominator+=mass
                fold_results.append(dict(fold=fold,trace_weight=mass,brier=error/mass,iterations=model['iterations']))
            row=dict(arm=arm,l2=l2,brier=numerator/denominator,folds=fold_results)
            cv.append(row);candidates.append(row)
        best=min(candidates,key=lambda r:(r['brier'],-r['l2']))
        x,y,w=matrix(calibration,arm,labels);models[arm]=fit(x,y,w,best['l2'],config)
    write_json(output/'cross_validation.json',cv)
    write_json(output/'fitted_before_validation.json',dict(models=models,calibration_labels_sha256=digest(labels),
        source=sources(),config_sha256=sha256_file(CONFIG),feature_seal_sha256=sha256_file(DEST/'features/seal.json')))
    val_decisions=decisions(validation,models,config)
    write_jsonl(output/'validation_decisions.jsonl',val_decisions)
    write_json(output/'validation_decision_seal.json',dict(decisions_sha256=sha256_file(output/'validation_decisions.jsonl'),
        fitted_sha256=sha256_file(output/'fitted_before_validation.json')))
    # Held internal partition is opened only after the fitted model and its decisions are sealed.
    val_labels=selected_labels({r['trace_id'] for r in validation});metrics={};scored=[]
    for method in val_decisions[0]['selected']:
        metrics[method],ss=evaluate(validation,{r['trace_id']:r['selected'][method] for r in val_decisions},val_labels)
        scored.extend({**r,'method':method} for r in ss)
    base=metrics['p3_kev'];passed={arm:metrics[arm]['step']>base['step'] and metrics[arm]['joint']>=base['joint'] and metrics[arm]['harmed']==0 for arm in config['feature_arms']}
    passed['with_graph'] &= metrics['with_graph']['step']>=metrics['probability_position']['step'] and metrics['with_graph']['harmed']<=metrics['probability_position']['harmed']
    result=dict(models=models,validation_metrics=metrics,validation_passed=passed,
        calibration_and_validation_wall_seconds=time.perf_counter()-started,
        validation_labels_sha256=digest(val_labels),source=sources(),config_sha256=sha256_file(CONFIG),
        feature_seal_sha256=sha256_file(DEST/'features/seal.json'),fitted_sha256=sha256_file(output/'fitted_before_validation.json'),
        scope='Calibration labels fit only an external deterministic ranker. No backbone updates. Internal validation previously seen by P3; not independent model generalization.')
    write_jsonl(output/'validation_scored.jsonl',scored);write_json(output/'selection.json',result)
    print(json.dumps({k:v for k,v in result.items() if k!='models'},indent=2))


def development(output):
    from prepare_p3_pilot import selected_labels
    config,seal,rows=read_features();selection=read_json(DEST/'calibration/selection.json')
    if selection['source']!=sources() or selection['config_sha256']!=sha256_file(CONFIG) or selection['feature_seal_sha256']!=sha256_file(DEST/'features/seal.json'):
        raise ValueError('trained selection changed')
    fitted=read_json(DEST/'calibration/fitted_before_validation.json')
    if sha256_file(DEST/'calibration/fitted_before_validation.json')!=selection['fitted_sha256'] or selection['models']!=fitted['models']:
        raise ValueError('fitted model changed')
    raw=decisions(rows['dev'],selection['models'],config)
    strict={r['trace_id']:r for r in read_jsonl(STRICT)}
    old={r['trace_id']:r for r in read_jsonl(DEV/'comparison/decisions.jsonl')};pending=[]
    for row,d in zip(rows['dev'],raw,strict=True):
        start=time.perf_counter_ns();key=row['trace_id'];base=row['base_answer']['choice']
        selected={**d['selected'],'excerpt_review':old[key]['selected']['excerpt_review'],
            'qwen_gated':old[key]['selected']['think_gated'],'strict_text_local_position':strict[key]['selected']['fixed_text_local_position']}
        for arm in config['feature_arms']:
            selected[arm+'_raw']=selected[arm]
            if not selection['validation_passed'][arm]:selected[arm]=base
        for seed in config['permutation_seeds']:
            values={}
            if selection['validation_passed']['with_graph'] and row['vectors'] is not None:
                xx=[row['permuted_graph_vectors'][str(seed)][c] for c in row['pool']]
                values=dict(zip(row['pool'],predict(selection['models']['with_graph'],xx),strict=True))
            selected['graph_permuted_'+str(seed)]=choose(row['pool'],values,base,config)
        pending.append(dict(trace_id=key,selected=selected,scores=d['scores'],inference_cpu_ms=d['inference_cpu_ms'],
            permutation_and_decision_cpu_ms=(time.perf_counter_ns()-start)/1e6))
    output.mkdir(parents=True,exist_ok=False);write_jsonl(output/'decisions.jsonl',pending)
    write_json(output/'seal.json',dict(decisions_sha256=sha256_file(output/'decisions.jsonl'),selection_sha256=sha256_file(DEST/'calibration/selection.json')))
    labels=selected_labels({r['trace_id'] for r in rows['dev']});metrics={};scored=[]
    for method in pending[0]['selected']:
        metrics[method],ss=evaluate(rows['dev'],{r['trace_id']:r['selected'][method] for r in pending},labels)
        scored.extend({**r,'method':method} for r in ss)
    main=metrics['with_graph'];controls=('p3_kev','excerpt_review','qwen_gated','probability_position','strict_text_local_position')
    allowed=main['harmed']==0 and all(main['step']>metrics[m]['step'] and main['joint']>=metrics[m]['joint'] for m in controls)
    report=dict(metrics=metrics,primary='with_graph',heldout_allowed=allowed,validation_passed=selection['validation_passed'],
        original_calls=seal['parent_runs'],new_model_calls_in_this_offline_phase=0,
        mean_feature_cpu_ms=seal['counts']['dev']['mean_feature_cpu_ms'],
        mean_both_rankers_cpu_ms=sum(r['inference_cpu_ms'] for r in pending)/len(pending),
        mean_permutation_and_decision_cpu_ms=sum(r['permutation_and_decision_cpu_ms'] for r in pending)/len(pending),
        mean_added_thinking_ms=seal['parent_runs']['dev']['measured_think_ms']/len(pending),
        descriptive_raw_model_scores_not_used_for_promotion=True,
        scope='Original development has been reused. Selection fixed on original training groups. Permuted fallback is uninformative if validation rejected the graph arm. Learned score correlations do not establish causal graph semantics.')
    write_jsonl(output/'scored.jsonl',scored);write_json(output/'metrics.json',report)
    print(json.dumps(report,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('phase',choices=('freeze','features','calibrate','development'))
    p.add_argument('--output',type=Path);p.add_argument('--plan',type=Path)
    a=p.parse_args()
    if a.phase=='freeze':freeze(a.plan)
    else:{'features':features,'calibrate':calibrate,'development':development}[a.phase](a.output)
