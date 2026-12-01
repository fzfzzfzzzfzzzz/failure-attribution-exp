"""Conditional risk calibration control; existing groups, features and gates unchanged."""
import argparse
import json
from pathlib import Path
import time
import numpy as np
from p3f_common import ROOT
from fa_exp.io import read_json,read_jsonl,write_json,write_jsonl,sha256_file,digest
from p5_root_risk_calibrate import read_features
from p5_root_risk_operator import group_fold
from p5_listwise_risk_operator import fit,predict,choose
from p5_transport_calibrate import evaluate

DEST=ROOT/'results/p5_listwise_risk_v1'
PARENT=ROOT/'results/p5_root_risk_v1'
STRICT=ROOT/'results/p5_evidence_envelope_v1/comparison/decisions.jsonl'
OLD=ROOT/'results/p5_root_prefix_control_v1/comparison/decisions.jsonl'


def sources():
    return {n:sha256_file(ROOT/'scripts'/n) for n in (Path(__file__).name,'p5_listwise_risk_operator.py','p5_root_risk_calibrate.py','p5_root_risk_operator.py','p5_transport_calibrate.py')}


def freeze():
    config,seal,_=read_features();DEST.mkdir(parents=True,exist_ok=False)
    write_json(DEST/'freeze.json',dict(source=sources(),feature_seal_sha256=sha256_file(PARENT/'features/seal.json'),
        config=config,strict_sha256=sha256_file(STRICT),old_sha256=sha256_file(OLD),primary='with_graph',
        rule='Conditional softmax over fixed candidates plus outside. Equal trace-weight cross entropy; multiple accepted gold IDs, if any, share target mass uniformly. Candidate intercept relative to outside logit zero. Same feature arms, 3 task folds and L2 grid. Select trace mean summed multiclass Brier; ties favor stronger L2. Original .55/.15 gate includes outside as a rival; outside means preserve base.',
        gate='Original internal229 Step > base, Joint >= base, zero harm. Graph must not lose to no-graph. Development Step > base/excerpt/4B gated/strict127/no-graph with nonlower Joint and zero harm, after internal pass. Otherwise no heldout.',
        scope='Standard conditional calibration, not novel graph inference. Uses previously inspected training/internal-validation/dev partitions; no independent generalization claim. No model weight, prompt, candidate, route or evidence changes. No new model calls.'))
    print(json.dumps(dict(freeze_sha256=sha256_file(DEST/'freeze.json'))))


def check():
    f=read_json(DEST/'freeze.json');config,seal,rows=read_features()
    if f['source']!=sources() or f['config']!=config or sha256_file(PARENT/'features/seal.json')!=f['feature_seal_sha256']:raise ValueError('frozen conditional calibration changed')
    if sha256_file(STRICT)!=f['strict_sha256'] or sha256_file(OLD)!=f['old_sha256']:raise ValueError('comparison changed')
    return f,config,rows


def examples(rows,arm,labels):
    result=[]
    for r in rows:
        if r['vectors'] is None:continue
        gold=set(labels[r['trace_id']]['gold_step_ids']);matched=[c for c in r['pool'] if c in gold]
        y=[float(c in matched)/len(matched) if matched else 0. for c in r['pool']]+[float(not matched)]
        result.append(dict(x=[r['vectors'][arm][c] for c in r['pool']],y=y))
    if not result:raise ValueError('no conditional examples')
    return result


def decisions(rows,models):
    pending=[]
    for r in rows:
        started=time.perf_counter_ns();base=r['base_answer']['choice'];choices={'p3_kev':base};scores={}
        for arm,model in models.items():
            p=predict(model,[r['vectors'][arm][c] for c in r['pool']]) if r['vectors'] is not None else None
            choices[arm]=choose(r['pool'],p,base);scores[arm]=p
        pending.append(dict(trace_id=r['trace_id'],selected=choices,scores=scores,cpu_ms=(time.perf_counter_ns()-started)/1e6))
    return pending


def calibrate(output):
    from prepare_p3_pilot import selected_labels
    f,config,allrows=check();rows=allrows['train'];cal=[r for r in rows if r['calibration_partition']=='calibration'];val=[r for r in rows if r['calibration_partition']=='validation']
    if {r['group_id'] for r in cal}&{r['group_id'] for r in val}:raise ValueError('task group overlap')
    output.mkdir(parents=True,exist_ok=False);write_json(output/'entry_seal.json',dict(freeze_sha256=sha256_file(DEST/'freeze.json'),source=sources()))
    labels=selected_labels({r['trace_id'] for r in cal});models={};cv=[];started=time.perf_counter()
    for arm in config['feature_arms']:
        settings=[]
        for l2 in config['l2_grid']:
            errors=[];folds=[]
            for fold in range(config['grouped_inner_folds']):
                train=[r for r in cal if group_fold(r['group_id'],config)!=fold];test=[r for r in cal if group_fold(r['group_id'],config)==fold]
                model=fit(examples(train,arm,labels),l2);xx=examples(test,arm,labels)
                err=[float(np.square(np.asarray(predict(model,g['x']))-g['y']).sum()) for g in xx]
                errors.extend(err);folds.append(dict(fold=fold,n=len(err),brier=float(np.mean(err))))
            setting=dict(arm=arm,l2=l2,brier=float(np.mean(errors)),folds=folds);settings.append(setting);cv.append(setting)
        best=min(settings,key=lambda a:(a['brier'],-a['l2']));models[arm]=fit(examples(cal,arm,labels),best['l2'])
    write_json(output/'cross_validation.json',cv);write_json(output/'fitted_before_validation.json',dict(models=models,calibration_labels_sha256=digest(labels),freeze_sha256=sha256_file(DEST/'freeze.json')))
    pending=decisions(val,models);write_jsonl(output/'validation_decisions.jsonl',pending)
    write_json(output/'validation_seal.json',dict(decisions_sha256=sha256_file(output/'validation_decisions.jsonl'),fitted_sha256=sha256_file(output/'fitted_before_validation.json')))
    val_labels=selected_labels({r['trace_id'] for r in val});metrics={};scored=[]
    for method in pending[0]['selected']:
        metrics[method],ss=evaluate(val,{r['trace_id']:r['selected'][method] for r in pending},val_labels);scored.extend({**r,'method':method} for r in ss)
    base=metrics['p3_kev'];passed={m:metrics[m]['step']>base['step'] and metrics[m]['joint']>=base['joint'] and metrics[m]['harmed']==0 for m in models}
    passed['with_graph'] &= metrics['with_graph']['step']>=metrics['probability_position']['step'] and metrics['with_graph']['harmed']<=metrics['probability_position']['harmed']
    result=dict(validation_metrics=metrics,passed=passed,models=models,fitted_sha256=sha256_file(output/'fitted_before_validation.json'),wall_seconds=time.perf_counter()-started,freeze_sha256=sha256_file(DEST/'freeze.json'))
    write_jsonl(output/'validation_scored.jsonl',scored);write_json(output/'selection.json',result)
    print(json.dumps({k:v for k,v in result.items() if k!='models'},indent=2))


def development(output):
    from prepare_p3_pilot import selected_labels
    f,config,rows=check();selection=read_json(DEST/'calibration/selection.json');fitted=read_json(DEST/'calibration/fitted_before_validation.json')
    if selection['freeze_sha256']!=sha256_file(DEST/'freeze.json') or selection['fitted_sha256']!=sha256_file(DEST/'calibration/fitted_before_validation.json') or selection['models']!=fitted['models']:raise ValueError('fitted selection changed')
    pending=decisions(rows['dev'],selection['models']);strict={r['trace_id']:r for r in read_jsonl(STRICT)};old={r['trace_id']:r for r in read_jsonl(OLD)}
    for r in pending:
        k=r['trace_id'];r['selected'].update(strict_text_local_position=strict[k]['selected']['fixed_text_local_position'],excerpt_review=old[k]['selected']['excerpt_review'],qwen_gated=old[k]['selected']['think_gated'])
        for arm,passed in selection['passed'].items():
            r['selected'][arm+'_raw']=r['selected'][arm]
            if not passed:r['selected'][arm]=r['selected']['p3_kev']
    output.mkdir(parents=True,exist_ok=False);write_jsonl(output/'decisions.jsonl',pending)
    write_json(output/'seal.json',dict(decisions_sha256=sha256_file(output/'decisions.jsonl'),selection_sha256=sha256_file(DEST/'calibration/selection.json')))
    labels=selected_labels({r['trace_id'] for r in rows['dev']});metrics={};scored=[]
    for method in pending[0]['selected']:
        metrics[method],ss=evaluate(rows['dev'],{r['trace_id']:r['selected'][method] for r in pending},labels);scored.extend({**r,'method':method} for r in ss)
    main=metrics['with_graph'];controls=('p3_kev','strict_text_local_position','excerpt_review','qwen_gated','probability_position')
    allowed=selection['passed']['with_graph'] and main['harmed']==0 and all(main['step']>metrics[m]['step'] and main['joint']>=metrics[m]['joint'] for m in controls)
    report=dict(metrics=metrics,validation_passed=selection['passed'],heldout_allowed=bool(allowed),new_model_calls=0,mean_cpu_ms=sum(r['cpu_ms'] for r in pending)/len(pending),
        scope=f['scope'],cost='Reuses full original I71/I64 thinking, not free model inference. This phase only adds CPU calibration/readout.')
    write_jsonl(output/'scored.jsonl',scored);write_json(output/'metrics.json',report);print(json.dumps(report,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('phase',choices=('freeze','calibrate','development'));p.add_argument('--output',type=Path);a=p.parse_args()
    if a.phase=='freeze':freeze()
    else:{'calibrate':calibrate,'development':development}[a.phase](a.output)
