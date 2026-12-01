"""Paired original-versus-P3 Kev control on the exact I72 identity requests."""
import argparse
import json
from pathlib import Path
from p3f_common import ROOT
from fa_exp.io import read_json,write_json,write_jsonl,sha256_file
from p5_context_pilot import sealed_run
from p5_fixed_requests import validate
from p5_identity_survival import GATE,PRESENCE,source_from_answers

PARENT=ROOT/'results/p5_identity_survival_v1'
STOCK=ROOT/'results/p5_target_binding_stock_v1/inputs/plan.json'


def sources():
    return {n:sha256_file(ROOT/'scripts'/n) for n in (Path(__file__).name,'p5_identity_survival.py','p5_fixed_requests_wholehost.py')}


def prepare(output):
    p=read_json(PARENT/'inputs/plan.json');validate(p);status,raw=sealed_run(PARENT/'run')
    if status['plan_sha256']!=sha256_file(PARENT/'inputs/plan.json'):raise ValueError('parent native run changed')
    old=read_json(STOCK)
    if old['tag']!='zs_unmerged':raise ValueError('original checkpoint required')
    plan={**p,'tag':old['tag'],'checkpoint':old['checkpoint'],'source':{**p['source'],**sources()},
        'scope':'Same I72 requests, frozen candidates and thresholds; only original Kev checkpoint instead of P3. No new training or benchmark inputs.'}
    output.mkdir(parents=True,exist_ok=False);(output/'inputs').mkdir();write_json(output/'inputs/plan.json',plan)
    write_json(output/'freeze.json',dict(source=sources(),parent_plan_sha256=sha256_file(PARENT/'inputs/plan.json'),
        parent_predictions_sha256=status['prediction_sha256'],local_labels_sha256=sha256_file(PARENT/'local_labels.json'),
        original_checkpoint=old['checkpoint'],original_identity_plan_sha256=sha256_file(STOCK),gate=GATE,
        rule='Original I72 presence and source gates unchanged, plus presence and source no lower than P3. Passing requires a fresh mechanism confirmation, never immediate heldout.',
        scope='Existing frozen weights only. Does not replace P3 base root probabilities or gates. Already observed mechanism cases; adaptation diagnostic, not fresh generalization.'))
    print(json.dumps(dict(calls=len(plan['cases']),plan_sha256=sha256_file(output/'inputs/plan.json'))))


def score(root,output):
    p=read_json(root/'inputs/plan.json');validate(p);f=read_json(root/'freeze.json')
    if f['source']!=sources() or f['gate']!=GATE or p['checkpoint']!=f['original_checkpoint']:raise ValueError('stock control freeze changed')
    if sha256_file(STOCK)!=f['original_identity_plan_sha256'] or sha256_file(PARENT/'inputs/plan.json')!=f['parent_plan_sha256']:raise ValueError('parent identity changed')
    status,raw=sealed_run(root/'run');previous_status,previous=sealed_run(PARENT/'run')
    if status['plan_sha256']!=sha256_file(root/'inputs/plan.json') or list(raw)!=[c['trace_id'] for c in p['cases']]:raise ValueError('complete original-checkpoint run required')
    if previous_status['prediction_sha256']!=f['parent_predictions_sha256']:raise ValueError('P3 outputs changed')
    pending=[]
    for fixture in read_json(PARENT/'public_fixture.json'):
        key=fixture['trace_id'];arms={}
        for model,rr in [('p3',previous),('stock',raw)]:
            answers={n:rr[key+'__'+n]['response']['answers']['presence'] for n in ('s0001','s0002')}
            source,used=source_from_answers(answers['s0001'],answers['s0002'])
            direct=rr[key+'__root']['response']['answers']['source']['choice']
            arms[model]=dict(answers=answers,source=source,direct=direct,replayed_queries=used,
                replayed_selected_ms=sum(rr[key+'__'+n]['latency_ms'] for n in used))
        pending.append(dict(trace_id=key,family=fixture['family'],arms=arms))
    output.mkdir(parents=True,exist_ok=False);write_jsonl(output/'decisions.jsonl',pending)
    write_json(output/'seal.json',dict(decision_sha256=sha256_file(output/'decisions.jsonl'),new_prediction_sha256=status['prediction_sha256'],freeze_sha256=sha256_file(root/'freeze.json')))
    if sha256_file(PARENT/'local_labels.json')!=f['local_labels_sha256']:raise ValueError('labels changed')
    labels=read_json(PARENT/'local_labels.json');scored=[{**r,'label':labels[r['trace_id']]} for r in pending];metrics={}
    for model in ('p3','stock'):
        presence={c:sum(r['label']['presence'][n]==c and r['arms'][model]['answers'][n]['choice']==c for r in scored for n in ('s0001','s0002')) for c in PRESENCE}
        false_yes=sum(r['label']['presence'][n]!='yes' and r['arms'][model]['answers'][n]['choice']=='yes' for r in scored for n in ('s0001','s0002'))
        methods={}
        for method in ('direct','source'):
            per={c:sum(r['label']['source']==c and r['arms'][model][method]==c for r in scored) for c in ('s0001','s0002','s0003','unclear')}
            regress=sum(r['arms'][model]['direct']==r['label']['source'] and r['arms'][model][method]!=r['label']['source'] for r in scored)
            false_unknown=sum(r['label']['source']=='unclear' and r['arms'][model][method]!='unclear' for r in scored)
            methods[method]=dict(n=32,correct=sum(per.values()),per_class=per,regressions_from_direct=regress,false_certain_on_unknown=false_unknown,
                passed=sum(per.values())>=GATE['root_correct'] and min(per.values())>=GATE['root_minimum_per_class'] and regress<=GATE['maximum_root_regressions'] and false_unknown<=GATE['maximum_false_certain_unknown'])
        pres_pass=sum(presence.values())>=GATE['presence_correct'] and all(presence[k]>=v for k,v in GATE['presence_per_class'].items()) and false_yes<=GATE['maximum_false_yes']
        metrics[model]=dict(presence=dict(n=64,correct=sum(presence.values()),per_class=presence,false_yes=false_yes,passed=pres_pass),methods=methods)
    stock=metrics['stock'];p3=metrics['p3']
    allowed=stock['presence']['passed'] and stock['methods']['source']['passed'] and stock['presence']['correct']>=p3['presence']['correct'] and stock['methods']['source']['correct']>=p3['methods']['source']['correct']
    report=dict(metrics=metrics,fresh_confirmation_allowed=allowed,heldout_allowed=False,actual_new_calls=len(raw),
        mean_call_ms=sum(r['latency_ms'] for r in raw.values())/len(raw),
        peak_allocated_mib=max(r['response']['measurement']['peak_vram_mb'] for r in raw.values()),scope=f['scope'])
    write_jsonl(output/'scored.jsonl',scored);write_json(output/'metrics.json',report);print(json.dumps(report,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('phase',choices=('prepare','score'));p.add_argument('--output',type=Path,required=True);p.add_argument('--root',type=Path)
    a=p.parse_args()
    if a.phase=='prepare':prepare(a.output)
    else:score(a.root,a.output)
