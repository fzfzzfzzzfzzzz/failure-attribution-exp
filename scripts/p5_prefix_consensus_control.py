"""Exploratory prefix-consensus control with a preregistered training safety gate."""
import argparse
import json
from pathlib import Path
import time
from p3f_common import ROOT
from fa_exp.io import read_json, read_jsonl, write_json, write_jsonl, sha256_file
from p5_context_pilot import sealed_run
from p5_prefix_run import validate
from p5_root_prefix_control import choose
from p5_observation_position import observation_nodes, select
from p5_transport_calibrate import evaluate

DEST=ROOT/'results/p5_prefix_consensus_v1'
TRAIN=ROOT/'results/p5_root_risk_v1'
DEV=ROOT/'results/p5_root_prefix_control_v1'
FEATURES=ROOT/'results/p5_transport_v1/features'
LOCAL=ROOT/'results/p5_train_goal_v1/comparison/decisions.jsonl'
STRICT=ROOT/'results/p5_evidence_envelope_v1/comparison/decisions.jsonl'
PREFIXES=('0','128','512','1024')


def consensus(response,base):
    if not response or not response.get('valid_output'):
        return base,'invalid_or_not_queried'
    readouts=response.get('readouts',{})
    if any(k not in readouts for k in PREFIXES):
        raise ValueError('complete saved prefix readouts required')
    answers=[readouts[k]['answer'] for k in PREFIXES]
    if len({a['choice'] for a in answers})!=1:
        return base,'prefix_disagreement'
    picked=choose(answers[-1],base)
    return picked,'unanimous_final_gated' if picked!=base else 'unanimous_keep_base'


def sources():
    return {n:sha256_file(ROOT/'scripts'/n) for n in (
        Path(__file__).name,'p5_root_prefix_control.py','p5_observation_position.py','p5_transport_calibrate.py')}


def paths():
    return [TRAIN/'audited/audited_plan.json',DEV/'inputs/plan.json',DEV/'run/predictions.jsonl',
        FEATURES/'manifest.json',FEATURES/'train_features.jsonl',FEATURES/'dev_features.jsonl',
        FEATURES/'train_public_views.jsonl',LOCAL,STRICT]


def freeze():
    DEST.mkdir(parents=True,exist_ok=False)
    write_json(DEST/'freeze.json',dict(source=sources(),parent_hashes={str(p.relative_to(ROOT)):sha256_file(p) for p in paths()},
        prefixes=list(PREFIXES),probability=.55,margin=.15,
        primary='strict_then_consensus',
        rule='Keep the original strict-text local+position decision if it replaces base; otherwise accept the 1024 gated root only when all four original prefix top choices agree. No chosen prefix or threshold search.',
        training_gate='Consensus alone must improve calibration Step with zero harm and nonlower Joint; internal validation must have zero harm and nonlower Step/Joint. The hybrid must not lose Step/Joint or harm any strict-control-correct case in either partition. All decisions sealed before scoring.',
        development_gate='Only after the training gate: hybrid Step strictly above strict-text local+position, base, excerpt and original Qwen gated; Joint nonlower; zero base-correct harms. Otherwise no heldout.',
        scope='Motivated by already observed development prefix drift. Exploratory known consistency filter, not a novel graph algorithm or independent development test. Training partition already seen by P3. No finetuning, new prompt, evidence or model calls.'))
    print(json.dumps(dict(freeze_sha256=sha256_file(DEST/'freeze.json'),status='prepared_not_scored')))


def check():
    f=read_json(DEST/'freeze.json')
    if f['source']!=sources():raise ValueError('frozen source changed')
    for p,h in f['parent_hashes'].items():
        if sha256_file(ROOT/p)!=h:raise ValueError('parent changed: '+p)
    return f


def score(output):
    check();all_rows={};all_decisions={};parents={}
    local={r['trace_id']:r for r in read_jsonl(LOCAL)}
    views={r['trace_id']:r['path_request'] for r in read_jsonl(FEATURES/'train_public_views.jsonl')}
    strict_dev={r['trace_id']:r for r in read_jsonl(STRICT)}
    old_dev={r['trace_id']:r for r in read_jsonl(DEV/'comparison/decisions.jsonl')}
    for split,plan_path,run in [('train',TRAIN/'audited/audited_plan.json',TRAIN/'run'),('dev',DEV/'inputs/plan.json',DEV/'run')]:
        p=read_json(plan_path);validate(p);status,raw=sealed_run(run)
        if status['plan_sha256']!=sha256_file(plan_path) or list(raw)!=[c['trace_id'] for c in p['cases']]:
            raise ValueError('full sealed parent run required')
        rows=list(read_jsonl(FEATURES/f'{split}_features.jsonl'));pending=[]
        for r in rows:
            started=time.perf_counter_ns();key=r['trace_id'];base=r['base_answer']['choice']
            response=raw.get(key+'__think',{}).get('response')
            selected,reason=consensus(response,base)
            if r['route']!='review' and selected!=base:raise ValueError('route changed')
            if split=='train':
                path=views[key];state=path['state'] if path else None
                goal=local[key]['selected']['expanded_goal']
                position=select(base,r['pool'],observation_nodes(state)) if r['route']=='review' else base
                strict=goal if goal!=base else position
            else:strict=strict_dev[key]['selected']['fixed_text_local_position']
            choices=dict(p3_kev=base,consensus=selected,strict_text_local_position=strict,
                strict_then_consensus=strict if strict!=base else selected,
                qwen_gated=choose(response['answers']['decisive_step'],base) if response and response['valid_output'] else base)
            if split=='dev':choices['excerpt_review']=old_dev[key]['selected']['excerpt_review']
            if any(s not in r['pool'] for s in choices.values()):raise ValueError('outside frozen pool')
            pending.append(dict(trace_id=key,selected=choices,reason=reason,route=r['route'],
                cpu_ms=(time.perf_counter_ns()-started)/1e6))
        all_rows[split]=rows;all_decisions[split]=pending
        parents[split]=dict(prediction_sha256=status['prediction_sha256'],plan_sha256=sha256_file(plan_path),
            actual_parent_requests=len(raw),measured_all_thinking_ms=sum(r['latency_ms'] for k,r in raw.items() if k.endswith('__think')),
            peak_allocated_mib=max(r['response']['measurement']['peak_vram_mb'] for r in raw.values()))
    output.mkdir(parents=True,exist_ok=False)
    for split,rows in all_decisions.items():write_jsonl(output/f'{split}_decisions.jsonl',rows)
    write_json(output/'seal.json',dict(freeze_sha256=sha256_file(DEST/'freeze.json'),parents=parents,
        decisions={s:sha256_file(output/f'{s}_decisions.jsonl') for s in all_decisions},private_labels_read=False))
    from prepare_p3_pilot import selected_labels
    train_labels=selected_labels({r['trace_id'] for r in all_rows['train']});metrics={};scored=[];safety={}
    for partition in ('calibration','validation'):
        rows=[r for r in all_rows['train'] if r['calibration_partition']==partition];dd=all_decisions['train'];metrics[partition]={};by_method={}
        for method in dd[0]['selected']:
            metrics[partition][method],ss=evaluate(rows,{r['trace_id']:r['selected'][method] for r in dd},train_labels)
            by_method[method]={r['trace_id']:r for r in ss};scored.extend({**r,'method':method,'partition':partition} for r in ss)
        m=metrics[partition];c=m['consensus'];base=m['p3_kev'];hy=m['strict_then_consensus'];st=m['strict_text_local_position']
        regressions=sum(by_method['strict_text_local_position'][k]['step_correct'] and not by_method['strict_then_consensus'][k]['step_correct'] for k in by_method['p3_kev'])
        passed=c['harmed']==0 and c['step']>=base['step'] and c['joint']>=base['joint'] and hy['step']>=st['step'] and hy['joint']>=st['joint'] and regressions==0
        if partition=='calibration':passed &= c['step']>base['step']
        safety[partition]=dict(passed=bool(passed),strict_correct_regressions=regressions)
    train_passed=all(s['passed'] for s in safety.values())
    write_json(output/'training_gate.json',dict(metrics=metrics,safety=safety,passed=train_passed,
        decision_seal_sha256=sha256_file(output/'seal.json')))
    # Development is only descriptive if training safety failed. It never repairs the gate.
    rows=all_rows['dev'];dd=all_decisions['dev'];labels=selected_labels({r['trace_id'] for r in rows});metrics['dev']={}
    for method in dd[0]['selected']:
        metrics['dev'][method],ss=evaluate(rows,{r['trace_id']:r['selected'][method] for r in dd},labels)
        scored.extend({**r,'method':method,'partition':'dev'} for r in ss)
    main=metrics['dev']['strict_then_consensus'];controls=('strict_text_local_position','p3_kev','excerpt_review','qwen_gated')
    gate=train_passed and main['harmed']==0 and all(main['step']>metrics['dev'][m]['step'] and main['joint']>=metrics['dev'][m]['joint'] for m in controls)
    result=dict(metrics=metrics,training_safety=safety,training_passed=train_passed,heldout_allowed=bool(gate),
        new_model_calls=0,parents=parents,mean_added_thinking_ms=parents['dev']['measured_all_thinking_ms']/len(rows),
        mean_cpu_ms=sum(r['cpu_ms'] for r in dd)/len(dd),
        actual_cost_scope='Uses all already completed root calls; no fictitious early stopping or deployed conditional-call savings. Historical strict-local cost remains additional.',
        limitation='Known prefix consistency heuristic motivated on reused development data. No causal or novel graph claim; unchanged full 1024 primary budget. Failing training gate cannot be overridden by development gains.')
    write_jsonl(output/'scored.jsonl',scored);write_json(output/'metrics.json',result)
    print(json.dumps(result,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('phase',choices=('freeze','score'));p.add_argument('--output',type=Path)
    a=p.parse_args()
    if a.phase=='freeze':freeze()
    else:score(a.output)
