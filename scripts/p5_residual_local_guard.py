"""Localize only the native uncertainty guard; preserve the saved thinking judge."""
import argparse
import json
from pathlib import Path
import re
import time
from p3f_common import ROOT,frozen
from fa_exp.io import read_json,read_jsonl,write_json,write_jsonl,sha256_file,digest
from fa_exp.prompts.build import Encoder
from p2_common import body_hash
from p5_context_pilot import sealed_run
from p5_fixed_requests import validate as nv
from p5_prefix_run import validate as qv
from p5_local_goal import extract
from p5_residual_origin_control_v2 import decisions as full_decisions

PARENT=ROOT/'results/p5_residual_origin_v2'
CONSENSUS=ROOT/'results/p5_prefix_consensus_v1/comparison'
FEATURES=ROOT/'results/p5_transport_v1/features'
PRIMARY='strict_graph_local_guard'


def local_view(state,previous,challenger):
    pieces=[];audits=[];task=None
    for node in (previous,challenger):
        tt,body,audit=extract(state,node)
        if task is not None and tt!=task:raise ValueError('task span changed')
        task=tt
        matches=list(re.finditer(r'(?m)^'+re.escape(node)+r' \| Agent [^\n]+\n',state))
        if len(matches)!=1:raise ValueError('ambiguous observed node header')
        pieces.append(matches[0].group(0)+body);audits.append(audit)
    result='Task:\n'+task+'\n\nObserved trajectory:\n'+''.join(pieces)
    return result,dict(original_state_sha256=digest(state),local_state_sha256=digest(result),exact_spans=audits,
        scope='Exact task and two observed node spans selected from the unchanged frozen path. No new raw-log text, completion of clipped text, or new graph edges.')


def sources():
    return {n:sha256_file(ROOT/'scripts'/n) for n in (Path(__file__).name,'p5_residual_origin_control_v2.py','p5_local_goal.py')}


def prepare(root):
    if read_json(PARENT/'train_comparison/metrics.json')['development_allowed']:raise ValueError('this control is registered for the failed parent guard')
    root.mkdir(parents=True,exist_ok=False);encoder=Encoder(ROOT/frozen()['prompt_config']['tokenizer_json']);parents={};summary={}
    for split in ('train','dev'):
        path=PARENT/f'{split}_native_inputs/plan.json';old=read_json(path);nv(old)
        eligibility=read_json(PARENT/f'{split}_eligibility.json');by={r['trace_id']:r for r in eligibility['records']}
        cases=[];audits=[]
        for c in old['cases']:
            key=c['trace_id'];e=by[key];state,audit=local_view(c['request']['state'],e['previous'],e['challenger'])
            request={**c['request'],'state':state};tokens=encoder.count_request(request)
            if tokens>4096 or tokens>c['input_tokens']:raise ValueError('local view must fit original cap and not increase input')
            local={**c,'trace_id':key+'__local','original_id':key,'request':request,'request_sha256':body_hash(request),'input_tokens':tokens,'span_audit':audit}
            full={**c,'trace_id':key+'__full','original_id':key}
            cases.extend([full,local] if split=='dev' else [local]);audits.append(dict(trace_id=key,full_tokens=c['input_tokens'],local_tokens=tokens,**audit))
        np={**old,'cases':cases,'source':{**old['source'],**sources()},'scope':'I92 local native guard; underlying full candidate pools/path evidence remain fixed. Local reader receives an explicitly declared subset. Original four-class question and option order unchanged.'}
        target=root/f'{split}_native_inputs';target.mkdir();write_json(target/'plan.json',np)
        write_json(root/f'{split}_eligibility.json',eligibility);write_json(root/f'{split}_span_audit.json',audits)
        for p in (path,PARENT/f'{split}_eligibility.json',CONSENSUS/f'{split}_decisions.jsonl',FEATURES/f'{split}_features.jsonl'):
            parents[str(p.relative_to(ROOT))]=sha256_file(p)
        summary[split]=dict(new_native_calls=len(cases),full_denominator=len(eligibility['parity']),eligible=len(by),max_local_tokens=max(r['local_tokens'] for r in audits))
    qp_path=PARENT/'dev_qwen_inputs/plan.json';qp=read_json(qp_path);qv(qp)
    qp.update(source={**qp['source'],**sources()},scope='I92 conditional development judge. Same original full-path requests and hash-derived seeds as unexecuted I90 prepared queries. This protocol has its own training gate; I90 remains failed.')
    (root/'dev_qwen_inputs').mkdir();write_json(root/'dev_qwen_inputs/plan.json',qp)
    parents[str(qp_path.relative_to(ROOT))]=sha256_file(qp_path)
    for name in ('native','qwen'):
        p=PARENT/f'train_{name}_inputs/plan.json';status,_=sealed_run(PARENT/f'train_{name}_run')
        if status['plan_sha256']!=sha256_file(p):raise ValueError('parent inference incomplete')
        for pp in (p,PARENT/f'train_{name}_run/predictions.jsonl',PARENT/f'train_{name}_run/status.json'):
            parents[str(pp.relative_to(ROOT))]=sha256_file(pp)
    write_json(root/'freeze.json',dict(source=sources(),parents=parents,primary=PRIMARY,summary=summary,
        new_training_calls=8,new_development_calls_if_activated=6,
        rule='Same I90 proposal/edge/strict-priority rule. Change only native unclear veto to a reader of exact task+previous+challenger spans; keep the saved full-state scoped thinking classification and sampler unchanged. Native local-only and no-edge controls remain descriptive.',
        gate='Calibration primary Step strictly above strict control, Joint nonlower, zero new strict-correct regressions. Internal validation nonlower Step/Joint and zero such regressions. Development requires primary Step above strict, Joint nonlower, zero base-correct harm, and nonlower Step/Joint than edge-only, full-guard and no-edge controls. Only then register heldout.',
        scope='Exploratory evidence-view ablation, not identical per-call state or a new graph algorithm. The available frozen path envelope and root pools/routes do not change. No hidden task answers, label-based selection, new model weights or extra logs. Existing I90 failure remains unchanged.'))
    print(json.dumps(dict(summary=summary,freeze_sha256=sha256_file(root/'freeze.json')),indent=2))


def check(root):
    f=read_json(root/'freeze.json')
    if f['source']!=sources():raise ValueError('source changed')
    for p,h in f['parents'].items():
        if sha256_file(ROOT/p)!=h:raise ValueError('parent changed: '+p)
    for split in ('train','dev'):
        if sha256_file(root/f'{split}_eligibility.json')!=sha256_file(PARENT/f'{split}_eligibility.json'):
            raise ValueError('frozen eligibility changed')
    return f


def activate(root):
    check(root);m=root/'train_comparison/metrics.json'
    if not read_json(m)['development_allowed']:raise ValueError('new training gate failed')
    target=root/'dev_activation';target.mkdir(exist_ok=False)
    write_json(target/'activation.json',dict(training_metrics_sha256=sha256_file(m),freeze_sha256=sha256_file(root/'freeze.json')))


def read_run(path,run,validator):
    p=read_json(path);validator(p);status,raw=sealed_run(run)
    if status['plan_sha256']!=sha256_file(path) or list(raw)!=[c['trace_id'] for c in p['cases']]:raise ValueError('complete sealed execution required')
    return status,raw


def score(root,split,output):
    from prepare_p3_pilot import selected_labels
    from p5_transport_calibrate import evaluate
    f=check(root)
    if split=='dev':
        a=read_json(root/'dev_activation/activation.json')
        if a['training_metrics_sha256']!=sha256_file(root/'train_comparison/metrics.json') or not read_json(root/'train_comparison/metrics.json')['development_allowed']:raise ValueError('development not activated')
    ns,native=read_run(root/f'{split}_native_inputs/plan.json',root/f'{split}_native_run',nv)
    qs,qwen=read_run((PARENT if split=='train' else root)/f'{split}_qwen_inputs/plan.json',(PARENT if split=='train' else root)/f'{split}_qwen_run',qv)
    if split=='train':_,old_native=read_run(PARENT/'train_native_inputs/plan.json',PARENT/'train_native_run',nv)
    rows=list(read_jsonl(FEATURES/f'{split}_features.jsonl'));old={r['trace_id']:r for r in read_jsonl(CONSENSUS/f'{split}_decisions.jsonl')}
    eligibility={r['trace_id']:r for r in read_json(root/f'{split}_eligibility.json')['records']};pending=[]
    for r in rows:
        started=time.perf_counter_ns();key=r['trace_id'];local=full=thinking=None;e=eligibility.get(key)
        if e:
            local=native[key+'__local']['response']['answers']['error_origin']['choice']
            full=(old_native[key] if split=='train' else native[key+'__full'])['response']['answers']['error_origin']['choice']
            qr=qwen[key+'__think']['response'];thinking=qr['answers']['decisive_step']['choice'] if qr['valid_output'] else None
        dd=full_decisions(r,old[key],e,full,thinking);ld=full_decisions(r,old[key],e,local,thinking)
        choices=dict(p3_kev=dd['p3_kev'],strict_text_local_position=dd['strict_text_local_position'],
            strict_edge_gate=dd['strict_edge_gate'],strict_graph_full_guard=dd['strict_graph_verified'],
            strict_graph_local_guard=ld['strict_graph_verified'],strict_local_guard_without_edge=ld['strict_verified_without_edge'],
            strict_local_native_only=ld['strict_native_origin'])
        if any(v not in r['pool'] for v in choices.values()):raise ValueError('candidate pool changed')
        if r['route']!='review' and any(v!=r['base_answer']['choice'] for v in choices.values()):raise ValueError('route changed')
        pending.append(dict(trace_id=key,selected=choices,local_native=local,full_native=full,full_thinking=thinking,eligibility=e,cpu_ms=(time.perf_counter_ns()-started)/1e6))
    output.mkdir(parents=True,exist_ok=False);write_jsonl(output/'decisions.jsonl',pending)
    write_json(output/'seal.json',dict(decisions_sha256=sha256_file(output/'decisions.jsonl'),new_native_prediction=ns['prediction_sha256'],qwen_prediction=qs['prediction_sha256'],freeze_sha256=sha256_file(root/'freeze.json'),private_labels_read=False))
    labels=selected_labels({r['trace_id'] for r in rows});metrics={};safety={};scored=[]
    for partition in (('calibration','validation') if split=='train' else ('dev',)):
        rr=[r for r in rows if r.get('calibration_partition')==partition] if split=='train' else rows
        metrics[partition]={};outcomes={}
        for method in pending[0]['selected']:
            metrics[partition][method],ss=evaluate(rr,{r['trace_id']:r['selected'][method] for r in pending},labels)
            outcomes[method]={r['trace_id']:r for r in ss};scored.extend({**r,'method':method,'partition':partition} for r in ss)
        regress=[k for k,v in outcomes['strict_text_local_position'].items() if v['step_correct'] and not outcomes[PRIMARY][k]['step_correct']]
        main=metrics[partition][PRIMARY];strict=metrics[partition]['strict_text_local_position']
        passed=not regress and main['step']>=strict['step'] and main['joint']>=strict['joint']
        if partition!='validation':passed=passed and main['step']>strict['step']
        if split=='dev':passed=passed and main['harmed']==0 and all(main['step']>=metrics[partition][c]['step'] and main['joint']>=metrics[partition][c]['joint'] for c in ('strict_edge_gate','strict_graph_full_guard','strict_local_guard_without_edge'))
        safety[partition]=dict(passed=bool(passed),strict_correct_regressions=regress)
    calls=list(native.values())+(list(qwen.values()) if split=='dev' else [])
    result=dict(primary=PRIMARY,metrics=metrics,safety=safety,development_allowed=split=='train' and all(v['passed'] for v in safety.values()),
        heldout_allowed=split=='dev' and all(v['passed'] for v in safety.values()),actual_new_calls=len(calls),
        mean_new_ms_per_trace=sum(r['latency_ms'] for r in calls)/len(rows),peak_new_allocated_mib=max(r['response']['measurement']['peak_vram_mb'] for r in calls),
        reused_training_judge_ms=sum(r['latency_ms'] for r in qwen.values()) if split=='train' else 0,
        scope=f['scope'],cost_note='Historical strict-local and full root proposal inference remain additional. All actually executed full/native controls are counted; no hypothetical conditional deployment saving is claimed.')
    write_jsonl(output/'scored.jsonl',scored);write_json(output/'metrics.json',result);print(json.dumps(result,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('phase',choices=('prepare','activate','score'));p.add_argument('--root',type=Path,required=True)
    p.add_argument('--split',choices=('train','dev'));p.add_argument('--output',type=Path);a=p.parse_args()
    if a.phase=='prepare':prepare(a.root)
    elif a.phase=='activate':activate(a.root)
    else:score(a.root,a.split,a.output)
