"""Original root review with scoped audit framing, conditional on I77 compatibility."""
import argparse
import json
from pathlib import Path
from p3f_common import ROOT
from fa_exp.io import read_json,read_jsonl,write_json,write_jsonl,sha256_file
from p5_context_pilot import sealed_run
from p5_prefix_run import validate
from p5_scoped_prefix_control import audit as scoped_audit
from p5_root_prefix_control import choose
from p5_reasoning_sampling import sampler_seed

PARENT=ROOT/'results/p5_root_prefix_control_v1'
STRICT=ROOT/'results/p5_evidence_envelope_v1/comparison/decisions.jsonl'
MECHANISM=ROOT/'results/p5_scoped_prefix_v1/comparison/metrics.json'


def sources():
    return {n:sha256_file(ROOT/'scripts'/n) for n in (Path(__file__).name,'p5_scoped_prefix_control.py',
        'p5_reasoning_prompt_scoped.py','p5_scoped_prefix_engine.py','serve_qwen_scoped.py','p5_prefix_run_scoped.py')}


def prepare(output):
    p=read_json(PARENT/'inputs/plan.json');validate(p);status,_=sealed_run(PARENT/'run')
    cases=[]
    for c in p['cases']:
        current={k:v for k,v in c.items() if k not in ('input_tokens','prompt_sha256','maximum_conditioned_tokens')}
        current['paired_seed']=sampler_seed(c['request']);cases.append(current)
    draft={**p,'cases':cases,'source':{**p['source'],**sources()},'primary':'scoped_think_gated',
        'mechanism_gate':'I77 scoped_guarded compatibility must pass before activation',
        'scope':'Same I64 raw states/questions/candidate order and sampling seed. Only scoped chat framing changes. Same total4096/thought1024; no extra evidence, no fine tuning. Same 140 denominator and 17 reviewed traces.',
        'formatter':'p5_reasoning_prompt_scoped.qwen_prompt'}
    output.mkdir(parents=True,exist_ok=False);write_json(output/'draft_plan.json',draft)
    write_json(output/'freeze.json',dict(source=sources(),parent_plan_sha256=sha256_file(PARENT/'inputs/plan.json'),
        parent_prediction_sha256=status['prediction_sha256'],parent_decisions_sha256=sha256_file(PARENT/'comparison/decisions.jsonl'),
        strict_sha256=sha256_file(STRICT),primary=draft['primary'],
        gate='I77 compatibility first. Primary Step strictly above base, excerpt, original4B thinking and strict-text local+position; Joint no lower and zero base-correct harm. No switch to best prefix/direct/hybrid after scoring.',
        scope='Explicit prompt-interface control on reused development, not a new graph algorithm or blind validation. Any heldout requires a separately frozen plan after this gate.'))
    print(json.dumps(dict(calls=len(cases),draft_sha256=sha256_file(output/'draft_plan.json'))))


def activate(root,output):
    gate=read_json(MECHANISM);f=read_json(root/'freeze.json')
    if not gate['development_control_allowed'] or gate['primary']!='scoped_guarded':raise ValueError('I77 compatibility failed')
    if f['source']!=sources():raise ValueError('frozen source changed')
    p=read_json(root/'audited/plan.json');validate(p);old=read_json(PARENT/'inputs/plan.json')
    if len(p['cases'])!=len(old['cases']):raise ValueError('case population changed')
    for a,b in zip(p['cases'],old['cases'],strict=True):
        if a['trace_id']!=b['trace_id'] or a['request']!=b['request'] or a['paired_seed']!=sampler_seed(b['request']):raise ValueError('raw request or seed changed')
    p['scoped_mechanism_gate_sha256']=sha256_file(MECHANISM)
    output.mkdir(parents=True,exist_ok=False);write_json(output/'plan.json',p)
    print(json.dumps(dict(calls=len(p['cases']),plan_sha256=sha256_file(output/'plan.json'))))


def score(root,output):
    from prepare_p3_pilot import selected_labels
    from p5_transport_calibrate import evaluate
    p=read_json(root/'inputs/plan.json');validate(p);f=read_json(root/'freeze.json')
    if f['source']!=sources() or sha256_file(MECHANISM)!=p['scoped_mechanism_gate_sha256'] or not read_json(MECHANISM)['development_control_allowed']:raise ValueError('compatibility gate or source changed')
    for path,key in [(PARENT/'inputs/plan.json','parent_plan_sha256'),(PARENT/'comparison/decisions.jsonl','parent_decisions_sha256'),(STRICT,'strict_sha256')]:
        if sha256_file(path)!=f[key]:raise ValueError('parent changed')
    status,raw=sealed_run(root/'run');oldstatus,oldraw=sealed_run(PARENT/'run')
    if status['plan_sha256']!=sha256_file(root/'inputs/plan.json') or list(raw)!=[c['trace_id'] for c in p['cases']]:raise ValueError('unsealed new run')
    if oldstatus['prediction_sha256']!=f['parent_prediction_sha256']:raise ValueError('old run changed')
    for c in p['cases']:
        response=raw[c['trace_id']]['response'];old=oldraw[c['trace_id']]['response']
        if c['mode']=='think' and response['valid_output'] and response['sampling']!=old['sampling']:raise ValueError('paired sampler changed')
    old={r['trace_id']:r for r in read_jsonl(PARENT/'comparison/decisions.jsonl')};strict={r['trace_id']:r for r in read_jsonl(STRICT)};pending=[]
    for row in p['records']:
        key=row['trace_id'];base=row['base_answer']['choice']
        choices=dict(p3_kev=base,excerpt_review=old[key]['selected']['excerpt_review'],original_think_gated=old[key]['selected']['think_gated'],
            strict_text_local_position=strict[key]['selected']['fixed_text_local_position']);answers={}
        for mode in ('direct','think'):
            response=raw.get(key+'__'+mode,{}).get('response');a=response['answers']['decisive_step'] if response and response['valid_output'] else None
            answers[mode]=a;choices[f'scoped_{mode}_raw']=a['choice'] if a else base;choices[f'scoped_{mode}_gated']=choose(a,base)
        if any(c not in row['pool'] for c in choices.values()):raise ValueError('outside frozen candidate pool')
        if row['route']!='review' and any(c!=base for c in choices.values()):raise ValueError('route changed')
        pending.append(dict(trace_id=key,selected=choices,answers=answers,route=row['route']))
    output.mkdir(parents=True,exist_ok=False);write_jsonl(output/'decisions.jsonl',pending)
    write_json(output/'seal.json',dict(decisions_sha256=sha256_file(output/'decisions.jsonl'),prediction_sha256=status['prediction_sha256'],freeze_sha256=sha256_file(root/'freeze.json'),private_labels_read=False))
    labels=selected_labels({r['trace_id'] for r in p['records']});metrics={};scored=[]
    for method in pending[0]['selected']:
        metrics[method],ss=evaluate(p['records'],{r['trace_id']:r['selected'][method] for r in pending},labels);scored.extend({**r,'method':method} for r in ss)
    main=metrics[f['primary']];controls=('p3_kev','excerpt_review','original_think_gated','strict_text_local_position')
    report=dict(metrics=metrics,primary=f['primary'],heldout_allowed=main['harmed']==0 and all(main['step']>metrics[c]['step'] and main['joint']>=metrics[c]['joint'] for c in controls),
        actual_new_model_calls=len(raw),mean_added_ms_per_development_trace={mode:sum(r['latency_ms'] for k,r in raw.items() if k.endswith('__'+mode))/140 for mode in ('direct','think')},
        peak_allocated_mib=max(r['response']['measurement']['peak_vram_mb'] for r in raw.values()),scope=f['scope'])
    write_jsonl(output/'scored.jsonl',scored);write_json(output/'metrics.json',report);print(json.dumps(report,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('phase',choices=('prepare','audit','activate','score'));p.add_argument('--output',type=Path,required=True);p.add_argument('--root',type=Path);p.add_argument('--plan',type=Path);a=p.parse_args()
    if a.phase=='prepare':prepare(a.output)
    elif a.phase=='audit':scoped_audit(a.plan,a.output)
    elif a.phase=='activate':activate(a.root,a.output)
    else:score(a.root,a.output)
