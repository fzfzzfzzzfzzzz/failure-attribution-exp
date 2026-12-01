"""Matched 4B/9B capacity diagnostic on the unchanged development review bank."""
import argparse
import hashlib
import json
from pathlib import Path
from p3f_common import ROOT
from fa_exp.io import read_json, read_jsonl, write_json, write_jsonl, sha256_file
from p2_common import body_hash
from p5_context_pilot import sealed_run
from p5_prefix_run import validate
from p5_capacity9b_engine import paired_request, qwen_prompt, REVISION
from p5_reasoning_sampling import sampler_seed
from p5_root_prefix_control import choose

PARENT = ROOT / 'results/p5_root_prefix_control_v1'
STRICT = ROOT / 'results/p5_evidence_envelope_v1/comparison/decisions.jsonl'
MANIFEST = ROOT / 'models/qwen_capacity9b_manifest.json'


def sources():
    return {n:sha256_file(ROOT/'scripts'/n) for n in (Path(__file__).name,
        'p5_capacity9b_engine.py','serve_qwen_capacity9b.py','p5_prefix_run_capacity9b.py')}


def prepare(output):
    parent = read_json(PARENT/'inputs/plan.json'); validate(parent)
    status, raw = sealed_run(PARENT/'run')
    if status['plan_sha256'] != sha256_file(PARENT/'inputs/plan.json'):
        raise ValueError('4B parent not sealed')
    cases=[]
    for c in parent['cases']:
        req={**c['request'],'model':c['request']['model'].replace('qwen3.5-4b:','qwen3.5-9b:')}
        if paired_request(req)!=c['request']:raise ValueError('unpaired input')
        cases.append({**c,'request':req,'request_sha256':body_hash(req),
            'paired_4b_request_sha256':c['request_sha256'],
            'paired_sampler_seed':sampler_seed(c['request']),
            'paired_prompt_sha256':c['prompt_sha256'],
            'paired_input_tokens':c['input_tokens']})
    plan={**parent,'cases':cases,'source':{**parent['source'],**sources()},
        'qwen_revision':REVISION,'qwen_manifest_sha256':None,
        'mechanism_gate':'Capacity diagnostic of the already completed I64 review; no new component algorithm is promoted.',
        'primary':'capacity9b_think_gated',
        'scope':'Only checkpoint size changes. Exact paired prompt bytes, token IDs, candidate order, total4096, thought1024, sampling seeds and root gates must match 4B. Same 140 development denominator, 17 actual review traces and 34 paired direct/think requests. Capacity evidence, not a novel attribution algorithm.'}
    output.mkdir(parents=True,exist_ok=False);write_json(output/'draft_plan.json',plan)
    write_json(output/'freeze.json',dict(source=sources(),parent_plan_sha256=sha256_file(PARENT/'inputs/plan.json'),
        parent_prediction_sha256=status['prediction_sha256'],parent_decisions_sha256=sha256_file(PARENT/'comparison/decisions.jsonl'),
        strict_control_sha256=sha256_file(STRICT),primary=plan['primary'],
        gate='Gated 9B thinking Step strictly greater than base, excerpt, 4B gated thinking and strict-text local+position; Joint no lower than every control; zero base-correct harms. No threshold search. Only such net improvement allows a separately frozen heldout plan.',
        limitations='Observed development data; not independent discovery validation. Model size, architecture width and pretrained checkpoint differ; this does not isolate a pure causal effect of parameter count. A capacity improvement is not a new graph algorithm.'))
    print(json.dumps(dict(calls=len(cases),records=len(plan['records']),draft_sha256=sha256_file(output/'draft_plan.json'))))


def audit(path,output):
    from transformers import AutoTokenizer
    from p2_common import JsonChoiceGrammar
    from p5_prefix_readout import EARLY_STOP
    from p5_reasoning_prompt import qwen_prompt as old_prompt
    plan=read_json(path);validate(plan);manifest=read_json(MANIFEST)
    old_manifest=read_json(ROOT/'models/qwen_p2_manifest.json')
    if manifest['revision']!=REVISION or manifest['repo']!='Qwen/Qwen3.5-9B':raise ValueError('checkpoint differs')
    for m in (manifest,old_manifest):
        for f in m['files']:
            if f['file'] in ('tokenizer.json','tokenizer_config.json','chat_template.jinja') and sha256_file(ROOT/m['path']/f['file'])!=f['sha256']:
                raise ValueError('tokenizer file differs')
    tokenizer=AutoTokenizer.from_pretrained(ROOT/manifest['path'],local_files_only=True)
    old_tokenizer=AutoTokenizer.from_pretrained(ROOT/old_manifest['path'],local_files_only=True)
    for c in plan['cases']:
        prompt,ids=qwen_prompt(c['request'],tokenizer)
        old_text,old_ids=old_prompt(paired_request(c['request']),old_tokenizer)
        h=hashlib.sha256(prompt.encode()).hexdigest()
        if prompt!=old_text or ids!=old_ids or h!=c['paired_prompt_sha256'] or len(ids)!=c['paired_input_tokens']:
            raise ValueError('paired input token sequence differs')
        grammar=JsonChoiceGrammar(tokenizer,list(c['request']['questions']['decisive_step']['criteria']),32)
        old_grammar=JsonChoiceGrammar(old_tokenizer,list(c['request']['questions']['decisive_step']['criteria']),32)
        if grammar.paths!=old_grammar.paths:raise ValueError('paired output token paths differ')
        extra=1024+len(tokenizer.encode(EARLY_STOP,add_special_tokens=False)) if c['mode']=='think' else 0
        maximum=len(ids)+extra+max(map(len,grammar.paths.values()))
        if maximum>4096:raise ValueError('fixed budget exceeded; no alternate truncation')
        c.update(input_tokens=len(ids),prompt_sha256=h,maximum_conditioned_tokens=maximum)
    plan['qwen_manifest_sha256']=sha256_file(MANIFEST)
    output.mkdir(parents=True,exist_ok=False);write_json(output/'plan.json',plan)
    print(json.dumps(dict(calls=len(plan['cases']),paired_token_sequences_equal=True,
        maximum_conditioned_tokens=max(c['maximum_conditioned_tokens'] for c in plan['cases']),
        plan_sha256=sha256_file(output/'plan.json'))))


def score(root,output):
    from prepare_p3_pilot import selected_labels
    from p5_transport_calibrate import evaluate
    f=read_json(root/'freeze.json');p=read_json(root/'inputs/plan.json');validate(p)
    if f['source']!=sources():raise ValueError('frozen implementation changed')
    for path,key in [(PARENT/'inputs/plan.json','parent_plan_sha256'),
                     (PARENT/'comparison/decisions.jsonl','parent_decisions_sha256'),(STRICT,'strict_control_sha256')]:
        if sha256_file(path)!=f[key]:raise ValueError('frozen parent changed')
    status,raw=sealed_run(root/'run');oldstatus,oldraw=sealed_run(PARENT/'run')
    if status['plan_sha256']!=sha256_file(root/'inputs/plan.json') or list(raw)!=[c['trace_id'] for c in p['cases']]:raise ValueError('new run incomplete')
    if oldstatus['prediction_sha256']!=f['parent_prediction_sha256']:raise ValueError('parent predictions changed')
    for c in p['cases']:
        new=raw[c['trace_id']]['response'];old=oldraw[c['trace_id']]['response']
        if new['model']!='qwen3.5-9b' or new['provenance']['model_revision']!=REVISION:raise ValueError('actual model differs')
        if new['prompt_sha256']!=old['prompt_sha256'] or new['usage']['input_tokens']!=old['usage']['input_tokens']:raise ValueError('paired prompt differs')
        if c['mode']=='think' and new['valid_output'] and new['sampling']!=old['sampling']:raise ValueError('paired sampler differs')
    old={r['trace_id']:r for r in read_jsonl(PARENT/'comparison/decisions.jsonl')}
    strict={r['trace_id']:r for r in read_jsonl(STRICT)};pending=[]
    for r in p['records']:
        key=r['trace_id'];base=r['base_answer']['choice'];oo=old[key]['selected']
        choices=dict(p3_kev=base,excerpt_review=oo['excerpt_review'],qwen4b_think_gated=oo['think_gated'],
            strict_text_local_position=strict[key]['selected']['fixed_text_local_position'])
        answers={}
        for mode in ('direct','think'):
            response=raw.get(key+'__'+mode,{}).get('response')
            answer=response['answers']['decisive_step'] if response and response['valid_output'] else None
            answers[mode]=answer
            choices[f'capacity9b_{mode}_raw']=answer['choice'] if answer else base
            choices[f'capacity9b_{mode}_gated']=choose(answer,base)
        if any(s not in r['pool'] for s in choices.values()):raise ValueError('fixed candidate pool violated')
        if r['route']!='review' and any(s!=base for s in choices.values()):raise ValueError('routing changed')
        pending.append(dict(trace_id=key,selected=choices,answers=answers,route=r['route']))
    output.mkdir(parents=True,exist_ok=False);write_jsonl(output/'decisions.jsonl',pending)
    write_json(output/'seal.json',dict(decisions_sha256=sha256_file(output/'decisions.jsonl'),prediction_sha256=status['prediction_sha256'],
        freeze_sha256=sha256_file(root/'freeze.json'),private_labels_read=False))
    labels=selected_labels({r['trace_id'] for r in p['records']});metrics={};scored=[]
    for method in pending[0]['selected']:
        metrics[method],ss=evaluate(p['records'],{r['trace_id']:r['selected'][method] for r in pending},labels)
        scored.extend({**r,'method':method} for r in ss)
    main=metrics[f['primary']];controls=('p3_kev','excerpt_review','qwen4b_think_gated','strict_text_local_position')
    passed=main['harmed']==0 and all(main['step']>metrics[c]['step'] and main['joint']>=metrics[c]['joint'] for c in controls)
    report=dict(metrics=metrics,primary=f['primary'],heldout_allowed=passed,actual_new_model_calls=len(raw),
        mean_added_ms_per_development_trace={mode:sum(r['latency_ms'] for k,r in raw.items() if k.endswith('__'+mode))/140 for mode in ('direct','think')},
        peak_allocated_mib=max(r['response']['measurement']['peak_vram_mb'] for r in raw.values()),limitations=f['limitations'])
    write_jsonl(output/'scored.jsonl',scored);write_json(output/'metrics.json',report);print(json.dumps(report,indent=2))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('phase',choices=('prepare','audit','score'))
    parser.add_argument('--output',type=Path,required=True);parser.add_argument('--plan',type=Path);parser.add_argument('--root',type=Path)
    a=parser.parse_args()
    if a.phase=='prepare':prepare(a.output)
    elif a.phase=='audit':audit(a.plan,a.output)
    else:score(a.root,a.output)
