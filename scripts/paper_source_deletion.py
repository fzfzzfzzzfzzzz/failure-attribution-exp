"""Freeze and audit three single-span interventions on unscored public training requests."""
import argparse
from itertools import permutations
from pathlib import Path
import re
from statistics import mean, median

from p3f_common import ROOT, OUT, frozen
from p2_common import body_hash
from fa_exp.io import digest, read_json, read_jsonl, sha256_file, write_json, write_jsonl
from fa_exp.prompts.build import Encoder

CONFIG = ROOT/'configs/paper_source_deletion_pilot.json'
TARGET = ROOT/'results/paper_source_deletion_v1'
FEATURES = ROOT/'results/p5_transport_v1/features'
BLIND = ROOT/'results/paper_readiness_v1/blind/coordinator'
ARMS = ('original','key_deleted','control_deleted')
HEADER = re.compile(r'^(s\d+) \| Agent [^\n]+$', re.MULTILINE)


def body_ranges(state):
    stop = state.index('\nInferred producer-to-consumer dependencies.')
    start = state.index('Observed excerpts in execution order:')
    headers = list(HEADER.finditer(state,start,stop))
    return {m[1]:(m.end(),headers[i+1].start() if i+1<len(headers) else stop)
            for i,m in enumerate(headers)}


def locate(state, bounds, literal):
    lo,hi=bounds
    pos=state.find(literal,lo,hi)
    if pos<0 or state.find(literal,pos+1,hi)>=0:
        raise ValueError(f'expected one literal occurrence in step: {literal!r}')
    return pos,pos+len(literal)


def omit(state, interval):
    left,right=interval
    return state[:left]+state[right:]


def build():
    config=read_json(CONFIG)
    f=frozen()
    encoder=Encoder(ROOT/f['prompt_config']['tokenizer_json'])
    manifest=read_json(BLIND/'manifest.json')
    if sha256_file(BLIND/'key.json')!=manifest['key_sha256'] or sha256_file(FEATURES/'train_public_views.jsonl')!=manifest['views_sha256']:
        raise ValueError('frozen public view or crosswalk changed')
    roster={r['trace_id']:(alias,r) for alias,r in read_json(BLIND/'key.json').items() if r['view']=='review'}
    wanted={c['id'] for c in config['cases']}
    if len(wanted)!=len(config['cases']) or not wanted<=set(roster) or not wanted<=set(f['splits']['train']):
        raise ValueError('invalid training membership')
    views={r['trace_id']:r['path_request'] for r in read_jsonl(FEATURES/'train_public_views.jsonl') if r['trace_id'] in wanted}
    records=[]
    requests={}
    for case in config['cases']:
        tid=case['id']
        alias,identity=roster[tid]
        req=views[tid]
        state=req['state']
        if body_hash(req)!=identity['request_sha256'] or digest(state)!=identity['state_sha256']:
            raise ValueError('source hash mismatch')
        bounds=body_ranges(state)
        candidates=list(req['questions']['decisive_step']['criteria'])
        if case['a']==case['b'] or not {case['a'],case['b']}<=set(candidates):
            raise ValueError('ineligible pair')
        key_span=locate(state,bounds[case['a']],case['key'])
        control_step,control=case['control_step'],case['control']
        control_span=locate(state,bounds[control_step],control)
        if (len(encoder.ids(control))!=len(encoder.ids(case['key'])) or
                (control_span[0]<key_span[1] and key_span[0]<control_span[1])):
            raise ValueError('unequal or overlapping spans')
        edits={'original':None,'key_deleted':key_span,'control_deleted':control_span}
        arm_meta={}
        for arm,span in edits.items():
            variant=req if span is None else {**req,'state':omit(state,span)}
            count=encoder.count_request(variant)
            if count>config['budget'] or not variant['questions']==req['questions']:
                raise ValueError('budget or prompt differs')
            requests[tid,arm]=dict(trace_id=tid+'__'+arm,request=variant,request_sha256=body_hash(variant),input_tokens=count)
            arm_meta[arm]=dict(request_sha256=body_hash(variant),input_tokens=count)
        if arm_meta['key_deleted']['input_tokens']!=arm_meta['control_deleted']['input_tokens'] or arm_meta['original']['input_tokens']<=arm_meta['key_deleted']['input_tokens']:
            raise ValueError('unequal net deletion')
        records.append(dict(trace_id=tid,alias=alias,group_id=identity['group_id'],a=case['a'],b=case['b'],
            source_sha256=identity['request_sha256'],candidates=candidates,hyp_a=case['hyp_a'],hyp_b=case['hyp_b'],
            key=dict(step=case['a'],span=key_span,text=case['key']),control=dict(step=control_step,span=control_span,text=control),
            control_reason=case['control_reason'],remaining_cues=case['remaining_cues'],span_tokens=len(encoder.ids(control)),
            net_tokens=arm_meta['original']['input_tokens']-arm_meta['key_deleted']['input_tokens'],arms=arm_meta))
    if len({r['group_id'] for r in records})!=len(records):
        raise ValueError('repeated task group')
    # Counterbalance within-case presentation; requests are stateless and prefix cache disabled.
    seed=config['order_seed']
    orders=sorted(permutations(ARMS),key=lambda p:digest([seed,p]))
    records.sort(key=lambda r:digest([seed,r['trace_id']]))
    calls=[]
    for i,r in enumerate(records):
        r['order']=orders[i%len(orders)]
        calls.extend(requests[r['trace_id'],arm] for arm in r['order'])
    tag=config['tag']
    workers=('p5_fixed_requests_wholehost.py','paper_mount_run.py')
    plan=dict(split='train',tag=tag,budget=config['budget'],p3_protocol_hash=digest(f),
              checkpoint=read_json(OUT/'selection.json')['checkpoints'][tag],
              source={n:sha256_file(ROOT/'scripts'/n) for n in workers},cases=calls)
    return plan,records


def prepare(preview):
    plan,records=build()
    for r in records:
        print(r['trace_id'],r['span_tokens'],r['net_tokens'],r['control']['step'],repr(r['control']['text']))
    if preview:
        return
    TARGET.mkdir(parents=True,exist_ok=False)
    write_json(TARGET/'public_plan.json',plan)
    write_jsonl(TARGET/'design.jsonl',records)
    write_json(TARGET/'freeze.json',dict(public_plan_sha256=sha256_file(TARGET/'public_plan.json'),design_sha256=sha256_file(TARGET/'design.jsonl'),
        config_sha256=sha256_file(CONFIG),script_sha256=sha256_file(__file__),training_view_sha256=sha256_file(FEATURES/'train_public_views.jsonl'),
        roster_sha256=sha256_file(BLIND/'key.json'),blind_manifest_sha256=sha256_file(BLIND/'manifest.json'),
        paired_cases=len(records), calls=len(plan['cases']),label_access=False,human_return_access=False))


def summarize():
    seal=read_json(TARGET/'freeze.json')
    for path,key in [(TARGET/'public_plan.json','public_plan_sha256'),(TARGET/'design.jsonl','design_sha256'),
                     (CONFIG,'config_sha256'),(Path(__file__),'script_sha256')]:
        if sha256_file(path)!=seal[key]:
            raise ValueError('frozen design changed')
    run=TARGET/'run'
    status=read_json(run/'status.json')
    if (status['status']!='completed_model_calls' or status['plan_sha256']!=seal['public_plan_sha256'] or
            status['prediction_sha256']!=sha256_file(run/'predictions.jsonl') or status['own_live_children'] or read_json(run/'gpu_after.json')['own_live_children']):
        raise ValueError('incomplete stage')
    plan=read_json(TARGET/'public_plan.json')
    records=list(read_jsonl(TARGET/'design.jsonl'))
    outputs=list(read_jsonl(run/'predictions.jsonl'))
    if [r['trace_id'] for r in outputs]!=[r['trace_id'] for r in plan['cases']]:
        raise ValueError('unexpected outputs or order')
    by_id={}
    for case,raw in zip(plan['cases'],outputs,strict=True):
        resp=raw['response']
        identity=resp['provenance']['checkpoint_identity']
        if identity['tag']!=plan['tag'] or identity['protocol_hash']!=plan['p3_protocol_hash'] or any(identity[k]!=v for k,v in plan['checkpoint'].items()):
            raise ValueError('unexpected checkpoint')
        if resp['usage']['input_tokens']!=case['input_tokens'] or body_hash(case['request'])!=case['request_sha256']:
            raise ValueError('request hash or usage differs')
        answer=resp['answers']['decisive_step']
        probs=answer['probabilities']
        if (set(probs)!=set(case['request']['questions']['decisive_step']['criteria']) or
            answer['choice'] not in probs or not all(0<=p<=1 for p in probs.values()) or abs(sum(probs.values())-1)>.002):
            raise ValueError('invalid probability vector')
        by_id[raw['trace_id']]=dict(choice=answer['choice'],probabilities=probs,confidence=answer['confidence'],
            latency_ms=raw['latency_ms'],peak_allocated_mib=resp['measurement']['peak_vram_mb'],
            peak_reserved_mib=resp['measurement']['peak_reserved_mb'],input_tokens=case['input_tokens'])
    events=[]
    for r in records:
        answers={}
        for arm in ARMS:
            a=by_id[r['trace_id']+'__'+arm]
            pa,pb=(a['probabilities'][r[k]] for k in ('a','b'))
            answers[arm]=dict(**a,pa=pa,pb=pb,margin=pa-pb,pair_mass=pa+pb,conditional_pa=pa/(pa+pb) if pa+pb else None)
        o,k,c=(answers[s] for s in ARMS)
        events.append(dict(**r,responses=answers,key_minus_original=k['margin']-o['margin'],
            control_minus_original=c['margin']-o['margin'],difference=round(c['margin']-k['margin'],8),
            key_flip=k['choice']!=o['choice'],control_flip=c['choice']!=o['choice'],deleted_arms_differ=k['choice']!=c['choice']))
    write_jsonl(TARGET/'case_results.jsonl',events)
    differences=[e['difference'] for e in events]
    threshold=read_json(CONFIG)['material_margin_change']
    summary=dict(cases=len(events),requests=len(outputs),step_choices={k:sum(e[k] for e in events) for k in ('key_flip','control_flip','deleted_arms_differ')},
        per_arm={arm:dict(mean_margin=mean(e['responses'][arm]['margin'] for e in events),
            top1_in_pair=sum(e['responses'][arm]['choice'] in (e['a'],e['b']) for e in events),
            mean_latency_ms=mean(e['responses'][arm]['latency_ms'] for e in events),
            peak_allocated_mib=max(e['responses'][arm]['peak_allocated_mib'] for e in events)) for arm in ARMS},
        paired=dict(mean=mean(differences),median=median(differences),expected=sum(x>0 for x in differences),opposite=sum(x<0 for x in differences),
            ties=sum(x==0 for x in differences),material_threshold=threshold,material_expected=sum(x>=threshold for x in differences),
            material_opposite=sum(x<=-threshold for x in differences)),
        same_step_controls=sum(e['control']['step']==e['key']['step'] for e in events),
        original_minus_key_mean=mean(-e['key_minus_original'] for e in events),
        original_minus_control_mean=mean(-e['control_minus_original'] for e in events),
        mean_abs_key_change=mean(abs(e['key_minus_original']) for e in events),
        mean_abs_control_change=mean(abs(e['control_minus_original']) for e in events),
        prediction_sha256=status['prediction_sha256'],case_results_sha256=sha256_file(TARGET/'case_results.jsonl'),
        sealed_for_human_join=True,human_returns_used=False,ground_truth_used=False)
    write_json(TARGET/'summary.json',summary)
    print(summary)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage',choices=('preview','freeze','summarize'))
    stage=p.parse_args().stage
    if stage=='summarize':
        summarize()
    else:
        prepare(stage=='preview')
