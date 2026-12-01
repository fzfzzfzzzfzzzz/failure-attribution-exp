"""Transfer the confirmed operational reader using only earlier frozen request spans."""
import argparse
import json
from pathlib import Path
from p3f_common import ROOT,frozen
from fa_exp.io import read_json,read_jsonl,write_json,write_jsonl,sha256_file,digest
from fa_exp.prompts.build import Encoder
from p2_common import body_hash
from p5_fixed_requests import validate as nv
from p5_slots_run import validate as qv
from p5_context_pilot import sealed_run
from p5_demand_reader import request
from p5_goal_events import select


def code():
    return {n:sha256_file(ROOT/'scripts'/n) for n in (Path(__file__).name,'p5_demand_reader.py','p5_goal_events.py',
        'p5_operational_goal.py','p5_task_fidelity.py')}


def parent_data():
    roots={'train':['p5_train_goal_v1'],'dev':['p5_local_goal_v1','p5_request_coverage_v1']}
    combined={};seals={}
    for split,names in roots.items():
        cases=[];records=None
        for name in names:
            path=ROOT/'results'/name/'inputs/plan.json';p=read_json(path);nv(p);status,raw=sealed_run(ROOT/'results'/name/'run')
            if status['plan_sha256']!=sha256_file(path) or list(raw)!=[c['trace_id'] for c in p['cases']]:raise ValueError('complete native parent missing')
            cases+=p['cases'];records=p['records']
            seals[name]=dict(plan_sha256=sha256_file(path),prediction_sha256=status['prediction_sha256'])
        combined[split]=dict(cases=cases,records=records,parent=p)
    return combined,seals


def prepare(output):
    gatepath=ROOT/'results/p5_event_confirmation_v1/comparison/metrics.json';gate=read_json(gatepath)
    if not gate['development_extension_allowed']:raise ValueError('new operational mechanism gate failed')
    for name,h in gate['source'].items():
        if sha256_file(ROOT/'scripts'/name)!=h:raise ValueError('confirmed mechanism source changed')
    parents,seals=parent_data();encoder=Encoder(ROOT/frozen()['prompt_config']['tokenizer_json'])
    feature_manifest=read_json(ROOT/'results/p5_transport_v1/features/manifest.json')
    nc=[];qc=[];records=[];feature_seals={}
    for split,pack in parents.items():
        fp=ROOT/f'results/p5_transport_v1/features/{split}_features.jsonl';features={r['trace_id']:r for r in read_jsonl(fp)};feature_seals[split]=sha256_file(fp)
        if feature_seals[split]!=feature_manifest['training_feature_sha256' if split=='train' else 'development_feature_sha256']:raise ValueError('feature seal changed')
        oldroot=ROOT/'results'/('p5_train_goal_v1' if split=='train' else 'p5_request_coverage_v1')/'comparison/decisions.jsonl'
        old={r['trace_id']:r for r in read_jsonl(oldroot)}
        for r in pack['records']:
            key=r['trace_id'];base=r['base_answer']['choice'];cc=[c for c in pack['cases'] if c['parent_id']==key]
            if len({c['step_id'] for c in cc})!=len(cc):raise ValueError('duplicate original local query')
            parsed={}
            for c in cc:
                state=c['request']['state'];sep='\n\nDelegated request:\n';prefix='Original task:\n'
                if not state.startswith(prefix) or state.count(sep)!=1:raise ValueError('original task/request boundary differs')
                task,current=state[len(prefix):].split(sep);parsed[c['step_id']]=(task,current,c)
            if len({v[0] for v in parsed.values()})>1:raise ValueError('task inconsistent within trace')
            for step,(task,current,source) in sorted(parsed.items()):
                before=[(s,t[1],t[2]) for s,t in sorted(parsed.items()) if s<step]
                earlier='\n\n'.join('Earlier request '+s+':\n'+body for s,body,_ in before) or 'No earlier request is visible.'
                audit=dict(target_original_request_sha256=source['request_sha256'],target_span_audit=source['span_audit'],
                    earlier_original_request_sha256={s:c['request_sha256'] for s,_,c in before},
                    earlier_span_audits={s:c['span_audit'] for s,_,c in before},
                    interpretation='Chronological context only; no new dependency or error-transmission edge asserted.')
                ident=split+'__'+key+'__'+step
                for model,dest in [('kev-4b',nc),('qwen3.5-4b:direct',qc)]:
                    req=request(task,current,earlier,'demand_context',model)
                    item=dict(trace_id=ident,parent_id=key,step_id=step,split=split,request=req,request_sha256=body_hash(req),span_audit=audit)
                    if model=='kev-4b':
                        item['input_tokens']=encoder.count_request(req)
                        if item['input_tokens']>4096:raise ValueError('entire public demand request exceeds fixed budget; no truncation is allowed')
                    dest.append(item)
            first=r['eligibility']['sources'][0] if r['eligibility']['sources'] else None
            fallback=r.get('budget_fallback',[])
            first=first if first in r['pool'] and not r['eligibility']['missing'] and not fallback else base
            symbolic=r.get('symbolic_choice',base) if split=='dev' else base
            old_goal=old[key]['selected']['expanded_goal'];old_combo=old[key]['selected'].get('expanded_combined',old_goal)
            records.append(dict(trace_id=key,split=split,framework=features[key]['framework'],group_id=features[key]['group_id'],
                calibration_partition=features[key]['calibration_partition'],route=r['route'],pool=r['pool'],headers=r['headers'],
                base_answer=r['base_answer'],eligibility=r['eligibility'],budget_fallback=fallback,symbolic_choice=symbolic,
                old_goal=old_goal,old_combined=old_combo,earliest_request=first,
                earliest_combined=old[key]['selected'].get('expanded_first_combined',first),
                current_request_ids=[split+'__'+key+'__'+c['step_id'] for c in cc]))
    if len(nc)!=161 or len(qc)!=161 or len(records)!=1321:raise ValueError('frozen source population changed')
    output.mkdir(parents=True,exist_ok=False)
    template=read_json(ROOT/'results/p5_event_confirmation_v1/native_inputs/plan.json')
    n={**template,'split':'train_dev_transfer','cases':nc,'source':{**template['source'],**code()}}
    template=read_json(ROOT/'results/p5_event_confirmation_v1/qwen_inputs/plan.json')
    q={**template,'split':'train_dev_transfer','cases':qc,'source':{**template['source'],**code()}}
    for name,p in [('native_inputs',n),('qwen_draft',q)]:
        for k in ('public_fixture_sha256',):p.pop(k,None)
        p.update(parent_seals=seals,mechanism_gate_sha256=sha256_file(gatepath),
            scope='No new raw log, candidate, route or model weights. Current and earlier task-request spans copied from fixed views. No fact truth or attribution labels in requests.')
        (output/name).mkdir();write_json(output/name/('plan.json' if name=='native_inputs' else 'draft_plan.json'),p)
    write_json(output/'records.json',records)
    write_json(output/'freeze.json',dict(source=code(),parent_seals=seals,feature_seals=feature_seals,
        records_sha256=sha256_file(output/'records.json'),mechanism_gate_sha256=sha256_file(gatepath),
        primary='guarded_combined',threshold=dict(confidence=.55,margin=.15),
        policy='All required local event states accepted and exactly one changed in pool. Native unclear argmax vetoes hybrid. Existing symbolic source has priority; disagreement abstains.',
        heldout_gate='Training overall no harm/net loss; grouped validation strict Step gain and no harm. Development strict Step gain over I35 combined and same-coverage earliest-request combined, Joint not lower, no harm.',
        fitting=False,benchmark_evidence='Original frozen state spans only; earlier context is not an asserted causal edge.'))
    print(json.dumps(dict(native_calls=len(nc),qwen_requests=len(qc),records=len(records),max_native_tokens=max(c['input_tokens'] for c in nc),native_plan_sha256=sha256_file(output/'native_inputs/plan.json'))))


def score(root,output):
    from prepare_p3_pilot import selected_labels
    from p5_transport_calibrate import evaluate
    f=read_json(root/'freeze.json')
    if f['source']!=code() or sha256_file(root/'records.json')!=f['records_sha256']:raise ValueError('transfer freeze changed')
    raw={};plans={};seals={}
    for m,validate in [('native',nv),('qwen',qv)]:
        path=root/f'{m}_inputs/plan.json';p=read_json(path);validate(p);status,rr=sealed_run(root/f'{m}_run')
        if status['plan_sha256']!=sha256_file(path) or list(rr)!=[c['trace_id'] for c in p['cases']]:raise ValueError('incomplete transfer run')
        raw[m]=rr;plans[m]=p;seals[m]=dict(plan_sha256=sha256_file(path),prediction_sha256=status['prediction_sha256'])
    records=read_json(root/'records.json');pending=[]
    for r in records:
        key=r['trace_id'];base=r['base_answer']['choice'];info=r['eligibility'];local={}
        for m in raw:
            question='fidelity' if m=='native' else 'decisive_step'
            local[m]={c['step_id']:raw[m][c['trace_id']]['response']['answers'][question] for c in plans[m]['cases'] if c['parent_id']==key}
        if set(local['native'])!=set(local['qwen']):raise ValueError('local node set differs')
        veto=any(a['choice']=='unclear' for a in local['native'].values())
        proposals={};events={}
        for m,answers in local.items():
            proposals[m],events[m]=(None,{}) if r['budget_fallback'] else select(info,answers,r['pool'])
        proposals['guarded']=None if veto else proposals['qwen']
        def combine(proposal):
            sym=r['symbolic_choice']
            if sym!=base and proposal and proposal!=sym:return base
            return sym if sym!=base else proposal or base
        choices=dict(p3_kev=base,old_goal=r['old_goal'],old_combined=r['old_combined'],earliest_request=r['earliest_request'],earliest_combined=r['earliest_combined'])
        for m,proposal in proposals.items():choices[m]=proposal or base;choices[m+'_combined']=combine(proposal)
        pending.append(dict(trace_id=key,split=r['split'],selected=choices,proposals=proposals,events=events,native_unclear_veto=veto,
            measured_local_model_ms={m:sum(raw[m][i]['latency_ms'] for i in r['current_request_ids']) for m in raw}))
    output.mkdir(parents=True,exist_ok=False);write_jsonl(output/'decisions.jsonl',pending)
    write_json(output/'seal.json',dict(decisions_sha256=sha256_file(output/'decisions.jsonl'),parent_seals=seals,freeze_sha256=sha256_file(root/'freeze.json')))
    labels=selected_labels({r['trace_id'] for r in records});report={};scored=[]
    for cohort,rr in [('train',[r for r in records if r['split']=='train']),('dev',[r for r in records if r['split']=='dev'])]+[
            ('train_'+part,[r for r in records if r['split']=='train' and r['calibration_partition']==part]) for part in ('calibration','validation')]:
        report[cohort]={}
        for m in pending[0]['selected']:
            report[cohort][m],sr=evaluate(rr,{r['trace_id']:r['selected'][m] for r in pending},labels)
            if cohort in ('train','dev'):scored.extend({**r,'split':cohort,'method':m} for r in sr)
    train=report['train'];val=report['train_validation'];dev=report['dev'];p='guarded_combined'
    allow=(train[p]['step']>=train['p3_kev']['step'] and train[p]['joint']>=train['p3_kev']['joint'] and not train[p]['harmed']
        and val[p]['step']>val['p3_kev']['step'] and val[p]['joint']>=val['p3_kev']['joint'] and not val[p]['harmed']
        and not dev[p]['harmed'] and all(dev[p]['step']>dev[m]['step'] and dev[p]['joint']>=dev[m]['joint'] for m in ('old_combined','earliest_combined')))
    result=dict(metrics=report,heldout_allowed=allow,primary=p,new_native_calls=len(raw['native']),new_qwen_requests=len(raw['qwen']),
        new_qwen_forwards=sum(r['response']['usage']['candidate_forwards'] for r in raw['qwen'].values()),
        mean_added_ms={s:{m:sum(r['measured_local_model_ms'][m] for r in pending if r['split']==s)/sum(r['split']==s for r in pending) for m in raw} for s in ('train','dev')},
        phase_peak_allocated_mib=max(r['response']['measurement']['peak_vram_mb'] for rows in raw.values() for r in rows.values()),
        source=code(),scope='Actual sequential model phases, all control calls included. Model-time sums exclude model loading, switching and batch waiting; phase peak is not simultaneous two-model residency. Original training was seen by P3; no new fitting or blind generalization claim.')
    write_jsonl(output/'scored.jsonl',scored);write_json(output/'metrics.json',result)
    print(json.dumps({**result,'metrics':{k:{m:rr for m,rr in v.items() if m in ('p3_kev','old_combined','native_combined','qwen_combined',p)} for k,v in report.items()}},indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('phase',choices=('prepare','score'));p.add_argument('--output',type=Path,required=True);p.add_argument('--root',type=Path);a=p.parse_args()
    if a.phase=='prepare':prepare(a.output)
    else:score(a.root,a.output)
