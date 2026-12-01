"""Bridge existing confidence gates to a bounded-thought origin reader."""
import argparse
import json
from pathlib import Path
from p3f_common import ROOT
from fa_exp.io import read_json, write_json, write_jsonl, sha256_file
from p5_context_pilot import sealed_run
from p5_prefix_run import validate
from p5_origin_confirmation import CLASSES, GATE
from p5_origin_validation import veto
from p5_evidence_sensitivity import historical
from p5_pair_consistency import development_records
from p5_replacement_rules import replacements
from p2_common import body_hash

DEST = ROOT/'results/p5_confident_origin_v1'


def sources():
    return {n:sha256_file(ROOT/'scripts'/n) for n in (
        Path(__file__).name,'p5_origin_confirmation.py','p5_origin_validation.py','p5_replacement_rules.py')}


def native_unclear(answer):
    return answer['choice'] == 'unclear' and veto(answer)


def mechanism(output):
    pending, seals, label_paths = [], {}, {}
    configs = [
        ('old12', ROOT/'results/p5_origin_prefix_v1', ROOT/'results/p5_origin_diagnostic_v1/ft_run',
         ROOT/'results/p5_origin_diagnostic_v1/inputs/synthetic_labels.json'),
        ('fresh48', ROOT/'results/p5_origin_confirmation_v1', ROOT/'results/p5_origin_confirmation_v1/native_run',
         ROOT/'results/p5_origin_confirmation_v1/local_labels.json')]
    for cohort, directory, native_run, labelpath in configs:
        qplan = directory/('inputs/plan.json' if cohort == 'old12' else 'qwen_inputs/plan.json')
        qrun = directory/('run' if cohort == 'old12' else 'qwen_run')
        p = read_json(qplan)
        validate(p)
        qs, qr = sealed_run(qrun)
        ns, nr = sealed_run(native_run)
        if qs['plan_sha256'] != sha256_file(qplan):
            raise ValueError('thinking parent seal differs')
        expected_label = p['local_labels_sha256'] if cohort == 'old12' else read_json(directory/'freeze.json')['local_labels_sha256']
        if sha256_file(labelpath) != expected_label:
            raise ValueError('original mechanism labels changed')
        if cohort == 'old12' and ns['prediction_sha256'] != p['native_prediction_sha256']:
            raise ValueError('old native predictions changed')
        if cohort == 'fresh48' and ns['plan_sha256'] != sha256_file(directory/'native_inputs/plan.json'):
            raise ValueError('fresh native plan mismatch')
        keys = sorted({c['original_id'] for c in p['cases']})
        seals[cohort] = dict(qwen_plan_sha256=sha256_file(qplan), qwen_prediction_sha256=qs['prediction_sha256'], native_prediction_sha256=ns['prediction_sha256'])
        label_paths[cohort] = labelpath
        for key in keys:
            n = nr[key]['response']['answers']['error_origin']
            q = qr[key+'__think']['response']['answers']['decisive_step']
            pending.append(dict(cohort=cohort, trace_id=key, native=n, think=q,
                choices=dict(native=n['choice'], think=q['choice'], confident_guard='unclear' if native_unclear(n) else q['choice'])))
    output.mkdir(parents=True,exist_ok=False)
    write_json(output/'freeze.json',dict(source=sources(), probability=.55, margin=.15, fresh_gate=GATE,
        old_gate=dict(correct=10,native_regressions=0), parent_seals=seals,
        local_label_sha256={c:sha256_file(p) for c,p in label_paths.items()},
        rule='Only a native unclear answer satisfying the existing .55 probability/.15 margin vetoes; otherwise preserve thinking argmax. Original I62 unconditional-veto results stay unchanged.'))
    write_jsonl(output/'decisions.jsonl',pending)
    write_json(output/'seal.json',dict(decisions_sha256=sha256_file(output/'decisions.jsonl'),freeze_sha256=sha256_file(output/'freeze.json')))
    labels = {cohort:read_json(path) for cohort,path in label_paths.items()}
    report = {}
    for cohort in labels:
        rr = [r for r in pending if r['cohort']==cohort]
        report[cohort] = {}
        for method in ('native','think','confident_guard'):
            per = {c:sum(labels[cohort][r['trace_id']]==c and r['choices'][method]==c for r in rr) for c in CLASSES}
            regression = sum(r['choices']['native']==labels[cohort][r['trace_id']] and r['choices'][method]!=labels[cohort][r['trace_id']] for r in rr)
            false_intro = sum(labels[cohort][r['trace_id']]!='introduced' and r['choices'][method]=='introduced' for r in rr)
            passed = (sum(per.values())>=10 and regression==0) if cohort=='old12' else (sum(per.values())>=GATE['correct'] and min(per.values())>=GATE['minimum_per_class'] and regression<=GATE['maximum_native_regressions'] and false_intro<=GATE['maximum_false_introduced'])
            report[cohort][method] = dict(n=len(rr),correct=sum(per.values()),per_class=per,native_regressions=regression,false_introduced=false_intro,passed=passed)
    result = dict(metrics=report, primary='confident_guard', development_extension_allowed=all(report[c]['confident_guard']['passed'] for c in report),
        new_model_calls=0,source=sources(),label_sha256={c:sha256_file(p) for c,p in label_paths.items()},
        scope='Offline compatibility bridge to the pre-existing deployment confidence gates; repeatedly reused mechanism cases, not new confirmation or attribution performance.')
    write_json(output/'metrics.json',result)
    print(json.dumps(result,indent=2))


def prepare(output):
    gatepath = DEST/'mechanism/metrics.json'
    gate = read_json(gatepath)
    if gate['source'] != sources() or not gate['development_extension_allowed']:
        raise ValueError('confidence bridge did not pass')
    _, rows = development_records()
    old, parents = historical()
    requests = {}
    for path in ('results/p5_origin_v1/dev_inputs/plan.json','results/p5_origin_validation_v1/remaining_dev_origin_inputs/plan.json'):
        requests.update({c['trace_id']:c['request'] for c in read_json(ROOT/path)['cases'] if c['request']})
    features = {r['trace_id']:r for r in __import__('fa_exp.io',fromlist=['read_jsonl']).read_jsonl(ROOT/'results/p5_transport_v1/features/dev_features.jsonl')}
    cases, records = [], []
    for i,r in enumerate(rows):
        key = r['trace_id']
        base = r['base_answer']['choice']
        proposal = replacements(r['base_answer'],old[key]['review'])[0]['margin_only'] if old[key]['review'] else base
        record = {k:v for k,v in r.items() if k!='path_request'}
        record.update(framework=features[key]['framework'], proposal=proposal, native_origin=old[key]['origin']['answers']['error_origin'] if old[key]['origin'] else None,
            historical=dict(p3_kev=base,excerpt_review=old[key]['excerpt'],path_margin=proposal,native_origin=old[key]['proposal']))
        records.append(record)
        if proposal==base:
            if key in requests:
                raise ValueError('unexpected origin query')
            continue
        req = requests[key]
        if req['state'] != r['path_request']['state'] or r['route']!='review' or proposal not in r['pool']:
            raise ValueError('origin input parity failed')
        for mode in (('direct','think') if i%2==0 else ('think','direct')):
            current = dict(model='qwen3.5-4b:'+mode,state=req['state'],questions={'decisive_step':req['questions']['error_origin']})
            cases.append(dict(trace_id=key+'__'+mode,original_id=key,mode=mode,request=current,request_sha256=body_hash(current),native_request_sha256=body_hash(req)))
    p = read_json(ROOT/'results/p5_prefix_v1/inputs/plan.json')
    p = {k:v for k,v in p.items() if k not in ('parent_plans','scope')}
    p.update(cases=cases,records=records,split='dev',source={**p['source'],**sources()},parent_artifacts=parents,
        mechanism_gate_sha256=sha256_file(gatepath),primary='confident_think_veto',
        rule='Existing path-margin proposal. Keep base if native is confidently unclear, or if thinking is confidently non-introduced; otherwise retain proposal. All confidence gates remain .55/.15.',
        scope='Origin-reader capability control in the original proposal action space. Stronger position/local-goal algorithms use different actions and remain separately reported. Not a new graph algorithm.')
    output.mkdir(parents=True,exist_ok=False)
    write_json(output/'draft_plan.json',p)
    print(json.dumps(dict(records=len(records),qwen_calls=len(cases),challengers=len(cases)//2,draft_sha256=sha256_file(output/'draft_plan.json'))))


def score(path,run,output):
    from prepare_p3_pilot import selected_labels
    from p5_transport_calibrate import evaluate
    p=read_json(path)
    validate(p)
    status,raw=sealed_run(run)
    if status['plan_sha256']!=sha256_file(path) or list(raw)!=[c['trace_id'] for c in p['cases']]:
        raise ValueError('incomplete sealed origin control')
    pending=[]
    for r in p['records']:
        key=r['trace_id'];base=r['base_answer']['choice'];choices=r['historical'].copy();aa={}
        for mode in ('direct','think'):
            response=raw.get(key+'__'+mode,{}).get('response')
            answer=response['answers']['decisive_step'] if response and response['valid_output'] else None
            aa[mode]=answer
            choices[mode+'_veto']=base if answer is None or veto(answer) else r['proposal']
            choices['confident_'+mode+'_veto']=base if r['native_origin'] and native_unclear(r['native_origin']) else choices[mode+'_veto']
        pending.append(dict(trace_id=key,selected=choices,answers=aa))
    output.mkdir(parents=True,exist_ok=False)
    write_jsonl(output/'decisions.jsonl',pending)
    write_json(output/'seal.json',dict(decisions_sha256=sha256_file(output/'decisions.jsonl'),plan_sha256=sha256_file(path),prediction_sha256=status['prediction_sha256']))
    labels=selected_labels({r['trace_id'] for r in p['records']});metrics={};scored=[]
    for method in pending[0]['selected']:
        metrics[method],ss=evaluate(p['records'],{r['trace_id']:r['selected'][method] for r in pending},labels)
        scored.extend({**r,'method':method} for r in ss)
    main=metrics[p['primary']]
    controls=('p3_kev','excerpt_review','path_margin','native_origin')
    allowed=main['harmed']==0 and all(main['step']>metrics[c]['step'] and main['joint']>=metrics[c]['joint'] for c in controls)
    result=dict(metrics=metrics,primary=p['primary'],heldout_allowed=allowed,actual_calls=len(raw),
        mean_added_ms_per_development_trace={mode:sum(r['latency_ms'] for k,r in raw.items() if k.endswith('__'+mode))/140 for mode in ('direct','think')},
        peak_allocated_mib=max(r['response']['measurement']['peak_vram_mb'] for r in raw.values()),scope=p['scope'])
    write_jsonl(output/'scored.jsonl',scored);write_json(output/'metrics.json',result)
    print(json.dumps(result,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('phase',choices=('mechanism','prepare','score'))
    p.add_argument('--output',type=Path,required=True);p.add_argument('--plan',type=Path);p.add_argument('--run',type=Path)
    a=p.parse_args()
    if a.phase=='mechanism':mechanism(a.output)
    elif a.phase=='prepare':prepare(a.output)
    else:score(a.plan,a.run,a.output)
