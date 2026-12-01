"""Matched, newly executed Qwen/Kev model-capability control on public evidence."""
import argparse
import json
from pathlib import Path
from p3f_common import ROOT,OUT,frozen
from fa_exp.io import read_json,read_jsonl,write_json,write_jsonl,sha256_file,digest
from fa_exp.prompts.build import Encoder
from fa_exp.eval.score import score_pair
from p2_common import body_hash,qwen_prompt,public_actor
from p5_context_pilot import sealed_run
from p5_pair_consistency import development_records
from p5_fixed_requests import validate


DEST=ROOT/'results/p5_qwen_diagnostic_v1'


def prepare(output):
    origin_path=ROOT/'results/p5_origin_diagnostic_v1/inputs/lr2e-5_s42_plan.json'
    origin=read_json(origin_path)
    _,records=development_records()
    encoder=Encoder(ROOT/frozen()['prompt_config']['tokenizer_json'])
    cases=[]
    for case in origin['cases']:
        request=dict(model=case['request']['model'],state=case['request']['state'],
                     questions={'decisive_step':next(iter(case['request']['questions'].values()))})
        cases.append(dict(trace_id='origin__'+case['trace_id'],parent_id=case['trace_id'],kind='origin',
                          request=request,request_sha256=body_hash(request),kev_input_tokens=encoder.count_request(request)))
    for record in records:
        request=record.pop('path_request')
        if request:
            cases.append(dict(trace_id='review__'+record['trace_id'],parent_id=record['trace_id'],kind='review',
                              request=request,request_sha256=body_hash(request),kev_input_tokens=encoder.count_request(request)))
    if any(c['kev_input_tokens']>4096 for c in cases):raise ValueError('Kev input over budget')
    manifest=read_json(DEST/'qwen_p2_manifest.json')
    plan=dict(split='dev',tag=origin['tag'],checkpoint=origin['checkpoint'],p3_protocol_hash=digest(frozen()),budget=4096,
              cases=cases,records=records,qwen_revision=manifest['revision'],qwen_manifest_sha256=sha256_file(DEST/'qwen_p2_manifest.json'),
              origin_source_sha256=sha256_file(origin_path),
              source={n:sha256_file(ROOT/'scripts'/n) for n in ('p5_fixed_requests.py','p5_qwen_fixed_requests.py',
                'p5_pair_consistency.py','serve_qwen_p2.py','p2_common.py',Path(__file__).name)},
              purpose='Same-evidence model control. Qwen no thinking, constrained 32-token output; no probability-gated deployment.')
    output.mkdir(parents=True,exist_ok=False);write_json(output/'plan.json',plan)
    print(json.dumps(dict(calls=len(cases),sha256=sha256_file(output/'plan.json'))))


def audit(plan_path,output):
    from transformers import AutoTokenizer
    plan=read_json(plan_path);validate(plan)
    manifest_path=ROOT/'models/qwen_p2_manifest.json';manifest=read_json(manifest_path)
    if sha256_file(manifest_path)!=plan['qwen_manifest_sha256']:raise ValueError('model manifest differs')
    directory=ROOT/manifest['path']
    for f in manifest['files']:
        if f['file'] in ('tokenizer.json','tokenizer_config.json','chat_template.jinja') and sha256_file(directory/f['file'])!=f['sha256']:
            raise ValueError('tokenizer hash differs')
    tokenizer=AutoTokenizer.from_pretrained(directory,local_files_only=True)
    for case in plan['cases']:
        _,tokens=qwen_prompt(case['request'],tokenizer,budget=4096)
        case['qwen_input_tokens']=len(tokens)
    output.mkdir(parents=True,exist_ok=False)
    for method in ('qwen','kev'):
        result={**plan,'predictor':method,'draft_plan_sha256':sha256_file(plan_path),
                'cases':[{**c,'input_tokens':c[method+'_input_tokens']} for c in plan['cases']]}
        path=output/f'{method}_plan.json';write_json(path,result)
        print(json.dumps(dict(predictor=method,calls=len(result['cases']),max_input_tokens=max(c['input_tokens'] for c in result['cases']),sha256=sha256_file(path))))


def score(inputs,qwen_run,kev_run):
    plans={m:read_json(inputs/f'{m}_plan.json') for m in ('qwen','kev')}
    outputs={}
    for method,run in (('qwen',qwen_run),('kev',kev_run)):
        plan=plans[method];validate(plan);status,rows=sealed_run(run)
        if status['plan_sha256']!=sha256_file(inputs/f'{method}_plan.json') or list(rows)!=[c['trace_id'] for c in plan['cases']]:
            raise ValueError('sealed output mismatch')
        outputs[method]=rows
    if [(c['trace_id'],c['request_sha256']) for c in plans['qwen']['cases']]!=[(c['trace_id'],c['request_sha256']) for c in plans['kev']['cases']]:
        raise ValueError('public input pairing differs')
    # Both model outputs are complete before any scoring targets are opened.
    synthetic=read_json(ROOT/'results/p5_origin_diagnostic_v1/inputs/synthetic_labels.json')
    labels={r['trace_id']:r for r in read_jsonl(OUT/'evaluation/lr2e-5_s42/dev/scored_predictions.jsonl')}
    predictions=[]
    for record in plans['kev']['records']:
        key=record['trace_id'];actors={h['step_id']:public_actor(h['agent_id']) for h in record['headers']}
        selections={'p3_kev':record['base_answer']['choice']}
        for method in outputs:
            response=outputs[method].get('review__'+key)
            selections[method+'_raw_review']=response['response']['answers']['decisive_step']['choice'] if response else selections['p3_kev']
        methods={m:score_pair(dict(pred_step_id=s,pred_agent_id=actors[s],valid_output=True),labels[key]) for m,s in selections.items()}
        predictions.append(dict(trace_id=key,route=record['route'],selected=selections,methods=methods))
    diagnostic=[]
    for c in plans['kev']['cases']:
        if c['kind']!='origin':continue
        selected={m:rows[c['trace_id']]['response']['answers']['decisive_step']['choice'] for m,rows in outputs.items()}
        diagnostic.append(dict(trace_id=c['parent_id'],selected=selected,gold=synthetic.get(c['parent_id']),
                               correct={m:s==synthetic[c['parent_id']] for m,s in selected.items()} if c['parent_id'] in synthetic else None))
    def aggregate(rows):
        return {m:dict(n=len(rows),step=sum(r['methods'][m]['step_correct'] for r in rows),
                       joint=sum(r['methods'][m]['joint_correct'] for r in rows),
                       harmed=sum(r['methods']['p3_kev']['step_correct'] and not r['methods'][m]['step_correct'] for r in rows),
                       rescued=sum(not r['methods']['p3_kev']['step_correct'] and r['methods'][m]['step_correct'] for r in rows))
                for m in predictions[0]['methods']}
    metrics=dict(synthetic={m:sum(r['correct'][m] for r in diagnostic if r['correct'] is not None) for m in outputs},
                 synthetic_n=len(synthetic),full_dev=aggregate(predictions),routed=aggregate([r for r in predictions if r['route']=='review']),
                 runtime={},scope='Diagnostic use of ungated raw review choices; no formal replacement rule selected.')
    for method,rows in outputs.items():
        times=sorted(r['latency_ms'] for r in rows.values())
        metrics['runtime'][method]=dict(actual_calls=len(rows),mean_ms=sum(times)/len(times),p50_ms=times[len(times)//2],
            p95_ms=times[min(len(times)-1,int(.95*len(times)))],
            peak_allocated_mib=max(r['response']['measurement']['peak_vram_mb'] for r in rows.values()),
            generated_tokens=sum(r['response']['usage'].get('generated_tokens',0) for r in rows.values()))
    out=DEST/'comparison';out.mkdir(exist_ok=False)
    write_json(out/'metrics.json',metrics);write_jsonl(out/'development_predictions.jsonl',predictions)
    write_jsonl(out/'origin_diagnostic.jsonl',diagnostic)
    print(json.dumps(metrics,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('phase',choices=('prepare','audit','score'))
    p.add_argument('--output',type=Path,required=True);p.add_argument('--plan',type=Path);p.add_argument('--qwen-run',type=Path);p.add_argument('--kev-run',type=Path);a=p.parse_args()
    if a.phase=='prepare':prepare(a.output)
    elif a.phase=='audit':audit(a.plan,a.output)
    else:score(a.output,a.qwen_run,a.kev_run)
