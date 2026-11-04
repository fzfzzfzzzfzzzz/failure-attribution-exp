"""Label-isolated matched input reconstruction and actual single-model requests."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import time
import yaml
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'src'),str(ROOT/'scripts')]
from fa_exp.io import read_json,read_jsonl,write_json,digest,sha256_file
from fa_exp.security import install_audit_guard,landlock_read_allowlist,system_read_paths
from fa_exp.prompts.build import Encoder,build_request
from fa_exp.worker import recover_tail
from fa_exp.models.kev import KevSystemOne
from p2_common import HttpPredictor,body_hash,public_actor,decode_step


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--method',choices=['qwen','kev'],required=True)
    parser.add_argument('--split',choices=['dev_smoke','ww_locked'],required=True);parser.add_argument('--resume',action='store_true')
    args=parser.parse_args()
    install_audit_guard(ROOT)
    freeze=read_json(ROOT/'data/splits/p2_protocol_freeze.json');cfg=freeze['config']
    source_files=['p2_common.py','serve_qwen_p2.py','run_p2.py','p2_worker.py','audit_p2_inputs.py']
    assert digest({n:sha256_file(ROOT/'scripts'/n) for n in source_files})==freeze['p2_source_hash']
    assert digest(yaml.safe_load((ROOT/'configs/p2_qwen.yaml').read_text()))==freeze['config_hash']
    out=ROOT/f'results/p2_{args.method}_{args.split}';out.mkdir(exist_ok=True)
    public_dir=ROOT/'results/p2_inputs'/args.split
    selected=yaml.safe_load((ROOT/'configs/p1_selected.yaml').read_text())
    tokenizer=ROOT/selected['tokenizer_json']
    isolation=landlock_read_allowlist(system_read_paths()+[ROOT/'src',ROOT/'scripts',ROOT/'configs',
        ROOT/'data/processed/traces.jsonl',ROOT/'data/splits',tokenizer,out,public_dir,
        ROOT/f'results/p2_{args.method}_dev_smoke/predictions.jsonl'],required=False)
    ids=freeze['groups'][args.split]
    if args.split=='ww_locked':
        smoke=list(read_jsonl(ROOT/f'results/p2_{args.method}_dev_smoke/predictions.jsonl'))
        assert len(smoke)==20 and all(r['valid_output'] for r in smoke),'20 valid non-test outputs required'
    traces={r['trace_id']:r for r in read_jsonl(ROOT/'data/processed/traces.jsonl') if r['trace_id'] in set(ids)}
    enc=Encoder(tokenizer)
    identity=dict(method=args.method,split=args.split,trace_ids=ids,protocol_hash=digest(freeze),
        trace_hash=digest([traces[i] for i in ids]))
    manifest=out/'run_manifest.json'
    if manifest.exists():
        assert args.resume and read_json(manifest)['identity']==identity,'resume identity differs'
    else:write_json(manifest,dict(identity=identity,config=cfg,isolation=isolation))
    path=out/'predictions.jsonl';recover_tail(path,args.resume)
    previous=list(read_jsonl(path)) if path.exists() else []
    done={r['trace_id'] for r in previous};assert len(done)==len(previous)
    if len(done)==len(ids):print('all actual predictions already present',out,flush=True);return
    predictor=HttpPredictor(cfg['qwen_url'],'/v1/p2/qwen',cfg['timeout_seconds']) if args.method=='qwen' else KevSystemOne(cfg['kev_url'],cfg['timeout_seconds'])
    write_json(out/'service_metadata.json',predictor.metadata())
    warmup=dict(model='kev-4b',state='Task: copy a number. Planner says 2, Worker copies 3. The task failed.',
        questions={'decisive_step':dict(type='choice',instructions='Select the earliest decisive error step.',
            criteria={'s0001':'Planner says 2','s0002':'Worker copies 3'})})
    warmed=predictor.predict(warmup)
    expected_kernel=digest(warmed['provenance']['kernel_environment'])
    write_json(out/'warmup.json',warmed)
    with path.open('a',encoding='utf-8',newline='\n') as f:
        for trace_id in ids:
            if trace_id in done:continue
            t=traces[trace_id];started=time.perf_counter()
            row=dict(trace_id=trace_id,method='qwen_constrained_json_no_thinking' if args.method=='qwen' else 'kev_native_choice_matched_replay',
                model_revision=cfg['model_revision'] if args.method=='qwen' else selected['model_revision'],
                prompt_version='p1_v3_public_p2_json_v1',seed=42,valid_output=False,pred_step_id=None,pred_agent_id=None,
                error=None,latency_ms=None,peak_vram_mb=None,request_records=[])
            try:
                request,info=build_request(t,enc,selected)
                assert body_hash(request)==body_hash(read_json(public_dir/f'{trace_id}.json'))
                row.update({k:info[k] for k in ['candidate_count','candidate_order','full_input_tokens','truncated','truncation','length_bucket']})
                row['common_preprocess_ms']=(time.perf_counter()-started)*1000
                row['public_request_sha256']=body_hash(request)
                row['state_sha256']=hashlib.sha256(request['state'].encode()).hexdigest()
                write_json(out/'requests'/f'{trace_id}.json',request)
                response=predictor.predict(request)
                row['request_records']=[dict(response=response,public_request_sha256=body_hash(request))]
                assert response['provenance']['model_revision']==row['model_revision'],'unexpected checkpoint'
                assert digest(response['provenance']['kernel_environment'])==expected_kernel,'kernel environment changed'
                assert response['usage']['input_tokens']<=cfg['max_input_tokens'],'unexpected server-side budget'
                if args.method=='qwen':
                    assert response['public_request_sha256']==body_hash(request)
                    assert response['provenance']['server_sha256']==sha256_file(ROOT/'scripts/serve_qwen_p2.py')
                    assert decode_step(response['generated_text'],request['questions']['decisive_step']['criteria'])==response['answers']['decisive_step']['choice']
                else:
                    assert response['usage']['input_tokens']==info['input_tokens']
                    assert response['provenance']['wrapper_sha256']==sha256_file(ROOT/'scripts/serve_kev.py')
                choice=response['answers']['decisive_step']['choice']
                actor=next(s['agent_id'] for s in t['steps'] if s['step_id']==choice)
                row.update(pred_step_id=choice,raw_actor_label=actor,pred_agent_id=public_actor(actor),valid_output=True,
                    input_tokens=response['usage']['input_tokens'],generated_tokens=response['usage'].get('generated_tokens'),
                    peak_vram_mb=response['measurement']['peak_vram_mb'],peak_reserved_mib=response['measurement']['peak_reserved_mb'],
                    model_wall_ms=response['measurement']['model_wall_ms'])
            except Exception as e:row['error']=f'{type(e).__name__}: {e}'
            row['latency_ms']=(time.perf_counter()-started)*1000
            f.write(json.dumps(row,ensure_ascii=False)+'\n');f.flush();__import__('os').fsync(f.fileno())
            print(json.dumps({k:row.get(k) for k in ['trace_id','valid_output','pred_step_id','latency_ms','error']}),flush=True)
            if row['error']:raise RuntimeError('actual inference error recorded; stop and release own service: '+row['error'])


if __name__=='__main__':main()
