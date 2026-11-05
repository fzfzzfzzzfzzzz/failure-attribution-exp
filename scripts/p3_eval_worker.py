"""Public dev-only inference process; no training targets or private labels."""
import argparse
import json
from pathlib import Path
import sys
import time
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'src'),str(ROOT/'scripts')]
from fa_exp.io import read_json,read_jsonl,write_json,sha256_file,digest
from fa_exp.security import install_audit_guard,landlock_read_allowlist,system_read_paths
from fa_exp.models.kev import KevSystemOne
from p2_common import body_hash,public_actor
from p3_common import p3_source_hash


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--arm',choices=['zs_merged_reference','zs_unmerged_matched','pilot_ft_unmerged'],required=True);args=parser.parse_args()
    install_audit_guard(ROOT)
    freeze=read_json(ROOT/'data/splits/p3_pilot_freeze.json');assert p3_source_hash()==freeze['p3_source_hash']
    ids=freeze['dev_ids'];public=ROOT/'data/processed/p3_pilot/dev';out=ROOT/'results/p3_pilot'/args.arm
    out.mkdir(exist_ok=True)
    assert not (out/'predictions.jsonl').exists(),'immutable actual inference run; no silent rerun'
    isolation=landlock_read_allowlist(system_read_paths()+[ROOT/'src',ROOT/'scripts',ROOT/'data/splits/p3_pilot_freeze.json',
        ROOT/'data/processed/traces.jsonl',public,out],required=False)
    traces={r['trace_id']:r for r in read_jsonl(ROOT/'data/processed/traces.jsonl') if r['trace_id'] in set(ids)}
    write_json(out/'run_manifest.json',dict(arm=args.arm,trace_ids=ids,protocol_hash=digest(freeze),source_hash=freeze['p3_source_hash'],split='dev',isolation=isolation))
    predictor=KevSystemOne('http://127.0.0.1:8011',freeze['config']['request_timeout_seconds'])
    write_json(out/'service_metadata.json',predictor.metadata())
    warmup=dict(model='kev-4b',state='Task: copy 2. Planner says 2; Worker copies 3. The task failed.',
        questions={'decisive_step':dict(type='choice',instructions='Which step is the earliest decisive error?',criteria={'s0001':'Planner says 2','s0002':'Worker copies 3'})})
    warmed=predictor.predict(warmup);write_json(out/'warmup.json',warmed)
    expected=digest(warmed['provenance']['kernel_environment'])
    with (out/'predictions.jsonl').open('w',encoding='utf-8',newline='\n') as stream:
        for i in ids:
            request=read_json(public/f'{i}.json');started=time.perf_counter()
            row=dict(trace_id=i,method=args.arm,seed=42,valid_output=False,pred_step_id=None,pred_agent_id=None,error=None)
            try:
                response=predictor.predict(request)
                assert digest(response['provenance']['kernel_environment'])==expected
                assert response['usage']['input_tokens']<=8192
                assert response['provenance']['checkpoint_identity']['p3_source_hash']==freeze['p3_source_hash']
                step=response['answers']['decisive_step']['choice'];actor=next(s['agent_id'] for s in traces[i]['steps'] if s['step_id']==step)
                row.update(pred_step_id=step,pred_agent_id=public_actor(actor),raw_actor_label=actor,valid_output=True,
                    model_revision=response['provenance']['model_revision'],input_tokens=response['usage']['input_tokens'],
                    candidate_order=list(request['questions']['decisive_step']['criteria']),public_request_sha256=body_hash(request),
                    peak_vram_mb=response['measurement']['peak_vram_mb'],peak_reserved_mib=response['measurement']['peak_reserved_mb'],
                    model_wall_ms=response['measurement']['model_wall_ms'],response=response)
            except Exception as e:row['error']=f'{type(e).__name__}: {e}'
            row['latency_ms']=(time.perf_counter()-started)*1000
            stream.write(json.dumps(row,ensure_ascii=False)+'\n');stream.flush();__import__('os').fsync(stream.fileno())
            print(json.dumps({k:row.get(k) for k in ['trace_id','pred_step_id','error','latency_ms']}),flush=True)
            if row['error']:raise RuntimeError(row['error'])


if __name__=='__main__':main()
