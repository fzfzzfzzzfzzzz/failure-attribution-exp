"""One ordered public-only inference pass. No retries or private reads."""
import argparse
import json
import os
from pathlib import Path
import sys
import time
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'src'),str(ROOT/'scripts')]
from p3f_common import frozen,OUT,PUBLIC,heldout_gate
from fa_exp.io import read_json,read_jsonl,write_json,digest
from fa_exp.models.kev import KevSystemOne
from fa_exp.security import install_audit_guard,landlock_read_allowlist,system_read_paths
from p2_common import public_actor,body_hash


def main():
    p=argparse.ArgumentParser();p.add_argument('--tag',required=True);p.add_argument('--split',required=True);a=p.parse_args()
    f=frozen();c=f['config'];assert a.split in ['dev',*c['test_splits']]
    if a.split!='dev':heldout_gate(a.tag)
    audit=list(read_jsonl(OUT/'input_audit.jsonl'));assert digest(audit)==f['input_audit_hash']
    expected={r['trace_id']:r for r in audit if r['split']==a.split}
    ids=f['splits'][a.split];dest=OUT/'evaluation'/a.tag/a.split;dest.mkdir(parents=True,exist_ok=True)
    assert not (dest/'predictions.jsonl').exists(),'no replacement or hidden rerun of actual predictions'
    install_audit_guard(ROOT)
    isolation=landlock_read_allowlist(system_read_paths()+[ROOT/'src',ROOT/'scripts',ROOT/'data/splits/p3_formal_v1_freeze.json',
        ROOT/'data/processed/traces.jsonl',PUBLIC/a.split,dest],required=True)
    traces={r['trace_id']:r for r in read_jsonl(ROOT/'data/processed/traces.jsonl') if r['trace_id'] in set(ids)}
    predictor=KevSystemOne(f"http://127.0.0.1:{c['service_port']}",c['request_timeout_seconds'])
    metadata=predictor.metadata();assert metadata['models'][0]['temperature']==1. and metadata['models'][0]['dtype']=='bfloat16'
    write_json(dest/'service_metadata.json',metadata)
    warmup=dict(model='kev-4b',state='Task: copy 2. Planner says 2; Worker copies 3. The task failed.',questions={'decisive_step':dict(type='choice',instructions='Which step is the earliest decisive error?',criteria={'s0001':'Planner says 2','s0002':'Worker copies 3'})})
    warm=predictor.predict(warmup);write_json(dest/'warmup.json',warm);kernel=digest(warm['provenance']['kernel_environment'])
    assert warm['provenance']['checkpoint_identity']['protocol_hash']==digest(f)
    write_json(dest/'run_manifest.json',dict(tag=a.tag,split=a.split,trace_ids=ids,protocol_hash=digest(f),isolation=isolation,
        heldout_gate_required=a.split!='dev',kernel_hash=kernel))
    valid=0
    with (dest/'predictions.jsonl').open('x',encoding='utf-8',newline='\n') as stream:
        for i in ids:
            req=read_json(PUBLIC/a.split/f'{i}.json');start=time.perf_counter()
            assert body_hash(req)==expected[i]['request_sha256']
            row=dict(trace_id=i,method=a.tag,split=a.split,valid_output=False,pred_step_id=None,pred_agent_id=None,error=None,
                public_request_sha256=body_hash(req),candidate_order=list(req['questions']['decisive_step']['criteria']))
            try:
                response=predictor.predict(req);row['response']=response
                assert response['usage']['input_tokens']<=8192 and digest(response['provenance']['kernel_environment'])==kernel
                assert response['provenance']['checkpoint_identity']['tag']==a.tag
                step=response['answers']['decisive_step']['choice'];assert step in req['questions']['decisive_step']['criteria']
                actor=next(s['agent_id'] for s in traces[i]['steps'] if s['step_id']==step)
                row.update(valid_output=True,pred_step_id=step,pred_agent_id=public_actor(actor),raw_actor_label=actor,
                    input_tokens=response['usage']['input_tokens'],model_wall_ms=response['measurement']['model_wall_ms'],
                    peak_vram_mb=response['measurement']['peak_vram_mb'],peak_reserved_mib=response['measurement']['peak_reserved_mb'])
                valid+=1
            except Exception as error:row['error']=f'{type(error).__name__}: {error}'
            row['latency_ms']=(time.perf_counter()-start)*1000
            stream.write(json.dumps(row,ensure_ascii=False)+'\n');stream.flush();os.fsync(stream.fileno())
            print(json.dumps({k:row.get(k) for k in ['trace_id','pred_step_id','error','latency_ms']}),flush=True)
    write_json(dest/'completed.json',dict(status='completed_actual_attempts',scheduled=len(ids),attempted=len(ids),valid=valid,
        invalid=len(ids)-valid,protocol_hash=digest(f),retry_count=0))


if __name__=='__main__':main()
