"""One immutable native LoRA/head run, with only approved train labels readable."""
import argparse
import json
import os
from pathlib import Path
import sys
import time
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'src'),str(ROOT/'scripts')]
from p3f_common import frozen,OUT,PRIVATE,INIT,BASE_REV,run_tag,checkpoint
from fa_exp.io import read_json,write_json,sha256_file,digest
from fa_exp.security import landlock_read_allowlist,system_read_paths
from train_p3_native import train_read_guard


def main():
    p=argparse.ArgumentParser();p.add_argument('--lr',type=float,required=True);p.add_argument('--seed',type=int,required=True);a=p.parse_args()
    f=frozen();c=f['config'];assert a.lr in c['learning_rates'] and a.seed in c['seeds']
    assert not (OUT/'heldout_gate.json').exists(),'no training after held-out gate opened'
    assert read_json(OUT/'native_contract.json')['protocol_hash']==digest(f)
    tag=run_tag(a.lr,a.seed);dest=checkpoint(tag);assert not dest.exists(),'immutable run, never overwrite'
    data=PRIVATE/'train1181.jsonl';assert sha256_file(data)==f['train_sha256']
    dest.parent.mkdir(exist_ok=True);logdir=OUT/'training'/tag;logdir.mkdir(parents=True,exist_ok=True)
    train_read_guard(data.resolve())
    isolation=landlock_read_allowlist(system_read_paths()+[ROOT/'src',ROOT/'scripts',ROOT/'vendor/kev',ROOT/'.cache',ROOT/'models',
        data,dest.parent,logdir,ROOT/'data/splits/p3_formal_v1_freeze.json'],required=True)
    import torch
    import kev.train as native
    assert torch.cuda.device_count()==1;torch.set_num_threads(8);torch.manual_seed(a.seed)
    loss_fn=native.batch_loss;requests=native.training_requests;calls=0;seen_ids=set()
    def checked(*args,**kw):
        records=requests(*args,**kw)
        assert len(records)==1181 and {r['_meta']['id'] for r in records}==set(f['splits']['train'])
        return records
    def measured(*args,**kw):
        nonlocal calls
        loss,terms=loss_fn(*args,**kw);calls+=1
        with (logdir/'loss.jsonl').open('a',encoding='utf-8') as stream:
            stream.write(json.dumps(dict(microbatch=calls,loss=float(loss.detach()),terms=dict(terms),elapsed_seconds=time.perf_counter()-started))+'\n')
        return loss,terms
    native.batch_loss=measured;native.training_requests=checked
    sys.argv=['kev.train','--data',str(data),'--base','Qwen/Qwen3.5-4B-Base','--base_revision',BASE_REV,'--init_from',str(INIT),
        '--epochs','1','--lr',str(a.lr),'--batch','1','--accum','8','--weights_dtype','bf16','--dtype','bf16','--checkpointing','1',
        '--lora','16','--lora_targets','all','--head_dim','256','--max_state','8192','--p_none','0','--p_none_distract','0',
        '--p_distract','0','--p_none_pair','0','--replay','0','--seed',str(a.seed),'--device','cuda','--out',str(dest)]
    started=time.perf_counter();native.main();torch.cuda.synchronize();metrics=read_json(dest/'training_metrics.json')
    assert metrics['records_seen']==1181 and metrics['optimizer_steps']==148 and not metrics['truncated_records'] and not metrics['rejected_records']
    assert max(g['max'] for g in metrics['grad_norm'])>0
    weights={k:sha256_file(dest/n) for k,n in [('adapter_sha256','adapter_model.safetensors'),('head_sha256','head.pt')]}
    assert weights['adapter_sha256']!=sha256_file(INIT/'adapter_model.safetensors')
    result=dict(status='completed_actual_formal_training',tag=tag,lr=a.lr,seed=a.seed,epochs=1,records_seen=1181,optimizer_steps=148,microbatches=calls,
        total_wall_seconds=time.perf_counter()-started,peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20,
        peak_reserved_mib=torch.cuda.max_memory_reserved()/2**20,isolation=isolation,protocol_hash=digest(f),**weights)
    write_json(logdir/'completed.json',result);print(json.dumps(result,indent=2),flush=True)


if __name__=='__main__':main()
