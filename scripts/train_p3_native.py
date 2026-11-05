"""Guarded native kev.train with measurement only; no model/loss replacement."""
import argparse
import json
import os
from pathlib import Path
import sys
import time
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'src'),str(ROOT/'scripts')]
os.environ.update(HF_HOME=str(ROOT/'.cache/huggingface'),HF_HUB_CACHE=str(ROOT/'.cache/huggingface/hub'),
    HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',TMPDIR=str(ROOT/'.cache/tmp'),OMP_NUM_THREADS='8')
(ROOT/'.cache/tmp').mkdir(parents=True,exist_ok=True)
from fa_exp.io import read_json,write_json,read_jsonl,sha256_file,digest
from fa_exp.security import landlock_read_allowlist,system_read_paths
from p3_common import p3_source_hash


def train_read_guard(allowed):
    def hook(event,args):
        if event not in {'open','os.listdir','os.scandir'} or not args or not isinstance(args[0],(str,bytes,os.PathLike)):return
        path=Path(os.fsdecode(args[0])).resolve()
        for name in ['data/private_labels','data/raw','reports','vendor/who_when','vendor/whowhen_pro']:
            base=ROOT/name
            if (path==base or base in path.parents) and path!=allowed:raise PermissionError('trainer may read only its approved sanitized training labels')
    sys.addaudithook(hook)


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--kind',choices=['smoke','pilot'],required=True);args=parser.parse_args()
    freeze=read_json(ROOT/'data/splits/p3_pilot_freeze.json');cfg=freeze['config']
    assert p3_source_hash()==freeze['p3_source_hash']
    contract=read_json(ROOT/'results/p3_pilot/native_contract.json');assert contract['status']=='passed_native_contract_cpu' and contract['freeze_hash']==digest(freeze)
    filename='smoke8.jsonl' if args.kind=='smoke' else 'train128.jsonl'
    data=(ROOT/'data/private_labels/p3_pilot'/filename).resolve()
    assert sha256_file(data)==freeze['smoke_sha256' if args.kind=='smoke' else 'train_sha256']
    ids=freeze['smoke_ids' if args.kind=='smoke' else 'train_ids']
    out=ROOT/f'runs/p3_pilot_v1_{args.kind}'
    assert not out.exists(),'training names are immutable; do not overwrite a failed or finished run'
    out.parent.mkdir(exist_ok=True)
    train_read_guard(data)
    isolation=landlock_read_allowlist(system_read_paths()+[ROOT/'src',ROOT/'scripts',ROOT/'vendor/kev',ROOT/'.cache',ROOT/'models',data,out.parent,
        ROOT/'results/p3_pilot',ROOT/'data/splits/p3_pilot_freeze.json'],required=False)
    import torch
    import kev.train as native
    torch.set_num_threads(8);torch.manual_seed(cfg['seed'])
    assert torch.cuda.device_count()==1
    log=ROOT/f'results/p3_pilot/{args.kind}_loss.jsonl';calls=0
    original_loss=native.batch_loss;original_requests=native.training_requests
    def measured_loss(*a,**kw):
        nonlocal calls
        loss,terms=original_loss(*a,**kw);calls+=1
        with log.open('a',encoding='utf-8') as stream:
            stream.write(json.dumps(dict(microbatch=calls,loss=float(loss.detach()),terms=dict(terms),elapsed_seconds=time.perf_counter()-started))+'\n')
        return loss,terms
    def checked_requests(*a,**kw):
        records=original_requests(*a,**kw)
        assert len(records)==len(ids) and {r['_meta']['id'] for r in records}==set(ids),'native training dropped or added records'
        return records
    native.batch_loss=measured_loss;native.training_requests=checked_requests
    init=ROOT/'.cache/huggingface/hub/models--jaredpalmer--kev-4b/snapshots/6cfce5c2fa4b4bd64026336ab649c5ca78857d52'
    accum=cfg['smoke_gradient_accumulation'] if args.kind=='smoke' else cfg['gradient_accumulation']
    sys.argv=['kev.train','--data',str(data),'--base','Qwen/Qwen3.5-4B-Base','--base_revision','1001bb4d826a52d1f399e183466143f4da7b741b',
        '--init_from',str(init),'--epochs',str(cfg['epochs']),'--lr',str(cfg['learning_rate']),'--batch','1','--accum',str(accum),
        '--weights_dtype','bf16','--dtype','bf16','--checkpointing','1','--lora','16','--lora_targets','all','--head_dim','256',
        '--max_state','8192','--p_none','0','--p_none_distract','0','--p_distract','0','--p_none_pair','0','--replay','0',
        '--seed',str(cfg['seed']),'--device','cuda','--out',str(out)]
    started=time.perf_counter();native.main();torch.cuda.synchronize()
    metrics=read_json(out/'training_metrics.json')
    assert metrics['records_seen']==len(ids) and metrics['optimizer_steps']>0 and max(g['max'] for g in metrics['grad_norm'])>0
    assert sha256_file(out/'adapter_model.safetensors')!=sha256_file(init/'adapter_model.safetensors'),'adapter did not change'
    result=dict(status='completed_actual_native_training',kind=args.kind,records_seen=metrics['records_seen'],microbatches=calls,
        total_wall_seconds=time.perf_counter()-started,peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20,
        peak_reserved_mib=torch.cuda.max_memory_reserved()/2**20,isolation=isolation,
        adapter_sha256=sha256_file(out/'adapter_model.safetensors'),head_sha256=sha256_file(out/'head.pt'),
        frozen_backbone_dtype='bf16',trainable='native rank16 LoRA and pointer head',formal_full_train=False)
    write_json(ROOT/f'results/p3_pilot/{args.kind}_training.json',result);print(json.dumps(result,indent=2))


if __name__=='__main__':main()
