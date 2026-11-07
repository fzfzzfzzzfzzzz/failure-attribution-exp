"""Same pinned native P3 LoRA recipe, with complete recovery I/O."""
import argparse
from contextlib import nullcontext
import datetime
import importlib.metadata
import json
import os
from pathlib import Path
import signal
import sys
import time
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'src'),str(ROOT/'scripts')]
from p3f_common import frozen, OUT, PRIVATE, INIT, BASE_REV, run_tag, checkpoint
from p3r_common import checked, validation_passed, RECOVERY
from p3r_io import ResumeIO, PlannedInterruption, cpu_copy, rng_state, named_trainable
from fa_exp.io import read_json, read_jsonl, write_json, sha256_file, digest
from fa_exp.security import landlock_read_allowlist, system_read_paths
from train_p3_native import train_read_guard


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--lr',type=float,default=1e-5);p.add_argument('--seed',type=int,default=43)
    p.add_argument('--validation-arm',choices=['legacy','continuous','interrupted'])
    p.add_argument('--interrupt-after',type=int,default=0)
    a=p.parse_args(); f=frozen(); execution=checked(); formal=a.validation_arm is None
    if not formal:os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
    if formal:
        validation_passed();assert a.interrupt_after==0
        assert a.lr in f['config']['learning_rates'] and a.seed in f['config']['seeds']
        assert not (OUT/'heldout_gate.json').exists()
        assert read_json(OUT/'native_contract.json')['protocol_hash']==digest(f)
        tag=run_tag(a.lr,a.seed);dest=checkpoint(tag);logdir=OUT/'training'/tag
        data=PRIVATE/'train1181.jsonl';ids=f['splits']['train'];expected_steps=148
        assert sha256_file(data)==f['train_sha256']
    else:
        tag='validation_'+a.validation_arm;dest=ROOT/'runs/p3_resume_validation_v1'/a.validation_arm
        logdir=RECOVERY/'validation'/a.validation_arm;data=PRIVATE/'resume_validation17.jsonl'
        ids=execution['validation_ids'];expected_steps=3
        assert a.lr==1e-5 and a.seed==43 and sha256_file(data)==execution['validation_data_sha256']
    dest.parent.mkdir(parents=True,exist_ok=True);logdir.mkdir(parents=True,exist_ok=True)
    assert not (logdir/'completed.json').exists(), 'never retrain a completed run'
    def stop(sig,frame):raise SystemExit(128+sig)
    for sig in [signal.SIGTERM,signal.SIGINT,signal.SIGHUP]:signal.signal(sig,stop)
    train_read_guard(data.resolve())
    isolation=landlock_read_allowlist(system_read_paths()+[ROOT/'src',ROOT/'scripts',ROOT/'vendor/kev',ROOT/'.cache',ROOT/'models',
        data,dest.parent,logdir,ROOT/'data/splits/p3_formal_v1_freeze.json'],required=True)
    import numpy as np
    import random
    import torch
    import kev.train as native
    assert torch.cuda.device_count()==1;torch.set_num_threads(8);torch.manual_seed(a.seed)
    if not formal:random.seed(a.seed);np.random.seed(a.seed)
    identity=dict(scientific_protocol_hash=digest(f),recovery_source_hash=execution['recovery_source_hash'],
                  run_tag=tag,initial_adapter_sha256=sha256_file(INIT/'adapter_model.safetensors'),
                  initial_head_sha256=sha256_file(INIT/'head.pt'),base_revision=BASE_REV,
                  packages={n:importlib.metadata.version(n) for n in ['torch','transformers','peft','triton']},
                  gpu=torch.cuda.get_device_name())
    io=ResumeIO(dest,logdir/'loss.jsonl',identity,stop_after=a.interrupt_after)
    if a.validation_arm!='legacy':
        from p3r_io import install
        patch_hash=install(native,io,logdir/'native_io_patch.diff')
    else:patch_hash=None
    captured={};main_code=native.main.__code__
    def observe_return(frame,event,arg):
        # Read-only observation: no optimizer/model class is replaced.
        if frame.f_code is main_code and event=='return':
            captured.update({k:frame.f_locals[k] for k in ['model','opt','sched'] if k in frame.f_locals})
    requests=native.training_requests;loss_fn=native.batch_loss
    def checked_requests(*args,**kw):
        values=requests(*args,**kw)
        assert len(values)==len(ids) and {r['_meta']['id'] for r in values}==set(ids)
        return values
    def measured(*args,**kw):
        loss,terms=loss_fn(*args,**kw);io.forward_calls+=1
        batch=args[2]
        with (logdir/'loss.jsonl').open('a',encoding='utf-8') as stream:
            stream.write(json.dumps(dict(microbatch=io.forward_calls,loss=float(loss.detach()),terms=dict(terms),
                request_ids=[v.request_id for v in batch],
                candidate_keys=[[q.get('keys') for q in v.rec['questions']] for v in batch],
                elapsed_seconds=io.prior_wall+time.perf_counter()-started))+'\n');stream.flush()
        return loss,terms
    native.training_requests=checked_requests;native.batch_loss=measured
    sys.argv=['kev.train','--data',str(data),'--base','Qwen/Qwen3.5-4B-Base','--base_revision',BASE_REV,'--init_from',str(INIT),
        '--epochs','1','--lr',str(a.lr),'--batch','1','--accum','8','--weights_dtype','bf16','--dtype','bf16','--checkpointing','1',
        '--lora','16','--lora_targets','all','--head_dim','256','--max_state','8192','--p_none','0','--p_none_distract','0',
        '--p_distract','0','--p_none_pair','0','--replay','0','--seed',str(a.seed),'--device','cuda','--out',str(dest)]
    started=time.perf_counter();io.started=started;outcome='failed';attempt_started=datetime.datetime.now(datetime.timezone.utc).isoformat()
    prior_attempts=list(read_jsonl(logdir/'attempt_history.jsonl')) if (logdir/'attempt_history.jsonl').exists() else []
    if not formal:
        from p3r_diagnostic import deterministic_diagnostic
        diagnostic=deterministic_diagnostic()
    else:diagnostic=nullcontext(None)
    try:
        with diagnostic as diagnostic_info:
            if not formal:sys.setprofile(observe_return)
            try:native.main()
            finally:
                sys.setprofile(None)
                if diagnostic_info is not None:
                    with (logdir/'diagnostic_runtime.jsonl').open('a') as stream:
                        stream.write(json.dumps(dict(pid=os.getpid(),**diagnostic_info))+'\n')
        torch.cuda.synchronize();metrics=read_json(dest/'training_metrics.json')
        assert metrics['records_seen']==len(ids) and metrics['optimizer_steps']==expected_steps
        assert not metrics['truncated_records'] and not metrics['rejected_records']
        assert max(g['max'] for g in metrics['grad_norm'])>0
        if not formal:
            final=dict(parameters=cpu_copy(named_trainable(captured['model'])),buffers=cpu_copy(dict(captured['model'].named_buffers())),
                       optimizer=cpu_copy(captured['opt'].state_dict()),scheduler=cpu_copy(captured['sched'].state_dict()),rng=rng_state())
            torch.save(final,logdir/'final_numeric_state.pt')
        result=dict(status='completed_actual_formal_training' if formal else 'completed_actual_validation_training',
            tag=tag,lr=a.lr,seed=a.seed,epochs=1,records_seen=len(ids),optimizer_steps=expected_steps,microbatches=io.forward_calls,
            total_wall_seconds=sum(v['wall_seconds'] for v in prior_attempts)+time.perf_counter()-started,
            current_attempt_wall_seconds=time.perf_counter()-started,peak_allocated_mib=max(torch.cuda.max_memory_allocated()/2**20,metrics['peak_device_bytes']/2**20),
            peak_reserved_mib=torch.cuda.max_memory_reserved()/2**20,isolation=isolation,protocol_hash=digest(f),
            recovery_source_hash=execution['recovery_source_hash'],native_io_patch_sha256=patch_hash,
            adapter_sha256=sha256_file(dest/'adapter_model.safetensors'),head_sha256=sha256_file(dest/'head.pt'))
        assert result['microbatches']==len(ids)
        write_json(logdir/'completed.json',result);outcome='completed';print(json.dumps(result),flush=True)
    except PlannedInterruption as error:
        outcome='planned_validation_interruption';print(str(error),flush=True)
        if formal:raise
    finally:
        with (logdir/'attempt_history.jsonl').open('a') as stream:
            stream.write(json.dumps(dict(started_utc=attempt_started,ended_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
                wall_seconds=time.perf_counter()-started,outcome=outcome,committed_optimizer_step=io.step,pid=os.getpid()))+'\n')


if __name__=='__main__':main()
