"""GPU equivalence experiment and ownership-safe bounded validation supervisor."""
import argparse
import datetime
import fcntl
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'src'),str(ROOT/'scripts')]
from p3r_common import checked, RECOVERY
from p3f_common import frozen
from fa_exp.io import read_json, read_jsonl, write_json, digest
from run_p2 import spawn, children, terminate_own_children, gpu_rows
from p3f_run import foreign_gpu_pids
V=RECOVERY/'validation'


def utc():return datetime.datetime.now(datetime.timezone.utc).isoformat()


def compare():
    os.environ['CUDA_VISIBLE_DEVICES']=''
    import numpy as np
    import torch
    arms={name:torch.load(V/name/'final_numeric_state.pt',map_location='cpu',weights_only=False)
          for name in ['legacy','continuous','interrupted']}
    comparisons={}
    def walk(a,b,path,stats):
        if torch.is_tensor(a):
            assert torch.is_tensor(b) and a.shape==b.shape and a.dtype==b.dtype,path
            stats['tensors']+=1;stats['elements']+=a.numel()
            if not torch.equal(a,b):
                stats['mismatches'].append(dict(path=path,max_abs=float((a.double()-b.double()).abs().max())))
        elif isinstance(a,np.ndarray):
            assert isinstance(b,np.ndarray) and a.dtype==b.dtype and np.array_equal(a,b),path
        elif isinstance(a,dict):
            assert list(a)==list(b),path
            for key in a:walk(a[key],b[key],path+'/'+str(key),stats)
        elif isinstance(a,(list,tuple)):
            assert type(a)==type(b) and len(a)==len(b),path
            for i,(x,y) in enumerate(zip(a,b)):walk(x,y,path+'/'+str(i),stats)
        else:assert a==b,(path,a,b)
    for name in ['continuous','interrupted']:
        stats=dict(tensors=0,elements=0,mismatches=[])
        walk(arms['legacy'],arms[name],name,stats)
        assert not stats['mismatches'],json.dumps(stats['mismatches'][:8])
        comparisons[name]=stats
    progress={name:list(read_jsonl(V/name/'loss.jsonl')) for name in arms}
    for name in ['continuous','interrupted']:
        assert len(progress[name])==len(progress['legacy'])==17
        for left,right in zip(progress['legacy'],progress[name]):
            assert all(left[k]==right[k] for k in ['microbatch','loss','terms','request_ids','candidate_keys'])
    events=list(read_jsonl(V/'interrupted'/'attempt_history.jsonl'))
    assert [e['outcome'] for e in events]==['planned_validation_interruption','planned_validation_interruption','completed']
    assert [e['committed_optimizer_step'] for e in events]==[1,2,3]
    execution=checked()
    result=dict(status='passed_bitwise_native_resume_equivalence',scientific_protocol_hash=digest(frozen()),
        recovery_source_hash=execution['recovery_source_hash'],records=17,optimizer_steps=3,accumulation=8,
        full_budget_and_multi_positive_records_included=True,interrupted_after_steps=[1,2],process_restarts=2,
        short_final_accumulation_group=1,comparisons=comparisons,losses_and_candidate_orders_bitwise_equal=True,
        optimizer_scheduler_rng_buffers_bitwise_equal=True,private_test_labels_read=False,checked_utc=utc())
    result['validation_only_runtime']=execution['validation_only_runtime']
    result['formal_runtime_controls_unchanged']=True
    write_json(V/'result.json',result);print(json.dumps(result,indent=2))


def run():
    os.chdir(ROOT);checked();V.mkdir(parents=True,exist_ok=True)
    assert not (V/'result.json').exists(), 'validation output is immutable'
    def stop(sig,frame):raise SystemExit(f'validation signal {sig}')
    for sig in [signal.SIGTERM,signal.SIGINT,signal.SIGHUP,signal.SIGALRM]:signal.signal(sig,stop)
    signal.alarm(3600)
    lock=(ROOT/'.cache/p2_gpu0.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    gpu=next(r for r in gpu_rows() if r[0]=='0');phase='initializing'
    def status(value='running',**kw):
        write_json(V/'status.json',dict(status=value,phase=phase,pid=os.getpid(),updated_utc=utc(),**kw))
    def idle():
        stable=0;deadline=time.monotonic()+120
        while time.monotonic()<deadline:
            row=next(r for r in gpu_rows() if r[0]=='0')
            stable=stable+1 if not foreign_gpu_pids(gpu[1]) and int(row[2])>=21000 and int(row[3])<=5 else 0
            if stable==2:return
            time.sleep(5)
        raise RuntimeError('GPU0 not idle; no foreign process touched')
    try:
        write_json(V/'gpu_before.json',dict(gpus=gpu_rows(),utc=utc()))
        stages=[('legacy',0),('continuous',0),('interrupted',1),('interrupted',2),('interrupted',0)]
        for index,(arm,cut) in enumerate(stages):
            phase=f'{index+1}/5/{arm}/stop{cut}';status();idle()
            command=[str(ROOT/'.venv-p2/bin/python'),'scripts/p3r_train.py','--validation-arm',arm,'--interrupt-after',str(cut)]
            with (V/f'process_{index+1}_{arm}.log').open('x') as log:
                child=spawn(command,env={**os.environ,'CUDA_VISIBLE_DEVICES':'0','OMP_NUM_THREADS':'8','PYTHONUNBUFFERED':'1'},stdout=log,stderr=subprocess.STDOUT)
                deadline=time.monotonic()+900
                while child.poll() is None:
                    if foreign_gpu_pids(gpu[1]):raise RuntimeError('foreign GPU0 job appeared; release our validation')
                    if time.monotonic()>deadline:raise TimeoutError('validation phase exceeded 900 seconds')
                    time.sleep(3)
                assert child.returncode==0,f'validation child failed: {child.returncode}; inspect process log'
        terminate_own_children();phase='offline_bitwise_compare';status();compare();status('passed')
    except BaseException as error:
        status('failed',error=f'{type(error).__name__}: {error}');raise
    finally:
        terminate_own_children()
        write_json(V/'gpu_after.json',dict(gpus=gpu_rows(),own_live_children=[p.pid for p in children if p.poll() is None],utc=utc()))
        fcntl.flock(lock,fcntl.LOCK_UN);lock.close()


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--run',action='store_true');p.add_argument('--launch',action='store_true');a=p.parse_args()
    if a.run:run()
    elif a.launch:
        checked();V.mkdir(parents=True,exist_ok=True)
        assert not (V/'launch.json').exists(), 'inspect existing validation before any retry'
        with (V/'supervisor.log').open('xb') as log:
            child=subprocess.Popen([str(ROOT/'.venv-p2/bin/python'),'-u','scripts/p3r_validate.py','--run'],cwd=ROOT,
                stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True,close_fds=True)
        value=dict(pid=child.pid,launched_utc=utc(),durable_after_ssh_disconnect=True)
        write_json(V/'launch.json',value);print(json.dumps(value))
    else:print(json.dumps(read_json(V/'status.json')))
