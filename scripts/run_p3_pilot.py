"""One bounded pilot; own-group cleanup on error, timeout or parent death."""
import argparse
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
from fa_exp.io import read_json,write_json,read_jsonl,digest
from p3_common import p3_source_hash
from run_p2 import spawn,children,terminate_own_children,gpu_rows
from p2_common import HttpPredictor


def foreign_gpu_pids(uuid):
    owned={p.pid for p in children if p.poll() is None}
    output=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid,gpu_uuid','--format=csv,noheader'],text=True)
    foreign=[]
    for line in output.splitlines():
        if uuid not in line:continue
        pid=int(line.split(',')[0])
        try:group=os.getpgid(pid)
        except ProcessLookupError:continue
        if group not in owned:foreign.append(pid)
    return foreign


def main():
    os.chdir(ROOT);freeze=read_json(ROOT/'data/splits/p3_pilot_freeze.json');cfg=freeze['config']
    assert cfg['training_enabled'] and not cfg['formal_full_train'] and p3_source_hash()==freeze['p3_source_hash']
    assert read_json(ROOT/'results/p3_pilot/native_contract.json')['status']=='passed_native_contract_cpu'
    def stop(sig,frame):raise SystemExit(f'P3 supervisor signal {sig}')
    for sig in [signal.SIGTERM,signal.SIGINT,signal.SIGHUP,signal.SIGALRM]:signal.signal(sig,stop)
    signal.alarm(cfg['pipeline_timeout_seconds'])
    lock=(ROOT/'.cache/p2_gpu0.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    rows=gpu_rows();gpu=next(r for r in rows if r[0]=='0')
    if int(gpu[2])<21000 or int(gpu[3])>5 or foreign_gpu_pids(gpu[1]):raise RuntimeError('GPU 0 occupied; no process touched')
    write_json(ROOT/'results/environment/p3_gpu_before.json',dict(gpus=rows))
    env={**os.environ,'CUDA_VISIBLE_DEVICES':'0','OMP_NUM_THREADS':'8'};python=str(ROOT/'.venv-p2/bin/python')
    status=ROOT/'results/p3_pilot/status.json';phases=[]
    def state(phase):write_json(status,dict(status='running',phase=phase,completed_phases=phases,formal_full_training=False,heldout_evaluation=False))
    def available():
        row=next(r for r in gpu_rows() if r[0]=='0')
        if int(row[2])<21000 or int(row[3])>5 or foreign_gpu_pids(gpu[1]):
            raise RuntimeError('GPU 0 is no longer idle; no other process touched')
    def wait_owned(child,timeout):
        deadline=time.monotonic()+timeout
        while child.poll() is None:
            if time.monotonic()>deadline:raise TimeoutError('P3 child exceeded bounded phase time')
            if foreign_gpu_pids(gpu[1]):raise RuntimeError('another job acquired GPU 0; release our experiment')
            time.sleep(2)
        if child.returncode:raise RuntimeError(f'P3 child failed: {child.returncode}')
    def train(kind):
        available()
        state('train_'+kind)
        with (ROOT/f'results/p3_pilot/{kind}_train.log').open('w') as log:
            child=spawn([python,'scripts/train_p3_native.py','--kind',kind],env=env,stdout=log,stderr=subprocess.STDOUT)
            wait_owned(child,cfg['training_phase_timeout_seconds'])
        assert read_json(ROOT/f'results/p3_pilot/{kind}_training.json')['status']=='completed_actual_native_training'
        phases.append('train_'+kind)
    def evaluate(arm):
        available()
        state('evaluate_'+arm)
        with (ROOT/f'results/p3_pilot/{arm}_server.log').open('w') as log:
            service=spawn([python,'scripts/serve_kev_p3.py','--arm',arm],env=env,stdout=log,stderr=subprocess.STDOUT)
            client=HttpPredictor('http://127.0.0.1:8011','/v1/systemone')
            deadline=time.monotonic()+600
            while True:
                if foreign_gpu_pids(gpu[1]):raise RuntimeError('another job acquired GPU 0 during loading; release our experiment')
                if service.poll() is not None:raise RuntimeError(f'P3 {arm} service failed')
                if time.monotonic()>deadline:raise TimeoutError('service loading exceeded 600 seconds')
                try:client.metadata();break
                except Exception:time.sleep(2)
            with (ROOT/f'results/p3_pilot/{arm}_inference.log').open('w') as output:
                worker=spawn([python,'scripts/p3_eval_worker.py','--arm',arm],env=env,stdout=output,stderr=subprocess.STDOUT)
                wait_owned(worker,1800)
            rows=list(read_jsonl(ROOT/f'results/p3_pilot/{arm}/predictions.jsonl'))
            assert len(rows)==140 and all(r['valid_output'] for r in rows)
            os.killpg(service.pid,signal.SIGTERM);service.wait(timeout=15)
        phases.append('evaluate_'+arm)
    try:
        train('smoke')
        evaluate('zs_merged_reference');evaluate('zs_unmerged_matched')
        train('pilot');evaluate('pilot_ft_unmerged')
        write_json(status,dict(status='completed_actual_small_pilot',completed_phases=phases,
            smoke_train_records=8,pilot_train_records=128,dev_per_arm=140,formal_full_training=False,
            pro_test_evaluated=False,framework_holdout_evaluated=False,who_184_evaluated=False,p4_p5_executed=False))
    except BaseException as e:
        write_json(status,dict(status='stopped_with_error',error=f'{type(e).__name__}: {e}',completed_phases=phases,
            formal_full_training=False,heldout_evaluation=False));raise
    finally:
        terminate_own_children()
        write_json(ROOT/'results/environment/p3_gpu_after.json',dict(gpus=gpu_rows(),own_live_children=[p.pid for p in children if p.poll() is None]))
        fcntl.flock(lock,fcntl.LOCK_UN);lock.close()


if __name__=='__main__':main()
