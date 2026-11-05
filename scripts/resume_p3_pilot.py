"""Continue only unstarted phases after an idle-utilization telemetry stop.

The original frozen inference/training code, protocol, predictions and checkpoint
remain immutable. This controller waits for utilization telemetry to settle.
"""
import fcntl
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'src'),str(ROOT/'scripts')]
from fa_exp.io import read_json,write_json,read_jsonl,sha256_file,digest
from p3_common import p3_source_hash
from run_p2 import spawn,children,terminate_own_children,gpu_rows
from run_p3_pilot import foreign_gpu_pids
from p2_common import HttpPredictor


def main():
    os.chdir(ROOT);freeze=read_json(ROOT/'data/splits/p3_pilot_freeze.json');cfg=freeze['config'];out=ROOT/'results/p3_pilot'
    assert p3_source_hash()==freeze['p3_source_hash']
    old=read_json(out/'status.json');phases=['train_smoke','evaluate_zs_merged_reference']
    assert old['status']=='stopped_with_error' and old['completed_phases']==phases
    assert old['error']=='RuntimeError: GPU 0 is no longer idle; no other process touched'
    assert len(list(read_jsonl(out/'zs_merged_reference/predictions.jsonl')))==140
    assert not (ROOT/'runs/p3_pilot_v1_pilot').exists() and not (out/'zs_unmerged_matched/predictions.jsonl').exists()
    write_json(out/'status_attempt1.json',old)
    write_json(ROOT/'results/environment/p3_gpu_after_attempt1.json',read_json(ROOT/'results/environment/p3_gpu_after.json'))
    write_json(out/'continuation_manifest.json',dict(reason='utilization telemetry lag after service exit, despite all GPU memory released',
        controller_sha256=sha256_file(Path(__file__)),original_protocol_hash=digest(freeze),prior_completed_phases=list(phases),
        original_frozen_code_and_inputs_unchanged=True,restarted_completed_prediction_or_training=False))
    def stop(sig,frame):raise SystemExit(f'P3 continuation signal {sig}')
    for sig in [signal.SIGTERM,signal.SIGINT,signal.SIGHUP,signal.SIGALRM]:signal.signal(sig,stop)
    signal.alarm(cfg['pipeline_timeout_seconds'])
    lock=(ROOT/'.cache/p2_gpu0.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    gpu=next(r for r in gpu_rows() if r[0]=='0');env={**os.environ,'CUDA_VISIBLE_DEVICES':'0','OMP_NUM_THREADS':'8'};python=str(ROOT/'.venv-p2/bin/python')
    def idle():
        deadline=time.monotonic()+45;stable=0
        while time.monotonic()<deadline:
            if foreign_gpu_pids(gpu[1]):raise RuntimeError('another job owns GPU 0; no other process touched')
            row=next(r for r in gpu_rows() if r[0]=='0')
            stable=stable+1 if int(row[2])>=21000 and int(row[3])<=5 else 0
            if stable>=2:return
            time.sleep(2)
        raise RuntimeError('GPU 0 did not settle within 45 seconds; no other process touched')
    def state(phase):write_json(out/'status.json',dict(status='running',phase=phase,completed_phases=list(phases),continuation=True,formal_full_training=False,heldout_evaluation=False))
    def wait_owned(child,timeout):
        deadline=time.monotonic()+timeout
        while child.poll() is None:
            if time.monotonic()>deadline:raise TimeoutError('bounded continuation phase exceeded')
            if foreign_gpu_pids(gpu[1]):raise RuntimeError('another job acquired GPU 0; release our experiment')
            time.sleep(2)
        if child.returncode:raise RuntimeError(f'P3 child failed: {child.returncode}')
    def evaluate(arm):
        idle();state('evaluate_'+arm)
        with (out/f'{arm}_server.log').open('x') as log:
            service=spawn([python,'scripts/serve_kev_p3.py','--arm',arm],env=env,stdout=log,stderr=subprocess.STDOUT)
            client=HttpPredictor('http://127.0.0.1:8011','/v1/systemone');deadline=time.monotonic()+600
            while True:
                if foreign_gpu_pids(gpu[1]):raise RuntimeError('another job acquired GPU 0 while loading')
                if service.poll() is not None:raise RuntimeError(f'{arm} model service failed')
                if time.monotonic()>deadline:raise TimeoutError('service loading exceeded 600 seconds')
                try:client.metadata();break
                except Exception:time.sleep(2)
            with (out/f'{arm}_inference.log').open('x') as log2:
                worker=spawn([python,'scripts/p3_eval_worker.py','--arm',arm],env=env,stdout=log2,stderr=subprocess.STDOUT);wait_owned(worker,1800)
            rows=list(read_jsonl(out/arm/'predictions.jsonl'));assert len(rows)==140 and all(r['valid_output'] for r in rows)
            os.killpg(service.pid,signal.SIGTERM);service.wait(timeout=15)
        phases.append('evaluate_'+arm)
    try:
        idle();write_json(ROOT/'results/environment/p3_gpu_before_continuation.json',dict(gpus=gpu_rows()))
        evaluate('zs_unmerged_matched')
        idle();state('train_pilot')
        with (out/'pilot_train.log').open('x') as log:
            child=spawn([python,'scripts/train_p3_native.py','--kind','pilot'],env=env,stdout=log,stderr=subprocess.STDOUT)
            wait_owned(child,cfg['training_phase_timeout_seconds'])
        assert read_json(out/'pilot_training.json')['status']=='completed_actual_native_training'
        phases.append('train_pilot');evaluate('pilot_ft_unmerged')
        write_json(out/'status.json',dict(status='completed_actual_small_pilot',completed_phases=phases,continuation=True,
            smoke_train_records=8,pilot_train_records=128,dev_per_arm=140,formal_full_training=False,
            pro_test_evaluated=False,framework_holdout_evaluated=False,who_184_evaluated=False,p4_p5_executed=False))
    except BaseException as e:
        write_json(out/'status.json',dict(status='stopped_with_error',error=f'{type(e).__name__}: {e}',completed_phases=phases,
            continuation=True,formal_full_training=False,heldout_evaluation=False));raise
    finally:
        terminate_own_children()
        write_json(ROOT/'results/environment/p3_gpu_after.json',dict(gpus=gpu_rows(),own_live_children=[p.pid for p in children if p.poll() is None]))
        fcntl.flock(lock,fcntl.LOCK_UN);lock.close()


if __name__=='__main__':main()
