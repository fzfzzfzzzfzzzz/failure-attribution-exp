"""Bounded P2 supervisor. Cleans only its own process groups on every exit."""
import argparse
import ctypes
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
from fa_exp.io import read_json,read_jsonl,write_json
from p2_common import HttpPredictor
children=[]


def terminate_own_children():
    for child in reversed(children):
        if child.poll() is not None:continue
        try:os.killpg(child.pid,signal.SIGTERM)
        except ProcessLookupError:continue
        try:child.wait(timeout=15)
        except subprocess.TimeoutExpired:
            os.killpg(child.pid,signal.SIGKILL);child.wait(timeout=10)


def child_death_signal():
    parent=os.getppid()
    if ctypes.CDLL(None).prctl(1,signal.SIGTERM)!=0:raise OSError('cannot install parent-death cleanup')
    if os.getppid()!=parent:os.kill(os.getpid(),signal.SIGTERM)


def spawn(args,**kwargs):
    p=subprocess.Popen(args,cwd=ROOT,start_new_session=True,preexec_fn=child_death_signal,**kwargs)
    children.append(p);return p


def gpu_rows():
    output=subprocess.check_output(['nvidia-smi','--query-gpu=index,uuid,memory.free,utilization.gpu','--format=csv,noheader,nounits'],text=True)
    return [[s.strip() for s in line.split(',')] for line in output.splitlines()]


def external_gpu_pids(uuid):
    output=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid,gpu_uuid','--format=csv,noheader'],text=True)
    own={p.pid for p in children}
    return [int(line.split(',')[0]) for line in output.splitlines() if uuid in line and int(line.split(',')[0]) not in own]


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--gpu',type=int,default=0)
    parser.add_argument('--phase',choices=['smoke','full','all'],default='all');args=parser.parse_args()
    os.chdir(ROOT)
    def stop(signum,frame):raise SystemExit(f'supervisor received signal {signum}')
    for sig in [signal.SIGTERM,signal.SIGINT,signal.SIGHUP,signal.SIGALRM]:signal.signal(sig,stop)
    signal.alarm(10800)
    lock=(ROOT/f'.cache/p2_gpu{args.gpu}.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    rows=gpu_rows();row=next(r for r in rows if int(r[0])==args.gpu)
    if int(row[2])<21000 or int(row[3])>5 or external_gpu_pids(row[1]):raise RuntimeError('selected GPU is occupied; no process was touched')
    write_json(ROOT/f'results/environment/p2_gpu_before_{args.phase}.json',dict(gpus=rows,selected_gpu=args.gpu))
    env={**os.environ,'CUDA_VISIBLE_DEVICES':str(args.gpu),'OMP_NUM_THREADS':'8'}
    python=str(ROOT/'.venv-p2/bin/python');status=ROOT/'results/p2_pipeline_status.json'
    write_json(status,dict(status='running',phase=args.phase,gpu=args.gpu,fine_tuning=False))
    try:
        assert read_json(ROOT/'data/splits/p2_protocol_freeze.json')['status']=='frozen_before_p2_inference'
        # No prompt/config changes or accuracy-based selection occur in this pipeline.
        for method,script,port in [('qwen','serve_qwen_p2.py',8010),('kev','serve_kev.py',8009)]:
            if external_gpu_pids(row[1]):raise RuntimeError('another job acquired this GPU; stop our experiment')
            command=[python,'scripts/'+script,'--port',str(port)]
            if method=='kev':command+=['--device','cuda']
            with (ROOT/f'results/environment/p2_{method}_server.log').open('a') as log:
                service=spawn(command,env=env,stdout=log,stderr=subprocess.STDOUT)
                client=HttpPredictor(f'http://127.0.0.1:{port}','/v1/p2/qwen' if method=='qwen' else '/v1/systemone')
                deadline=time.monotonic()+600
                while True:
                    if service.poll() is not None:raise RuntimeError(f'{method} service exited: {service.returncode}')
                    if time.monotonic()>deadline:raise TimeoutError('model startup exceeded 600 seconds')
                    try:client.metadata();break
                    except Exception:time.sleep(2)
                splits={'smoke':['dev_smoke'],'full':['ww_locked'],'all':['dev_smoke','ww_locked']}[args.phase]
                for split in splits:
                    worker=spawn([python,'scripts/p2_worker.py','--method',method,'--split',split,'--resume'],env=env)
                    while worker.poll() is None:
                        if service.poll() is not None:raise RuntimeError('service died during inference')
                        if external_gpu_pids(row[1]):raise RuntimeError('another job appeared; release our model')
                        time.sleep(2)
                    if worker.returncode:raise RuntimeError(f'{method}/{split} worker failed: {worker.returncode}')
                    records=list(read_jsonl(ROOT/f'results/p2_{method}_{split}/predictions.jsonl'))
                    assert len(records)==(20 if split=='dev_smoke' else 184) and all(r['valid_output'] for r in records)
                os.killpg(service.pid,signal.SIGTERM);service.wait(timeout=15)
            print('released model',method,flush=True)
        result=dict(status='completed_smoke_only' if args.phase=='smoke' else 'completed_actual_inference',
            phase=args.phase,models=['qwen','kev'],gpu=args.gpu,smoke_per_model=20,
            locked_per_model=0 if args.phase=='smoke' else 184,fine_tuning=False,reasoning=False)
        write_json(status,result)
        if args.phase=='smoke':write_json(ROOT/'results/p2_smoke_status.json',result)
    except BaseException as e:
        write_json(status,dict(status='stopped_with_error',error=f'{type(e).__name__}: {e}',fine_tuning=False));raise
    finally:
        terminate_own_children()
        released=dict(gpus=gpu_rows(),own_live_children=[p.pid for p in children if p.poll() is None])
        write_json(ROOT/f'results/environment/p2_gpu_after_{args.phase}.json',released)
        write_json(ROOT/'results/environment/p2_gpu_after.json',released)
        fcntl.flock(lock,fcntl.LOCK_UN);lock.close()


if __name__=='__main__':main()
