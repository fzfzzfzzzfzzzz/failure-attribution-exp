"""Durable single-GPU pipeline. Own children die with supervisor; never kill foreign jobs."""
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
from p3f_common import frozen,OUT,run_tag,checkpoint
from fa_exp.io import read_json,read_jsonl,write_json,sha256_file,digest
from run_p2 import spawn,children,terminate_own_children,gpu_rows
from p2_common import HttpPredictor


def utc():return datetime.datetime.now(datetime.timezone.utc).isoformat()


def write_state(value):
    path=OUT/'status.json';temp=OUT/'status.tmp';write_json(temp,value);os.replace(temp,path)


def foreign_gpu_pids(uuid):
    owned={p.pid for p in children if p.poll() is None}
    output=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid,gpu_uuid','--format=csv,noheader'],text=True,timeout=10)
    result=[]
    for line in output.splitlines():
        if uuid not in line:continue
        pid=int(line.split(',')[0])
        try:group=os.getpgid(pid)
        except ProcessLookupError:continue
        if group not in owned:result.append(pid)
    return result


def main():
    os.chdir(ROOT);f=frozen();cfg=f['config'];python=str(ROOT/'.venv-p2/bin/python')
    assert read_json(OUT/'native_contract.json')['protocol_hash']==digest(f)
    def stop(sig,frame):raise SystemExit(f'formal supervisor signal {sig}')
    for sig in [signal.SIGTERM,signal.SIGINT,signal.SIGHUP,signal.SIGALRM]:signal.signal(sig,stop)
    signal.alarm(cfg['pipeline_timeout_seconds'])
    lock=(ROOT/'.cache/p2_gpu0.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    gpu=next(r for r in gpu_rows() if r[0]=='0');completed=[];stage='initializing';last_heartbeat=0;active_loss=None
    env={**os.environ,'CUDA_VISIBLE_DEVICES':'0','OMP_NUM_THREADS':'8','PYTHONUNBUFFERED':'1'}
    def state(force=False):
        nonlocal last_heartbeat
        if not force and time.monotonic()-last_heartbeat<15:return
        last_heartbeat=time.monotonic();extra={}
        if active_loss and active_loss.exists():
            lines=active_loss.read_text().splitlines();extra['forward_microbatches']=len(lines)
            if lines:
                try:extra['last_loss']=json.loads(lines[-1])
                except json.JSONDecodeError:pass
        write_state(dict(status='running',phase=stage,pid=os.getpid(),updated_utc=utc(),completed_phases=list(completed),
            protocol_hash=digest(f),planned_training_runs=6,formal_p3_completed=False,p4_p5_executed=False,**extra))
    def idle():
        deadline=time.monotonic()+cfg['idle_wait_timeout_seconds'];stable=0
        while time.monotonic()<deadline:
            row=next(r for r in gpu_rows() if r[0]=='0');other=foreign_gpu_pids(gpu[1])
            stable=stable+1 if not other and int(row[2])>=21000 and int(row[3])<=5 else 0
            if stable>=2:return
            state();time.sleep(5)
        raise TimeoutError('GPU0 never became idle; no foreign process touched')
    def wait(child,timeout,use_gpu=True,service=None):
        deadline=time.monotonic()+timeout
        while child.poll() is None:
            if time.monotonic()>deadline:raise TimeoutError('bounded phase exceeded')
            if use_gpu and foreign_gpu_pids(gpu[1]):raise RuntimeError('foreign job acquired GPU0; release our experiment')
            if service is not None and service.poll() is not None:raise RuntimeError('native model service died')
            state();time.sleep(3)
        if child.returncode:raise RuntimeError(f'own child failed with exit code {child.returncode}')
    def train(lr,seed):
        nonlocal stage,active_loss
        tag=run_tag(lr,seed);dest=OUT/'training'/tag;done=dest/'completed.json'
        if done.exists():
            result=read_json(done);assert result['protocol_hash']==digest(f) and result['records_seen']==1181
            assert sha256_file(checkpoint(tag)/'adapter_model.safetensors')==result['adapter_sha256']
            completed.append('train/'+tag);return
        assert not checkpoint(tag).exists(),'partial training output is immutable; inspect before explicit recovery'
        stage='waiting_gpu/train/'+tag;active_loss=None;state(True);idle()
        stage='train/'+tag;state(True);dest.mkdir(parents=True,exist_ok=True);active_loss=dest/'loss.jsonl'
        with (dest/'console.log').open('x') as log:
            child=spawn([python,'scripts/p3f_train.py','--lr',str(lr),'--seed',str(seed)],env=env,stdout=log,stderr=subprocess.STDOUT)
            wait(child,cfg['train_phase_timeout_seconds'])
        assert read_json(done)['status']=='completed_actual_formal_training'
        completed.append('train/'+tag);active_loss=None;state(True)
    def evaluate(tag,split):
        nonlocal stage
        dest=OUT/'evaluation'/tag/split;done=dest/'completed.json'
        if done.exists():
            assert read_json(done)['protocol_hash']==digest(f)
            assert len(list(read_jsonl(dest/'predictions.jsonl')))==len(f['splits'][split])
            completed.append('evaluate/'+tag+'/'+split);return
        assert not (dest/'predictions.jsonl').exists(),'partial inference is immutable; never silently rerun'
        stage='waiting_gpu/evaluate/'+tag+'/'+split;state(True);idle();dest.mkdir(parents=True,exist_ok=True)
        stage='evaluate/'+tag+'/'+split;state(True)
        with (dest/'server.log').open('x') as log:
            server=spawn([python,'scripts/p3f_serve.py','--tag',tag,'--split',split],env=env,stdout=log,stderr=subprocess.STDOUT)
            client=HttpPredictor(f"http://127.0.0.1:{cfg['service_port']}",'/v1/systemone');deadline=time.monotonic()+600
            while True:
                if server.poll() is not None:raise RuntimeError('model loading failed; see server.log')
                if time.monotonic()>deadline:raise TimeoutError('model loading exceeded 600 seconds')
                if foreign_gpu_pids(gpu[1]):raise RuntimeError('foreign GPU0 job appeared during loading')
                try:client.metadata();break
                except Exception:state();time.sleep(3)
            with (dest/'worker.log').open('x') as output:
                worker=spawn([python,'scripts/p3f_worker.py','--tag',tag,'--split',split],env=env,stdout=output,stderr=subprocess.STDOUT)
                wait(worker,cfg['eval_phase_timeout_seconds'],service=server)
            assert read_json(done)['attempted']==len(f['splits'][split])
            os.killpg(server.pid,signal.SIGTERM);server.wait(timeout=20)
        completed.append('evaluate/'+tag+'/'+split);state(True)
    def cpu(mode):
        nonlocal stage
        stage='offline/'+mode;state(True)
        with (OUT/f'offline_{mode}.log').open('x') as log:
            proc=spawn([python,'scripts/p3f_score.py',mode],env={**env,'CUDA_VISIBLE_DEVICES':''},stdout=log,stderr=subprocess.STDOUT)
            wait(proc,1800,use_gpu=False)
        completed.append('offline/'+mode)
    try:
        write_json(OUT/'gpu_before.json',dict(gpus=gpu_rows(),utc=utc()))
        state(True)
        for lr in cfg['learning_rates']:
            for seed in cfg['seeds']:
                tag=run_tag(lr,seed);train(lr,seed);evaluate(tag,'dev')
        if not (OUT/'heldout_gate.json').exists():cpu('select')
        else:assert read_json(OUT/'heldout_gate.json')['selection_sha256']==sha256_file(OUT/'selection.json')
        selection=read_json(OUT/'selection.json')
        for tag in ['zs_unmerged',*selection['selected_tags']]:
            for split in cfg['test_splits']:evaluate(tag,split)
        terminate_own_children()
        write_json(OUT/'resource_after_models.json',dict(gpus=gpu_rows(),own_live_children=[p.pid for p in children if p.poll() is None],utc=utc()))
        if not (OUT/'final/metrics.json').exists():cpu('final')
        assert read_json(OUT/'final/metrics.json')['status']=='completed_actual_formal_p3'
        write_state(dict(status='completed_actual_formal_p3',completed_phases=completed,updated_utc=utc(),pid=os.getpid(),
            training_runs=6,selected_test_seeds=3,test_predictions=4*595,dev_predictions=6*140,formal_p3_completed=True,p4_p5_executed=False))
    except BaseException as error:
        write_state(dict(status='stopped_with_error',phase=stage,error=f'{type(error).__name__}: {error}',updated_utc=utc(),
            pid=os.getpid(),completed_phases=completed,formal_p3_completed=False,p4_p5_executed=False));raise
    finally:
        terminate_own_children();write_json(OUT/'gpu_after.json',dict(gpus=gpu_rows(),own_live_children=[p.pid for p in children if p.poll() is None],utc=utc()))
        fcntl.flock(lock,fcntl.LOCK_UN);lock.close()


def launch(resume=False):
    f=frozen();assert read_json(OUT/'native_contract.json')['protocol_hash']==digest(f)
    lock=(ROOT/'.cache/p3_formal_launch.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    prior=OUT/'launch.json'
    if prior.exists():
        old=read_json(prior)
        try:
            command=Path(f"/proc/{old['pid']}/cmdline").read_bytes()
            if b'p3f_run.py' in command:raise RuntimeError('the formal controller is already running')
        except FileNotFoundError:pass
        assert resume,'use --resume only after inspecting the saved error; no implicit relaunch'
        assert read_json(OUT/'status.json')['status']!='completed_actual_formal_p3'
        with (OUT/'launch_history.jsonl').open('a') as history:history.write(json.dumps(old)+'\n')
    with (OUT/'supervisor.log').open('ab') as log:
        child=subprocess.Popen([str(ROOT/'.venv-p2/bin/python'),'-u','scripts/p3f_run.py','--run'],cwd=ROOT,start_new_session=True,
            stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,close_fds=True)
    info=dict(pid=child.pid,launched_utc=utc(),protocol_hash=digest(f),durable_after_ssh_disconnect=True)
    write_json(prior,info);print(json.dumps(info,indent=2));fcntl.flock(lock,fcntl.LOCK_UN);lock.close()


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--run',action='store_true');p.add_argument('--launch',action='store_true');p.add_argument('--resume',action='store_true');a=p.parse_args()
    if a.launch:launch(a.resume)
    elif a.run:main()
    else:print(json.dumps(read_json(OUT/'status.json'),indent=2))
