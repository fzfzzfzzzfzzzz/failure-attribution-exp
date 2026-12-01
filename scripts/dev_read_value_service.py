"""Start one pinned native Kev service on a verified idle card; release it on worker exit."""
import base64
import shlex
import subprocess
import sys
import time
from dev_read_value_ab import DEST, MeasuredCalls, run
from fa_exp.io import write_json

REMOTE = r"""
import fcntl,os,select,signal,socket,subprocess,sys,time
from pathlib import Path
root=Path.home()/'failure-attribution-p2-20261104'
os.chdir(root)
card=7
lock=(root/'.cache'/f'p2_gpu{card}.lock').open('a')
fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
def check():
    data=subprocess.check_output(['nvidia-smi','-i',str(card),'--query-gpu=uuid,memory.free,utilization.gpu,compute_mode','--format=csv,noheader,nounits'],text=True).strip().split(', ')
    return data
def pids(uuid):
    data=subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid','--format=csv,noheader'],text=True)
    return {int(row.split(',')[1]) for row in data.splitlines() if row.startswith(uuid+',')}
for i in range(2):
    uuid,free,util,mode=check()
    if pids(uuid) or int(free)<21000 or int(util)>5 or mode=='Prohibited':
        raise RuntimeError('Card not available')
    if i==0: time.sleep(2)
with socket.socket() as sock: sock.bind(('127.0.0.1',8012))
def stop(*args): raise SystemExit(2)
for sig in (signal.SIGHUP,signal.SIGTERM,signal.SIGINT): signal.signal(sig,stop)
env=dict(os.environ,CUDA_VISIBLE_DEVICES=uuid,OMP_NUM_THREADS='8',PYTHONUNBUFFERED='1')
p=subprocess.Popen([str(root/'.venv-p2/bin/python'),'scripts/p3f_serve.py','--tag','lr2e-5_s42','--split','dev'],env=env,start_new_session=True)
print('owned service',p.pid,'card',uuid,flush=True)
try:
    limit=time.monotonic()+7200
    while p.poll() is None and time.monotonic()<limit:
        if select.select([sys.stdin],[],[],4)[0]:break
        if pids(uuid)-{p.pid}:raise RuntimeError('card acquired by another process')
    if p.poll() not in (None,0):raise RuntimeError('Kev service failed')
finally:
    if p.poll() is None:
        os.killpg(p.pid,signal.SIGTERM)
        try:p.wait(timeout=20)
        except subprocess.TimeoutExpired:
            os.killpg(p.pid,signal.SIGKILL);p.wait()
    print('owned service released',p.pid,flush=True)
"""

def main():
    port=18934
    # Base64 avoids shell quoting and CRLF differences over Windows OpenSSH.
    remote_command=shlex.join(['python3','-u','-c',"import base64;exec(base64.b64decode('"+
                              base64.b64encode(REMOTE.encode()).decode()+"'))"])
    command=['ssh','-T','-o','BatchMode=yes','-o','ExitOnForwardFailure=yes','-o','ServerAliveInterval=15',
             '-L',f'127.0.0.1:{port}:127.0.0.1:8012','lab158',remote_command]
    with (DEST/'service.log').open('a',encoding='utf8') as log:
        child=subprocess.Popen(command,stdin=subprocess.PIPE,stdout=log,stderr=log)
        try:
            api=MeasuredCalls(port); api.stream.close()
            for i in range(100):
                if child.poll() is not None:raise RuntimeError('Service or tunnel ended; see service.log')
                try: meta=api.client.metadata()
                except OSError:time.sleep(2)
                else:break
            else:raise TimeoutError('Model startup')
            write_json(DEST/'service_metadata.json',meta)
            run(port)
        finally:
            if child.poll() is None:
                child.stdin.close()
                try:child.wait(timeout=40)
                except subprocess.TimeoutExpired:child.terminate();child.wait()
    if child.returncode:raise RuntimeError('Service supervisor exit '+str(child.returncode))


if __name__=='__main__':main()

