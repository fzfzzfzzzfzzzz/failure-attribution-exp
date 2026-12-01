"""Run the short CPU replay only on an idle lab host; save samples and exit state."""
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

def sample():
    def smi(query):
        return subprocess.check_output(['nvidia-smi',query,'--format=csv,noheader,nounits'],text=True,timeout=8).strip()
    return dict(time=time.time(), gpu=smi('--query-gpu=memory.free,utilization.gpu').splitlines(),
                compute=smi('--query-compute-apps=pid'), load=os.getloadavg()[0], cores=os.cpu_count())

def require_idle(snapshot):
    readings=[list(map(int,row.split(','))) for row in snapshot['gpu']]
    if (len(readings)!=8 or any(free<21000 or util>5 for free,util in readings)
            or snapshot['compute'] or snapshot['load']>max(1,snapshot['cores']*.05)):
        raise RuntimeError('other compute activity or insufficient idle resources')

def main():
    phase,expected,worker_sha=sys.argv[1:4]
    if phase not in ('pilot','train','dev'):raise ValueError(phase)
    worker=Path(sys.argv[4] if len(sys.argv)==5 else 'p5_field_witness.py')
    if str(worker) not in ('p5_field_witness.py','p5_field_witness_v2.py'):raise ValueError(worker)
    if hashlib.sha256(worker.read_bytes()).hexdigest()!=worker_sha:raise ValueError('worker source differs')
    path=Path(phase+'_predictions.jsonl')
    started=time.time(); status=dict(phase=phase,worker_sha=worker_sha,input_sha=expected,preflight=[])
    child=None
    def interrupted(*_):raise SystemExit(1)
    for sig in (signal.SIGINT,signal.SIGTERM,signal.SIGHUP):signal.signal(sig,interrupted)
    try:
        for i in range(2):
            snap=sample();status['preflight'].append(snap);require_idle(snap)
            if i==0:time.sleep(2)
        child=subprocess.Popen([sys.executable,str(worker),phase+'.json',expected,str(path)],env={**os.environ,'CUDA_VISIBLE_DEVICES':''})
        child.wait(timeout=25)
        if child.returncode:raise RuntimeError('CPU worker failed')
        status.update(completed=True,prediction_sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    finally:
        if child is not None and child.poll() is None:
            child.kill();child.wait()
        status.update(own_live_children=[],elapsed=time.time()-started,after=sample())
        with Path(phase+'_host.json').open('x',encoding='utf8') as f:json.dump(status,f,indent=2)

if __name__=='__main__':main()
