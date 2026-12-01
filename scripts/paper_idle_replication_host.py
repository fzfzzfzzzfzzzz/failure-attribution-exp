"""Check live user CPU activity around the existing whole-host GPU supervisor."""
import argparse
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time


def snapshot():
    processes={}
    for path in Path('/proc').glob('[0-9]*/stat'):
        try:
            if path.stat().st_uid<1000:
                continue
            stat=path.read_text()
            name,tail=stat.rsplit(')',1)
            fields=tail.split()
            processes[int(path.parent.name)]=(int(fields[1]),int(fields[19]),int(fields[11])+int(fields[12]),name.split('(',1)[1])
        except (OSError,ValueError,IndexError):
            continue
    return processes


def busy(before,after,elapsed):
    ignore={os.getpid()}
    while True:
        new={pid for pid,(ppid,_,__,___) in after.items() if ppid in ignore}-ignore
        if not new:
            break
        ignore.update(new)
    found=[]
    for pid,(_,start,ticks,name) in after.items():
        if pid not in before or pid in ignore or before[pid][1]!=start:
            continue
        cores=(ticks-before[pid][2])/os.sysconf('SC_CLK_TCK')/elapsed
        compute=name.startswith(('python','torch','java','julia','matlab','Rscript'))
        if cores>=(0.10 if compute else 0.45):
            found.append(dict(pid=pid,name=name,cores=round(cores,2)))
    return found


def sample(seconds):
    then=time.monotonic()
    before=snapshot()
    time.sleep(seconds)
    return busy(before,snapshot(),time.monotonic()-then)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('plan');parser.add_argument('output');parser.add_argument('sha')
    a=parser.parse_args()
    for _ in range(2):
        foreign=sample(4)
        gpu=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader'],text=True).strip()
        print(json.dumps(dict(event='preflight',time=time.time(),foreign_cpu=foreign,gpu_pids=gpu,load=os.getloadavg())),flush=True)
        if foreign or gpu or os.getloadavg()[0]>max(2,os.cpu_count()*.25):
            return 75
    def stop(sig,frame):
        raise SystemExit(128+sig)
    for sig in (signal.SIGHUP,signal.SIGTERM,signal.SIGINT):
        signal.signal(sig,stop)
    child=subprocess.Popen([sys.executable,'scripts/paper_mount_run.py',a.plan,a.output,a.sha])
    try:
        while child.poll() is None:
            foreign=sample(3)
            if foreign and child.poll() is None:
                print(json.dumps(dict(event='yield_to_foreign_cpu',time=time.time(),processes=foreign)),flush=True)
                return 75
        return child.returncode
    finally:
        if child.poll() is None:
            child.terminate()
            child.wait(timeout=60)


if __name__=='__main__':
    sys.exit(main())
