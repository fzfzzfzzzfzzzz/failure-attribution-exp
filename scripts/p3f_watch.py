"""Local bounded transport watcher; no GPU allocation and no experiment reruns."""
import datetime
import json
import os
from pathlib import Path
import subprocess
import sys
import time
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'results/p3_formal_v1'
REMOTE='/home/fangc/failure-attribution-p2-20261104'


def write(path,value):
    temp=path.with_suffix('.tmp');temp.write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n',encoding='utf-8');os.replace(temp,path)


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    lock=(OUT/'local_watch.lock').open('a+b');lock.write(b'0');lock.flush();lock.seek(0)
    if os.name=='nt':
        import msvcrt
        msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
    else:
        import fcntl
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    write(OUT/'local_watch_pid.json',dict(pid=os.getpid(),started_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),gpu_used=False))
    deadline=time.monotonic()+280800;failures=0
    while time.monotonic()<deadline and not (OUT/'local_watch.stop').exists():
        try:
            command=f'cd {REMOTE} && .venv-p2/bin/python scripts/p3f_export.py'
            reply=subprocess.run(['ssh','-o','BatchMode=yes','-o','ConnectTimeout=15','lab158',command],capture_output=True,text=True,encoding='utf-8',timeout=90,check=True)
            state=json.loads(reply.stdout);write(OUT/'remote_status.json',state)
            if state['status']=='running':failures=0
            print(json.dumps(dict(observed_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),**state)),flush=True)
            if state['status']!='running':
                command=f'cd {REMOTE} && .venv-p2/bin/python scripts/p3f_export.py --export'
                exported=subprocess.run(['ssh','-o','BatchMode=yes','lab158',command],capture_output=True,text=True,encoding='utf-8',timeout=900,check=True)
                info=json.loads(exported.stdout);write(OUT/'remote_export.json',info)
                partial=ROOT/'results/p3-formal-delivery.partial.tar.gz';archive=ROOT/'results/p3-formal-delivery.tar.gz'
                subprocess.run(['scp','-o','BatchMode=yes',f"lab158:{info['remote_archive']}",str(partial)],check=True,timeout=3600)
                subprocess.run([sys.executable,'scripts/receive_delivery.py',str(partial),'--sha256',info['sha256'],'--manifest',info['manifest']],cwd=ROOT,check=True)
                os.replace(partial,archive)
                verified=subprocess.run([sys.executable,'scripts/verify_p3f_records.py','--manifest',info['manifest']],cwd=ROOT,capture_output=True,text=True,encoding='utf-8',check=True)
                print(verified.stdout,flush=True);write(OUT/'local_delivery_receipt.json',dict(**info,local_archive=str(archive),verification=json.loads(verified.stdout)))
                return
        except Exception as error:
            failures+=1;write(OUT/'local_watch_error.json',dict(error=f'{type(error).__name__}: {error}',consecutive_failures=failures,
                observed_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),server_job_stopped_by_this_watcher=False))
            print(f'watch/transport error: {error}',flush=True)
            if failures>=12:return
        time.sleep(300)
    write(OUT/'local_watch_finished.json',dict(reason='bounded deadline or explicit stop file',server_job_stopped_by_this_watcher=False))


if __name__=='__main__':main()
