"""Bounded remote checkpoint download from already pinned official metadata."""
from datetime import datetime,timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import threading
import time
import traceback
import urllib.request
from fetch_qwen_capacity9b import ROOT,REPO,REV,sha
from download_ranges import download

# The exact archived official metadata hash; no live listing is used for selection.
EXPECTED='e7be39876345efbd9346abd27fa2a812821fc802c28a84906e71815f4a0e6e22'


def verify(path,item):
    if not path.is_file() or path.stat().st_size!=item['size']:return False
    actual=sha(path);expected=item.get('lfs',{}).get('sha256')
    if expected:return actual==expected
    data=path.read_bytes()
    return hashlib.sha1(f'blob {len(data)}\0'.encode()+data).hexdigest()==item['blobId']


def main():
    metadata=ROOT/'results/p5_capacity9b_control_v1/official_metadata.json'
    if sha(metadata)!=EXPECTED:raise ValueError('official metadata changed')
    info=json.loads(metadata.read_text(encoding='utf8'))
    if info['id']!=REPO or info['sha']!=REV:raise ValueError('pinned model identity differs')
    selected=[r for r in info['siblings'] if '/' not in r['rfilename'] and r['rfilename']!='.gitattributes']
    dest=(ROOT/'.cache/huggingface/hub/models--Qwen--Qwen3.5-9B/snapshots'/REV).resolve()
    expected_root=(ROOT/'.cache/huggingface/hub/models--Qwen--Qwen3.5-9B/snapshots').resolve()
    if dest.parent!=expected_root:raise ValueError('destination escaped pinned snapshot')
    dest.mkdir(parents=True,exist_ok=True)
    needed=sum(r['size'] for r in selected if not (dest/r['rfilename']).is_file() or (dest/r['rfilename']).stat().st_size!=r['size'])
    if shutil.disk_usage(dest).free<needed+30*2**30:raise RuntimeError('retain 30GiB disk buffer')
    verified=[]
    for item in sorted(selected,key=lambda r:(r['rfilename'].endswith('.safetensors'),r['rfilename'])):
        path=(dest/item['rfilename']).resolve()
        if path.parent!=dest:raise ValueError('unsafe manifest filename')
        if path.exists() and path.stat().st_size!=item['size']:
            target=path.with_name(path.name+'.incomplete_scp_'+datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S'))
            if target.exists() or target.parent!=dest:raise ValueError('partial archive path collision')
            print('PRESERVE_PARTIAL',path.name,path.stat().st_size,target.name,flush=True);path.rename(target)
        if not path.exists():
            if path.name.endswith('.safetensors'):
                download(REPO,REV,path.name,item['size'],item['lfs']['sha256'])
            else:
                with urllib.request.urlopen(f'https://huggingface.co/{REPO}/resolve/{REV}/{path.name}?capacity_metadata=1',timeout=45) as response:data=response.read(item['size']+1)
                if len(data)!=item['size']:raise ValueError('metadata length mismatch')
                with path.open('xb') as stream:stream.write(data)
        if not verify(path,item):raise ValueError('official file hash mismatch: '+path.name)
        record=dict(file=path.name,bytes=item['size'],sha256=sha(path));verified.append(record);print('VERIFIED_REMOTE',json.dumps(record),flush=True)
    if len(verified)!=15 or sum(r['file'].endswith('.safetensors') for r in verified)!=4:raise ValueError('incomplete model file set')
    return verified


if __name__=='__main__':
    folder=ROOT/'results/p5_capacity9b_setup'/datetime.now(timezone.utc).strftime('lab158_from_metadata_%Y%m%d_%H%M%S')
    folder.mkdir(parents=True,exist_ok=False)
    status=dict(status='running_checkpoint_download',started_utc=datetime.now(timezone.utc).isoformat(),source_sha256=sha(Path(__file__)),official_metadata_sha256=EXPECTED)
    lock=threading.Lock();done=threading.Event()
    def save():
        with lock:(folder/'status.json').write_text(json.dumps(status,indent=2)+'\n',encoding='utf8')
    def abort(reason,code):
        status.update(status=reason,ended_utc=datetime.now(timezone.utc).isoformat());save();os._exit(code)
    def monitor():
        started=time.monotonic()
        while not done.is_set():
            try:
                result=subprocess.run(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader'],text=True,capture_output=True,timeout=10,check=True)
                if result.stdout.strip():abort('download_stopped_for_external_gpu_work',75)
            except Exception as exc:
                status['monitor_error']=type(exc).__name__+': '+str(exc);abort('download_monitor_failed',76)
            if time.monotonic()-started>7200:abort('download_timeout',124)
            done.wait(15)
    # No GPU allocations. Stop this downloader alone if someone starts GPU work.
    save()
    try:
        probe=subprocess.run(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader'],text=True,capture_output=True,timeout=10,check=True)
        if probe.stdout.strip():abort('download_stopped_for_external_gpu_work',75)
    except Exception as exc:
        status['monitor_error']=type(exc).__name__+': '+str(exc);abort('download_monitor_failed',76)
    thread=threading.Thread(target=monitor,daemon=True);thread.start()
    class Tee:
        def __init__(self,*streams):self.streams=streams
        def write(self,text):
            for stream in self.streams:stream.write(text);stream.flush()
        def flush(self):
            for stream in self.streams:stream.flush()
    original=sys.stdout
    with (folder/'download.log').open('x',encoding='utf8') as logfile:
        sys.stdout=Tee(original,logfile)
        try:
            status['files']=main();status['status']='completed_checkpoint_files_verified'
        except BaseException as exc:
            status.update(status='failed_checkpoint_download',error=type(exc).__name__+': '+str(exc))
            (folder/'failure.txt').write_text(traceback.format_exc(),encoding='utf8');raise
        finally:
            done.set();thread.join(timeout=12);status['ended_utc']=datetime.now(timezone.utc).isoformat();save();sys.stdout=original
