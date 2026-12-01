"""Transfer fallback: download only shards not already verified on lab157."""
import json
from pathlib import Path
import shutil
import sys
import time
import threading
import os
import traceback
import urllib.request
from fetch_qwen_capacity9b import ROOT, REPO, REV, sha, main as metadata
from download_ranges import download


def main():
    # Metadata helper has its own explicit metadata-only switch. No weight shard
    # or completed manifest is fabricated for the missing first local shard.
    sys.argv=[sys.argv[0],'--metadata-only']
    for attempt in range(4):
        try:metadata();break
        except Exception:
            if attempt==3:raise
            print('RETRY_METADATA',attempt+1,flush=True);time.sleep(2**attempt)
    for attempt in range(4):
        try:
            with urllib.request.urlopen(f'https://huggingface.co/api/models/{REPO}/revision/{REV}?blobs=true',timeout=30) as response:
                info=json.load(response)
            break
        except Exception:
            if attempt==3:raise
            print('RETRY_LISTING',attempt+1,flush=True);time.sleep(2**attempt)
    if info['sha']!=REV or info['id']!=REPO:raise ValueError('pinned metadata differs')
    output=ROOT/'results/p5_capacity9b_transfer';output.mkdir(parents=True,exist_ok=True)
    (output/'official_metadata.json').write_text(json.dumps(info,indent=2)+'\n',encoding='utf8')
    selected=[x for x in info['siblings'] if x['rfilename'].endswith('.safetensors') and '00001-of-00004' not in x['rfilename']]
    if len(selected)!=3:raise ValueError('unexpected remaining shards')
    needed=sum(x['size'] for x in selected)
    if shutil.disk_usage(ROOT).free<needed+30*2**30:raise RuntimeError('retain at least 30 GiB local buffer')
    verified=[]
    for item in selected:
        expected=item['lfs']['sha256'];path=download(REPO,REV,item['rfilename'],item['size'],expected)
        if sha(path)!=expected:raise ValueError('official shard checksum differs')
        verified.append(dict(file=item['rfilename'],bytes=item['size'],sha256=expected))
        print('VERIFIED_REMAINING',item['rfilename'],item['size'],expected,flush=True)
    record=dict(status='three_remaining_shards_verified_for_transfer_only',repo=REPO,revision=REV,files=verified,
        missing_locally='First shard remains verified on lab157; local directory is not a complete runnable checkpoint.',
        official_metadata_sha256=sha(output/'official_metadata.json'))
    (output/'remaining_verified.json').write_text(json.dumps(record,indent=2)+'\n',encoding='utf8')
    print(json.dumps(record),flush=True)


if __name__=='__main__':
    from datetime import datetime,timezone
    directory=ROOT/'results/p5_capacity9b_transfer'/datetime.now(timezone.utc).strftime('attempt_%Y%m%d_%H%M%S')
    directory.mkdir(parents=True,exist_ok=False)
    status=dict(status='running',started_utc=datetime.now(timezone.utc).isoformat(),source_sha256=sha(Path(__file__)))
    def save():
        (directory/'status.json').write_text(json.dumps(status,indent=2)+'\n',encoding='utf8')
    def deadline():
        status.update(status='download_timeout',ended_utc=datetime.now(timezone.utc).isoformat());save();os._exit(124)
    timer=threading.Timer(7200,deadline);timer.daemon=True;timer.start();save()
    class Tee:
        def __init__(self,*streams):self.streams=streams
        def write(self,text):
            for stream in self.streams:stream.write(text);stream.flush()
        def flush(self):
            for stream in self.streams:stream.flush()
    original=sys.stdout
    with (directory/'download.log').open('x',encoding='utf8') as logfile:
        sys.stdout=Tee(original,logfile)
        try:
            main();status['status']='completed_three_shards_for_transfer'
        except BaseException as exc:
            status.update(status='failed_download',error=f'{type(exc).__name__}: {exc}')
            (directory/'failure.txt').write_text(traceback.format_exc(),encoding='utf8');raise
        finally:
            timer.cancel();status['ended_utc']=datetime.now(timezone.utc).isoformat();save();sys.stdout=original
