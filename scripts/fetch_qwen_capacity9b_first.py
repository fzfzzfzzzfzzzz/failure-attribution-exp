"""Download the first shard locally to avoid I/O on a now-busy source GPU host."""
from datetime import datetime,timezone
import json
import os
from pathlib import Path
import shutil
import sys
import threading
import traceback
from fetch_qwen_capacity9b import ROOT,REPO,REV,sha
from download_ranges import download


def main():
    metadata=ROOT/'results/p5_capacity9b_transfer/official_metadata.json'
    expected_metadata='e7be39876345efbd9346abd27fa2a812821fc802c28a84906e71815f4a0e6e22'
    if sha(metadata)!=expected_metadata:raise ValueError('cached official metadata changed')
    info=json.loads(metadata.read_text(encoding='utf8'))
    if info['id']!=REPO or info['sha']!=REV:raise ValueError('pinned identity differs')
    item=next(x for x in info['siblings'] if x['rfilename']=='model.safetensors-00001-of-00004.safetensors')
    if shutil.disk_usage(ROOT).free<item['size']+30*2**30:raise RuntimeError('retain 30GiB local buffer')
    path=download(REPO,REV,item['rfilename'],item['size'],item['lfs']['sha256'])
    if sha(path)!=item['lfs']['sha256']:raise ValueError('official first-shard SHA mismatch')
    return dict(file=item['rfilename'],bytes=item['size'],sha256=item['lfs']['sha256'],official_metadata_sha256=expected_metadata)


if __name__=='__main__':
    folder=ROOT/'results/p5_capacity9b_transfer'/datetime.now(timezone.utc).strftime('first_local_%Y%m%d_%H%M%S')
    folder.mkdir(parents=True,exist_ok=False)
    status=dict(status='running',started_utc=datetime.now(timezone.utc).isoformat(),source_sha256=sha(Path(__file__)),
        reason='lab157 acquired other users GPU work; do not copy its large shard during that work. No remote GPU or local model inference.')
    def save():(folder/'status.json').write_text(json.dumps(status,indent=2)+'\n',encoding='utf8')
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
    with (folder/'download.log').open('x',encoding='utf8') as logfile:
        sys.stdout=Tee(original,logfile)
        try:
            status['verified']=main();status['status']='completed_first_shard_for_transfer'
        except BaseException as exc:
            status.update(status='failed_download',error=f'{type(exc).__name__}: {exc}')
            (folder/'failure.txt').write_text(traceback.format_exc(),encoding='utf8');raise
        finally:
            timer.cancel();status['ended_utc']=datetime.now(timezone.utc).isoformat();save();sys.stdout=original
