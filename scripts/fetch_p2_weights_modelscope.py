"""Official Qwen ModelScope transport; accept ONLY the pinned HF weight hashes."""
import concurrent.futures
import hashlib
import json
import os
from pathlib import Path
import signal
import time
import urllib.request
ROOT=Path(__file__).resolve().parents[1]
REV='851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a'
FILES=[('model.safetensors-00001-of-00002.safetensors',5329398688,'26a93f066e1916adb13453dae5a0c707c0fbc71299ed98779571a907b8e74c61'),
       ('model.safetensors-00002-of-00002.safetensors',3990429408,'cb544bd9bfae93dc59b0f22b292f5933573854a7f9b97835c67060d7d910e188')]


def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
    return h.hexdigest()


def main():
    signal.alarm(3600)
    destination=ROOT/'.cache/huggingface/hub/models--Qwen--Qwen3.5-4B/snapshots'/REV
    destination.mkdir(parents=True,exist_ok=True)
    records=[]
    for name,size,expected in FILES:
        target=destination/name;partial=target.with_suffix(target.suffix+'.ranged');status=target.with_suffix(target.suffix+'.chunks.json')
        if not target.exists() or target.stat().st_size!=size or sha(target)!=expected:
            chunk=16*1024*1024;done=set(json.loads(status.read_text()) if status.exists() else [])
            if not partial.exists():
                assert not done,'missing partial with completed chunk ledger'
                with partial.open('wb') as f:f.truncate(size)
            assert partial.stat().st_size==size
            def fetch(i):
                start=i*chunk;end=min(start+chunk,size)-1
                for attempt in range(3):
                    try:
                        url=f'https://modelscope.cn/models/Qwen/Qwen3.5-4B/resolve/master/{name}?p2_range_start={start}'
                        request=urllib.request.Request(url,headers={'Range':f'bytes={start}-{end}'})
                        with urllib.request.urlopen(request,timeout=90) as r:
                            assert r.status==206 and r.headers.get('Content-Range','').startswith(f'bytes {start}-{end}/')
                            data=r.read(end-start+2)
                        assert len(data)==end-start+1
                        with partial.open('r+b') as f:f.seek(start);f.write(data)
                        return i
                    except Exception:
                        if attempt==2:raise
                        time.sleep(1)
            pool=concurrent.futures.ThreadPoolExecutor(max_workers=12)
            futures=[pool.submit(fetch,i) for i in range((size+chunk-1)//chunk) if i not in done]
            try:
                for future in concurrent.futures.as_completed(futures):
                    done.add(future.result());temp=status.with_suffix('.pending');temp.write_text(json.dumps(sorted(done)));temp.replace(status)
                    if len(done)%16==0:print(name,len(done),'/',(size+chunk-1)//chunk,flush=True)
            except BaseException:
                for future in futures:future.cancel()
                pool.shutdown(wait=False,cancel_futures=True);raise
            else:pool.shutdown(wait=True)
            assert sha(partial)==expected,'full pinned weight SHA256 mismatch'
            partial.replace(target)
        records.append(dict(file=name,bytes=size,sha256=expected,hf_revision=REV,transport='official Qwen ModelScope resolve/master; bytes accepted only after matching pinned HF SHA256'))
        print('VERIFIED PINNED WEIGHT',name,size,expected,flush=True)
    (ROOT/'results/environment/qwen_p2_weight_transport.json').write_text(json.dumps(records,indent=2),encoding='utf-8')


if __name__=='__main__':main()
