"""Official PyPI ranged wheels for the large CPython 3.13 Linux dependencies."""
import concurrent.futures
import hashlib
import json
from pathlib import Path
import re
import urllib.request
ROOT=Path(__file__).resolve().parents[1]
destdir=ROOT/".cache/linux-wheels";destdir.mkdir(parents=True,exist_ok=True)
packages={"numpy":"2.5.4","scipy":"1.18.1","pandas":"3.1.0","pyarrow":"26.0.1","scikit-learn":"1.9.1", "tokenizers":"0.23.3","transformers":"5.22.1","pydantic-core":"2.50.2","hf-xet":"1.8.0"}


def fetch(kv):
    name,version=kv
    info=json.load(urllib.request.urlopen("https://pypi.org/pypi/"+name+"/"+version+"/json",timeout=40))
    def compatible(filename):
        if filename.endswith("py3-none-any.whl"):return True
        if "manylinux" not in filename or "x86_64" not in filename:return False
        floors=[(int(a),int(b)) for a,b in re.findall(r'manylinux_(\d+)_(\d+)_x86_64',filename)]
        if floors and min(floors)>(2,34):return False
        if "-cp313-cp313-" in filename:return True
        abi=re.search(r'-cp(\d+)-abi3-',filename)
        return bool(abi and int(abi[1])<=313)
    candidates=[f for f in info["urls"] if f["filename"].endswith('.whl') and compatible(f["filename"])]
    if len(candidates)!=1:raise ValueError((name,[f['filename'] for f in candidates]))
    item=candidates[0];dest=destdir/item['filename']
    if dest.exists() and dest.stat().st_size==item['size']:return
    part=dest.with_suffix('.partial')
    with part.open('wb') as f:f.truncate(item['size'])
    chunk=4*1024*1024
    def worker(i):
        start=i*chunk;end=min(start+chunk,item['size'])-1
        for attempt in range(4):
            try:
                req=urllib.request.Request(item['url'],headers={'Range':f'bytes={start}-{end}'})
                with urllib.request.urlopen(req,timeout=60) as r:
                    if not r.headers.get('Content-Range','').startswith(f'bytes {start}-{end}/'):raise ValueError('range mismatch')
                    data=r.read(end-start+2)
                if len(data)!=end-start+1:raise ValueError('short read')
                with part.open('r+b') as f:f.seek(start);f.write(data)
                return
            except Exception:
                if attempt==3:raise
    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:list(pool.map(worker,range((item['size']+chunk-1)//chunk)))
    actual=hashlib.sha256(part.read_bytes()).hexdigest()
    if actual!=item['digests']['sha256']:raise ValueError('checksum '+name)
    part.replace(dest);print('VERIFIED',name,version,item['filename'],actual,flush=True)


with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:list(pool.map(fetch,packages.items()))
