"""Ranged official Torch cu124 CPython 3.13 wheel, verified by index SHA256."""
import concurrent.futures
import hashlib
import html
from pathlib import Path
import re
import urllib.parse
import urllib.request

ROOT=Path(__file__).resolve().parents[1]
index=urllib.request.urlopen("https://download.pytorch.org/whl/cu124/torch/",timeout=30).read().decode()
matches=[html.unescape(x) for x in re.findall(r'href="([^"]+)"',index) if '2.6.0%2Bcu124-cp313-cp313-linux_x86_64' in x]
if len(matches)!=1:raise ValueError(matches)
url,fragment=matches[0].split('#',1)
expected=urllib.parse.parse_qs(fragment)['sha256'][0]
name=urllib.parse.unquote(url.rsplit('/',1)[-1])
dest=ROOT/".cache/cuda-wheels"/name;dest.parent.mkdir(parents=True,exist_ok=True)
with urllib.request.urlopen(urllib.request.Request(url,headers={"Range":"bytes=0-0"}),timeout=30) as r:
    size=int(r.headers["Content-Range"].split('/')[-1])
part=dest.with_suffix(".partial")
with part.open('wb') as f:f.truncate(size)
chunk=8*1024*1024
def fetch(i):
    start=i*chunk;end=min(start+chunk,size)-1
    for attempt in range(4):
        try:
            req=urllib.request.Request(url,headers={"Range":f"bytes={start}-{end}"})
            with urllib.request.urlopen(req,timeout=60) as r:
                if not r.headers.get('Content-Range','').startswith(f'bytes {start}-{end}/'):raise ValueError('range mismatch')
                data=r.read(end-start+2)
            if len(data)!=end-start+1:raise ValueError('short read')
            with part.open('r+b') as f:f.seek(start);f.write(data)
            return i
        except Exception:
            if attempt==3:raise
with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
    for n,_ in enumerate(pool.map(fetch,range((size+chunk-1)//chunk)),1):
        if n%16==0:print('torch chunks',n,flush=True)
h=hashlib.sha256()
with part.open('rb') as f:
    for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
if h.hexdigest()!=expected:raise ValueError('Torch SHA256 mismatch')
part.replace(dest)
print('VERIFIED',name,size,expected,flush=True)
