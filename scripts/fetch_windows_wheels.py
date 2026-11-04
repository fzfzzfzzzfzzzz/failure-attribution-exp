"""Verified ranged fallback for the Windows runtime's largest PyPI wheels."""
import concurrent.futures
import hashlib
import json
from pathlib import Path
import urllib.request
from packaging.tags import cpython_tags,compatible_tags
from packaging.utils import parse_wheel_filename
ROOT=Path(__file__).resolve().parents[1]
items=json.loads((ROOT/"results/environment/windows_wheel_sources.json").read_text(encoding="utf-8"))
destdir=ROOT/".cache/windows-wheels";destdir.mkdir(parents=True,exist_ok=True)
tags=list(cpython_tags((3,12),abis=["cp312"],platforms=["win_amd64"]))+list(compatible_tags((3,12),interpreter="cp312",platforms=["win_amd64"]))


def fetch(kv):
    name,info=kv
    def rank(f):
        compatible=set(parse_wheel_filename(f["filename"])[3])
        return min((i for i,t in enumerate(tags) if t in compatible),default=99999)
    item=min(info["files"],key=rank)
    if rank(item)==99999:raise ValueError("no compatible wheel "+name)
    dest=destdir/item["filename"]
    if dest.exists() and dest.stat().st_size==item["size"]:return
    part=dest.with_suffix(".partial")
    with part.open("wb") as f:f.truncate(item["size"])
    chunk=4*1024*1024
    def worker(i):
        start=i*chunk;end=min(start+chunk,item["size"])-1
        req=urllib.request.Request(item["url"],headers={"Range":f"bytes={start}-{end}"})
        with urllib.request.urlopen(req,timeout=60) as r:
            if r.status!=206 or not r.headers.get("Content-Range","").startswith(f"bytes {start}-{end}/"):
                raise ValueError((r.status,r.headers.get("Content-Range")))
            data=r.read(end-start+2)
        if len(data)!=end-start+1:raise ValueError("wrong length")
        with part.open("r+b") as f:f.seek(start);f.write(data)
    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:
        list(pool.map(worker,range((item["size"]+chunk-1)//chunk)))
    if hashlib.sha256(part.read_bytes()).hexdigest()!=item["sha256"]:raise ValueError("checksum "+name)
    part.replace(dest);print("VERIFIED",name,info["version"],item["size"],flush=True)


with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:list(pool.map(fetch,items.items()))
