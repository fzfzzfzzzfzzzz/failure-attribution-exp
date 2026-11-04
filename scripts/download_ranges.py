"""Fallback for large HTTP transfers stalled by the host network. SHA256 verified."""
import concurrent.futures
import hashlib
import json
import os
from pathlib import Path
import time
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
REPO = "Qwen/Qwen3.5-4B-Base"
REV = "1001bb4d826a52d1f399e183466143f4da7b741b"


def download(repo, revision, name, size, expected_hash):
    dest = ROOT/".cache/huggingface/hub"/("models--"+repo.replace("/","--"))/"snapshots"/revision/name
    if dest.exists() and dest.stat().st_size == size:
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    partial = dest.with_suffix(dest.suffix+".ranged")
    status = dest.with_suffix(dest.suffix+".chunks.json")
    chunk = 16*1024*1024
    total = (size+chunk-1)//chunk
    done = set(json.loads(status.read_text()) if status.exists() else [])
    if not partial.exists():
        with partial.open("wb") as f:
            f.truncate(size)
    def worker(i):
        start, end = i*chunk, min((i+1)*chunk,size)-1
        for attempt in range(4):
            try:
                url = f"https://huggingface.co/{repo}/resolve/{revision}/{name}?range_start={start}"
                req = urllib.request.Request(url, headers={"Range":f"bytes={start}-{end}"})
                with urllib.request.urlopen(req, timeout=40) as r:
                    if r.status != 206 or not r.headers.get("Content-Range","").startswith(f"bytes {start}-{end}/"):
                        raise ValueError((r.status,r.headers.get("Content-Range")))
                    data = r.read(end-start+2)
                if len(data) != end-start+1:
                    raise ValueError(("short range",len(data),end-start+1))
                with partial.open("r+b") as f:
                    f.seek(start); f.write(data)
                return i
            except Exception:
                if attempt==3: raise
                time.sleep(1)
    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:
        futures=[pool.submit(worker,i) for i in range(total) if i not in done]
        for future in concurrent.futures.as_completed(futures):
            done.add(future.result())
            status.write_text(json.dumps(sorted(done)))
            if len(done)%16==0 or len(done)==total:
                print(name,len(done),"/",total,flush=True)
    h=hashlib.sha256()
    with partial.open("rb") as f:
        for b in iter(lambda:f.read(8*1024*1024),b""): h.update(b)
    if h.hexdigest()!=expected_hash:
        raise ValueError(f"SHA256 mismatch {name}")
    os.replace(partial,dest)
    print("VERIFIED",name,size,h.hexdigest(),flush=True)
    return dest


if __name__=="__main__":
    listing=json.load(urllib.request.urlopen(f"https://huggingface.co/api/models/{REPO}/tree/{REV}",timeout=30))
    for f in listing:
        if f["path"].endswith(".safetensors"):
            download(REPO,REV,f["path"],f["size"],f["lfs"]["oid"])
