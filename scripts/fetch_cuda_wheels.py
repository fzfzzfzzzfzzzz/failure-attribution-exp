"""Official PyPI wheels, ranged transport fallback; each SHA256 is verified."""
import concurrent.futures
import hashlib
import json
from pathlib import Path
import re
import time
import urllib.request

ROOT=Path(__file__).resolve().parents[1]
WHEELS=ROOT/".cache/cuda-wheels"
WHEELS.mkdir(parents=True,exist_ok=True)
dependency_record=ROOT/"results/environment/torch_cuda_dependencies.json"
if dependency_record.exists():
    packages=[tuple(x) for x in json.loads(dependency_record.read_text(encoding="utf-8"))["packages"]]
else:
    metadata=next((ROOT/".cache/uv-wsl/archive-v0").glob("*/torch-2.6.0+cu124.dist-info/METADATA")).read_text(encoding="utf-8")
    packages=re.findall(r"Requires-Dist: (nvidia-[\w-]+) \(==([^\)]+)\)",metadata)+[("triton","3.2.0")]


def fetch(package):
    name,version=package
    listing=json.load(urllib.request.urlopen(f"https://pypi.org/pypi/{name}/{version}/json",timeout=30))
    matches=[f for f in listing["urls"] if f["filename"].endswith(".whl") and "x86_64" in f["filename"] and "manylinux" in f["filename"] and ("cp313" in f["filename"] or "py3-none" in f["filename"])]
    if len(matches)!=1:raise ValueError((name,[f["filename"] for f in matches]))
    item=matches[0];dest=WHEELS/item["filename"]
    if dest.exists() and dest.stat().st_size==item["size"]:
        return
    temp=dest.with_suffix(".partial")
    with temp.open("wb") as f:f.truncate(item["size"])
    chunk=8*1024*1024
    def part(i):
        start=i*chunk;end=min(start+chunk,item["size"])-1
        for attempt in range(4):
            try:
                req=urllib.request.Request(item["url"],headers={"Range":f"bytes={start}-{end}"})
                with urllib.request.urlopen(req,timeout=40) as r:
                    if r.status!=206 or not r.headers.get("Content-Range","").startswith(f"bytes {start}-{end}/"):
                        raise ValueError((r.status,r.headers.get("Content-Range")))
                    data=r.read(end-start+2)
                if len(data)!=end-start+1:raise ValueError("wrong length")
                with temp.open("r+b") as f:f.seek(start);f.write(data)
                return
            except Exception:
                if attempt==3:raise
                time.sleep(1)
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(part,range((item["size"]+chunk-1)//chunk)))
    h=hashlib.sha256(temp.read_bytes()).hexdigest()
    if h!=item["digests"]["sha256"]:raise ValueError("checksum failed "+name)
    temp.replace(dest)
    print("VERIFIED",name,version,item["size"],h,flush=True)


if __name__=="__main__":
    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
        list(pool.map(fetch,packages))
