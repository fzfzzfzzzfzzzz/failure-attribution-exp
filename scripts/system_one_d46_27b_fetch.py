"""Resume parallel HTTP ranges for the pinned public 27B release; verify HF hashes before use."""
import concurrent.futures
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time


REPO = "jaredpalmer/kev-27b"
REVISION = "01b81998019be550f0ae858727df49bac9511195"
URL = "https://huggingface.co/" + REPO + "/resolve/" + REVISION + "/"
MIRROR = URL.replace("huggingface.co", "hf-mirror.com")
BLOCK = 2 * 1024**2


def fetch(chunk):
    name, start, count, total, destination = chunk
    part = destination / (name + "." + str(start))
    if part.exists() and part.stat().st_size == count:
        return
    for attempt in range(12):
        query = "?download=true&range_start={}&attempt={}".format(start, attempt)
        out = str(part) + ".tmp"
        origin = (URL, MIRROR)[(start // count + attempt) % 2]
        result = subprocess.run(["curl", "-fsSL", "--connect-timeout", "12", "--max-time", "150",
                                "--range", "{}-{}".format(start, start + count - 1),
                                "-o", out, "-w", "%{http_code}", origin + name + query], stdout=subprocess.PIPE)
        if (result.returncode == 0 and os.stat(out).st_size == count and
                (result.stdout == b"206" or (count == total and result.stdout == b"200"))):
            os.replace(out, str(part))
            return
        time.sleep(min(attempt + 1, 5))
    raise RuntimeError("Unsuccessful range {}:{}".format(name, start))


def main(root, workers):
    parts = root / "parts"
    parts.mkdir(parents=True, exist_ok=True)
    manifest = root / "release.json"
    if not manifest.exists():
        raw = subprocess.check_output(["curl", "-fsSL", "--retry", "4",
                         "https://huggingface.co/api/models/" + REPO + "/revision/" + REVISION + "?blobs=true"])
        manifest.write_bytes(raw)
    meta = json.loads(manifest.read_bytes().decode())
    if meta["sha"] != REVISION:
        raise ValueError("Unexpected release")
    for file in sorted(meta["siblings"], key=lambda f: (f["size"] > BLOCK, f["rfilename"])):
        name, size = file["rfilename"], file["size"]
        if name not in {"head.pt", "adapter_model.safetensors", "adapter_config.json"}:
            continue  # The native checkpoint loader takes its tokenizer from the base.
        if Path(name).name != name:
            raise ValueError(name)
        final = root / name
        if final.exists():
            continue  # only renamed here after verification
        width = BLOCK if size > 128*1024**2 else 512*1024
        jobs = [(name, i, min(width, size-i), size, parts) for i in range(0,size,width)]
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
            for index, _ in enumerate(pool.map(fetch, jobs), 1):
                if index % 32 == 0:
                    print(name, index, "/", len(jobs), flush=True)
        digest = hashlib.sha256() if "lfs" in file else hashlib.sha1()
        if "lfs" not in file:
            digest.update(("blob " + str(size) + "\0").encode())
        tmp = root / (name + ".assembling")
        with tmp.open("wb") as out:
            for _, start, _, _, _ in jobs:
                piece = (parts / (name + "." + str(start))).read_bytes()
                digest.update(piece)
                out.write(piece)
        wanted = file["lfs"]["sha256"] if "lfs" in file else file["blobId"]
        if digest.hexdigest() != wanted:
            raise ValueError("Unexpected hash " + name)
        tmp.replace(final)
        for _, start, _, _, _ in jobs:
            (parts / (name + "." + str(start))).unlink()
        print("verified", name, flush=True)


if __name__ == "__main__":
    main(Path(sys.argv[1]), int(sys.argv[2]))
