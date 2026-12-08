"""Fetch pinned release files, verifying each against the publisher's blob hash."""
import argparse
import concurrent.futures
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time


def fetch(repo, revision, directory, workers, reuse, selected=()):
    directory.mkdir(parents=True, exist_ok=True)
    url = f"https://huggingface.co/api/models/{repo}/revision/{revision}?blobs=true"
    for host in ("huggingface.co","hf-mirror.com"):
        try:
            meta = json.loads(subprocess.check_output(["curl", "-fsSL", "--retry", "2","--connect-timeout","10",
                                                       "--max-time","40",url.replace("huggingface.co",host)]))
            break
        except subprocess.CalledProcessError:
            if host=="hf-mirror.com":
                raise
    if meta["sha"] != revision:
        raise ValueError("Unexpected snapshot revision")
    (directory / "release.json").write_text(json.dumps(meta, indent=2))
    for file in sorted(meta["siblings"], key=lambda f: f["size"]):
        name, size = file["rfilename"], file["size"]
        if (selected and name not in selected) or name.startswith(".") or name.endswith((".md", ".log")):
            continue
        final = directory / name
        final.parent.mkdir(parents=True, exist_ok=True)
        large = "lfs" in file
        wanted = file["lfs"]["sha256"] if large else file["blobId"]
        def digest(path):
            h = hashlib.sha256() if large else hashlib.sha1(f"blob {size}\0".encode())
            with path.open("rb") as stream:
                while chunk := stream.read(4 << 20):
                    h.update(chunk)
            return h.hexdigest()
        if final.exists() and final.stat().st_size == size and digest(final) == wanted:
            continue
        for root in reuse:
            cached = root / Path(name).name
            if cached.is_file() and cached.stat().st_size == size and digest(cached) == wanted:
                final.symlink_to(cached.resolve())
                break
        else:
            block = 4 << 20
            parts = final.parent / (final.name + ".parts")
            parts.mkdir(exist_ok=True)
            starts = list(range(0, max(size, 1), block))
            def piece(start):
                end = min(start + block, size) - 1
                p = parts / str(start)
                if p.exists() and p.stat().st_size == end - start + 1:
                    return
                for attempt in range(7):
                    host = "huggingface.co" if attempt % 3 != 2 else "hf-mirror.com"
                    src = f"https://{host}/{repo}/resolve/{revision}/{name}?download=true&start={start}&attempt={attempt}"
                    cmd = ["curl", "-fsSL", "--connect-timeout", "8", "--max-time", "95", "-o", str(p)+".tmp"]
                    if size > block:
                        cmd += ["--range", f"{start}-{end}"]
                    r = subprocess.run(cmd + [src], stderr=subprocess.DEVNULL)
                    tmp = Path(str(p)+".tmp")
                    if r.returncode == 0 and tmp.stat().st_size == end-start+1:
                        tmp.replace(p)
                        return
                    time.sleep(1 + attempt)
                raise OSError(f"Download failed: {name} range {start}-{end}")
            with concurrent.futures.ThreadPoolExecutor(workers) as pool:
                for i, _ in enumerate(pool.map(piece, starts), 1):
                    if i % 64 == 0:
                        print(name, i, "/", len(starts), flush=True)
            tmp = final.with_name(final.name + ".assembling")
            with tmp.open("wb") as stream:
                for start in starts:
                    stream.write((parts / str(start)).read_bytes())
            if digest(tmp) != wanted:
                raise ValueError(f"Content verification failed for {name}")
            os.replace(tmp, final)
            for start in starts:
                (parts / str(start)).unlink()
            parts.rmdir()
        print("verified", name, size, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("repo")
    p.add_argument("revision")
    p.add_argument("directory", type=Path)
    p.add_argument("--workers", type=int, default=12)
    p.add_argument("--reuse", type=Path, nargs="*", default=[])
    p.add_argument("--file", action="append", default=[], help="Fetch only this release-relative file. Repeat to add another.")
    a = p.parse_args()
    fetch(a.repo, a.revision, a.directory, a.workers, a.reuse, a.file)
