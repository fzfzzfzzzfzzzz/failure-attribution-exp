"""Stage a frozen input bundle, run named commands idempotently, and retrieve completed jobs over SSH."""
import argparse
import base64
import io
import json
from pathlib import Path
import shlex
import subprocess
import tarfile
import time

SSH = ["-o", "BatchMode=yes", "-o", "ConnectTimeout=10", "-o", "ServerAliveInterval=10",
       "-o", "ServerAliveCountMax=3"]


def ssh(host, cmd, payload=None, tries=10):
    for i in range(tries):
        proc = subprocess.run(["ssh", *SSH, host, cmd], input=payload, capture_output=True)
        if proc.returncode == 0:
            return proc.stdout
        if proc.returncode != 255:
            raise RuntimeError(proc.stderr.decode(errors="replace") + proc.stdout[:500].decode(errors="replace"))
        print(host, proc.stderr.decode(errors="replace").strip(), flush=True)
        time.sleep(min(3*(i+1), 25))
    raise ConnectionError(host)


def pack(files):
    data = io.BytesIO()
    with tarfile.open(fileobj=data, mode="w:gz") as t:
        for f in files:
            t.add(f, arcname=f)
    return data.getvalue()


def main(a):
    conf = json.loads(a.config.read_text(encoding="utf-8"))
    s = conf[a.host]
    root = shlex.quote(s["root"])
    if a.action == "stage":
        ssh(a.host, f"mkdir -p {root}/jobs && cd {root} && tar xzf -", pack(s["files"]))
    elif a.action == "start":
        for name, script in s["lanes"].items():
            source = base64.b64encode(script.encode()).decode()
            job = f"jobs/{name}.sh"
            cmd = (f"cd {root} && echo {source} | base64 -d > {job} && "
                   f"(nohup flock -n jobs/{name}.lock bash {job} >>jobs/{name}.lane.log 2>&1 </dev/null &)")
            ssh(a.host, cmd)
    else:
        cmd = f"cd {root} && find jobs -mindepth 2 -maxdepth 2 -name complete.json -printf '%h\\n'"
        jobs = ssh(a.host, cmd).decode().splitlines()
        a.out.mkdir(parents=True, exist_ok=True)
        for job in jobs:
            name = Path(job).name
            if a.job and name not in a.job:
                continue
            dest = a.out / name
            if (dest / "complete.json").exists():
                continue
            buf = ssh(a.host, f"cd {root}/{shlex.quote(job)} && tar czf - complete.json config.json predictions.jsonl smoke.json")
            with tarfile.open(fileobj=io.BytesIO(buf), mode="r:gz") as t:
                content = {n: t.extractfile(n).read() for n in ("complete.json","config.json","predictions.jsonl","smoke.json")}
            import hashlib
            rows = content["predictions.jsonl"]
            done = json.loads(content["complete.json"])
            if hashlib.sha256(rows).hexdigest() != done["sha256"] or len(rows.splitlines()) != done["rows"]:
                raise ValueError(f"Corrupt completed run {name}")
            dest.mkdir(exist_ok=True)
            for n in ("config.json", "predictions.jsonl", "smoke.json", "complete.json"):
                (dest/n).write_bytes(content[n])
            print("Verified", a.host, name, done["rows"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=["stage","start","collect"])
    p.add_argument("config", type=Path)
    p.add_argument("host")
    p.add_argument("--job",action="append",help="Collect only this completed run; may be repeated.")
    p.add_argument("--out", type=Path, default=Path("results/system_one_math_20261203/new"))
    main(p.parse_args())
