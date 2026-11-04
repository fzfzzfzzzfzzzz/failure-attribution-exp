"""Bounded native model startup and one synthetic request; no benchmark labels."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import time
import urllib.request
import socket

ROOT=Path(__file__).resolve().parents[1]
ap=argparse.ArgumentParser();ap.add_argument("--device",choices=["cuda","cpu"],required=True)
ap.add_argument("--timeout",type=int,default=300);ap.add_argument("--keep",action="store_true")
a=ap.parse_args()
port=8009
opener=urllib.request.build_opener(urllib.request.ProxyHandler({}))
with socket.socket() as check:
    check.bind(("127.0.0.1",port))  # fail if an existing service owns this port
log_path=ROOT/f"results/environment/native_{a.device}_startup.log"
started=time.perf_counter()
record=dict(device=a.device,status="starting",model_requests=0,benchmark_requests=0,
            timeout_seconds=a.timeout,command=[sys.executable,"scripts/serve_kev.py","--device",a.device,"--port",str(port)])
with log_path.open("w",encoding="utf-8") as log:
    proc=subprocess.Popen([sys.executable,str(ROOT/"scripts/serve_kev.py"),"--device",a.device,"--port",str(port)],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,
                          creationflags=subprocess.CREATE_NO_WINDOW if sys.platform=="win32" else 0)
    record["server_pid"]=proc.pid
    try:
        ready=False
        while time.perf_counter()-started<a.timeout:
            if proc.poll() is not None:
                record.update(status="startup_failed",exit_code=proc.returncode)
                break
            try:
                with opener.open(f"http://127.0.0.1:{port}/v1/models",timeout=1) as r:
                    metadata=json.load(r)
                ready=True;record.update(status="ready",metadata=metadata);break
            except Exception:
                time.sleep(1)
        if ready:
            request=dict(model="kev-4b",state="Task: copy 2 exactly. Step s0001 Planner tells Worker to copy 2. Step s0002 Worker outputs 3. The task failed.",
                questions={"decisive_step":dict(type="choice",instructions="Which step is the earliest decisive error?",criteria={"s0001":"Planner tells Worker to copy 2", "s0002":"Worker outputs 3"})})
            t=time.perf_counter()
            req=urllib.request.Request(f"http://127.0.0.1:{port}/v1/systemone",data=json.dumps(request).encode(),headers={"Content-Type":"application/json"})
            record["model_requests"]=1
            try:
                with opener.open(req,timeout=180) as r:body=json.load(r)
                record.update(status="synthetic_request_succeeded",response=body,request_wall_ms=(time.perf_counter()-t)*1000)
            except Exception as e:record.update(status="synthetic_request_failed",error=repr(e),request_wall_ms=(time.perf_counter()-t)*1000)
        elif proc.poll() is None:
            record["status"]="startup_timeout"
    finally:
        if not (a.keep and record["status"]=="synthetic_request_succeeded"):
            if proc.poll() is None:
                proc.terminate()
                try:proc.wait(timeout=15)
                except subprocess.TimeoutExpired:proc.kill();proc.wait()
        record["elapsed_ms"]=(time.perf_counter()-started)*1000
(ROOT/f"results/environment/native_{a.device}_probe.json").write_text(json.dumps(record,indent=2),encoding="utf-8")
print(json.dumps(record,indent=2),flush=True)
raise SystemExit(0 if record["status"]=="synthetic_request_succeeded" else 1)
