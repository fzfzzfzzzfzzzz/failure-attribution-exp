"""Run frozen public requests with isolated Kev and owned-process cleanup."""
import argparse
import json
from pathlib import Path
import time
from p3f_common import ROOT, frozen
from fa_exp.io import read_json, write_json, sha256_file, digest
from fa_exp.models.kev import KevSystemOne
from fa_exp.security import install_audit_guard, landlock_read_allowlist, system_read_paths
from p2_common import body_hash
from p5_edge_pilot import verify_response


def validate(plan):
    if plan['p3_protocol_hash'] != digest(frozen()):
        raise ValueError('protocol differs')
    for name, expected in plan['source'].items():
        if sha256_file(ROOT/'scripts'/name) != expected:
            raise ValueError(f'source differs: {name}')


def worker(plan_path, output, port):
    plan=read_json(plan_path)
    validate(plan)
    install_audit_guard(ROOT)
    isolation=landlock_read_allowlist(system_read_paths()+[ROOT/'src', ROOT/'scripts', ROOT/'.cache/huggingface',plan_path,output],required=True)
    client=KevSystemOne(f'http://127.0.0.1:{port}',timeout=90)
    warm=client.predict(dict(model='kev-4b',state='The worker returns two items when asked for three.',questions={
        'step':dict(type='choice',instructions='Select the step causing failure.',criteria={'s1':'Request three','s2':'Return two'})}))
    verify_response(warm,plan,'p3')
    write_json(output/'warmup.json',dict(response=warm,isolation=isolation))
    with (output/'predictions.jsonl').open('x',encoding='utf8') as stream:
        for i,case in enumerate(plan['cases']):
            response,elapsed=None,0
            if case['request']:
                if body_hash(case['request'])!=case['request_sha256']:
                    raise ValueError('request changed')
                start=time.perf_counter_ns()
                response=client.predict(case['request'])
                elapsed=(time.perf_counter_ns()-start)/1e6
                verify_response(response,plan,'p3')
                if response['usage']['input_tokens']!=case['input_tokens'] or case['input_tokens']>plan['budget']:
                    raise ValueError('input budget differs')
            stream.write(json.dumps(dict(trace_id=case['trace_id'],response=response,latency_ms=elapsed))+'\n')
            stream.flush()
            print(f"{i+1}/{len(plan['cases'])} {case['trace_id']}",flush=True)


def supervise(plan_path, output, expected_sha):
    import fcntl
    import os
    import signal
    import socket
    import subprocess
    import sys
    from p3f_run import utc, foreign_gpu_pids
    from run_p2 import children, gpu_rows, spawn, terminate_own_children

    plan = read_json(plan_path)
    validate(plan)
    if sha256_file(plan_path) != expected_sha:
        raise ValueError("public plan hash differs")
    output.mkdir(parents=True, exist_ok=False)
    port = frozen()["config"]["service_port"]
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": "0", "OMP_NUM_THREADS": "8", "PYTHONUNBUFFERED": "1"}
    status = dict(status="stopped_with_error", plan_sha256=expected_sha, split=plan["split"])

    def stop(sig, _frame):
        raise SystemExit(f"supervisor received signal {sig}")

    for sig in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP, signal.SIGALRM):
        signal.signal(sig, stop)
    signal.alarm(1800 if plan["split"] == "dev" else 7200)
    try:
        with (ROOT / ".cache/p2_gpu0.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            for i in range(2):
                processes = subprocess.check_output(["nvidia-smi", "--query-compute-apps=pid",
                    "--format=csv,noheader"], text=True, timeout=10).strip()
                gpus = gpu_rows()
                if processes or not all(int(row[2]) >= 21000 and int(row[3]) <= 5 for row in gpus):
                    raise RuntimeError("host has active GPU work")
                if i == 0:
                    time.sleep(4)
            uuid = next(row[1] for row in gpus if row[0] == "0")
            with socket.socket() as check:
                check.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
                check.bind(("127.0.0.1", port))
            write_json(output / "gpu_before.json", dict(utc=utc(), gpus=gpus))
            try:
                with (output / "server.log").open("x") as server_log, (output / "worker.log").open("x") as worker_log:
                    service = spawn([sys.executable, "scripts/p3f_serve.py", "--tag", plan["tag"], "--split", "dev"],
                                    env=env, stdout=server_log, stderr=subprocess.STDOUT)
                    client = KevSystemOne(f"http://127.0.0.1:{port}")
                    deadline = time.monotonic() + 400
                    while True:
                        if foreign_gpu_pids('') or service.poll() is not None or time.monotonic() > deadline:
                            raise RuntimeError("model failed to start or host acquired foreign GPU work")
                        try:
                            client.metadata()
                            break
                        except OSError:
                            time.sleep(2)
                    child = spawn([sys.executable, str(Path(__file__).resolve()), "worker", "--plan", str(plan_path),
                                   "--output", str(output), "--port", str(port)], env=env,
                                  stdout=worker_log, stderr=subprocess.STDOUT)
                    while child.poll() is None:
                        if foreign_gpu_pids('') or service.poll() is not None:
                            raise RuntimeError("model stopped or host acquired foreign GPU work")
                        time.sleep(2)
                    if child.returncode:
                        raise RuntimeError("worker failed; see worker.log")
            finally:
                terminate_own_children()
        status.update(status="completed_model_calls", prediction_sha256=sha256_file(output / "predictions.jsonl"))
    except BaseException as exc:
        status["error"] = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        signal.alarm(0)
        status.update(utc=utc(), own_live_children=[child.pid for child in children if child.poll() is None])
        write_json(output / "status.json", status)
        write_json(output / "gpu_after.json", dict(utc=utc(), gpus=gpu_rows(), own_live_children=status["own_live_children"]))


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase',choices=('run','worker'))
    parser.add_argument('--plan',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--plan-sha256')
    parser.add_argument('--port',type=int)
    args=parser.parse_args()
    if args.phase=='run': supervise(args.plan.resolve(),args.output.resolve(),args.plan_sha256)
    else: worker(args.plan.resolve(),args.output.resolve(),args.port)
