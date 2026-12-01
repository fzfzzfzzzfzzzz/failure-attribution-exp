"""Supervise the bounded two-arm Kev pilot on an otherwise idle lab GPU."""

import argparse
import fcntl
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import time

from p3f_common import ROOT, frozen
from fa_exp.io import read_json, sha256_file, write_json
from fa_exp.models.kev import KevSystemOne
from p3f_run import foreign_gpu_pids, utc
from p5_edge_pilot import source_hashes
from run_p2 import children, gpu_rows, spawn, terminate_own_children


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--plan-sha256", required=True)
    args = parser.parse_args()
    bundle, output = args.bundle.resolve(), args.output.resolve()
    plan_path = bundle / "plan.json"
    if sha256_file(plan_path) != args.plan_sha256:
        raise ValueError("public plan transfer checksum differs")
    plan = read_json(plan_path)
    if plan["source"] != source_hashes():
        raise ValueError("pilot source transfer checksum differs")
    if plan["split"] != "dev" and not plan["heldout_allowed"]:
        raise ValueError("development gate did not allow held-out execution")
    port = frozen()["config"]["service_port"]
    output.mkdir(parents=True, exist_ok=False)

    def stop(signum, _frame):
        raise SystemExit(f"supervisor received signal {signum}")

    for sig in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP, signal.SIGALRM):
        signal.signal(sig, stop)
    signal.alarm(7200 if plan["split"] != "dev" else 1800)
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": "0", "OMP_NUM_THREADS": "8", "PYTHONUNBUFFERED": "1"}
    device = next(row for row in gpu_rows() if row[0] == "0")
    python = sys.executable
    status = dict(status="stopped_with_error", plan_sha256=args.plan_sha256, split=plan["split"], completed_arms=[])

    def check_ownership():
        if foreign_gpu_pids(device[1]):
            raise RuntimeError("another GPU0 job is present; release only the experiment processes")

    def check_idle():
        stable = 0
        deadline = time.monotonic() + 40
        while time.monotonic() < deadline:
            check_ownership()
            row = next(r for r in gpu_rows() if r[1] == device[1])
            stable = stable + 1 if int(row[2]) >= 21000 and int(row[3]) <= 5 else 0
            if stable >= 2:
                break
            time.sleep(3)
        else:
            raise RuntimeError("GPU0 did not reach two idle samples")
        with socket.socket() as check:
            check.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            check.bind(("127.0.0.1", port))

    try:
        with (ROOT / ".cache/p2_gpu0.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            write_json(output / "gpu_before.json", dict(utc=utc(), gpus=gpu_rows()))
            try:
                for arm, tag in (("stock", "zs_unmerged"), ("p3", plan["tag"])):
                    status["phase"] = arm
                    write_json(output / "progress.json", dict(**{**status, "status": "running"}, utc=utc()))
                    check_idle()
                    with (output / f"{arm}_server.log").open("x") as server_log:
                        service = spawn([python, "scripts/p3f_serve.py", "--tag", tag, "--split", plan["split"]],
                                        env=env, stdout=server_log, stderr=subprocess.STDOUT)
                        client = KevSystemOne(f"http://127.0.0.1:{port}")
                        deadline = time.monotonic() + 400
                        while True:
                            check_ownership()
                            if service.poll() is not None or time.monotonic() > deadline:
                                raise RuntimeError(f"{arm} model did not start; inspect server log")
                            try:
                                client.metadata()
                                break
                            except OSError:
                                time.sleep(2)
                        with (output / f"{arm}_worker.log").open("x") as worker_log:
                            worker = spawn([python, "scripts/p5_edge_pilot.py", "worker", "--bundle", str(bundle),
                                            "--output", str(output), "--arm", arm, "--port", str(port)],
                                           env=env, stdout=worker_log, stderr=subprocess.STDOUT)
                            while worker.poll() is None:
                                check_ownership()
                                if service.poll() is not None:
                                    raise RuntimeError(f"{arm} model service exited")
                                time.sleep(2)
                            if worker.returncode != 0:
                                raise RuntimeError(f"{arm} worker failed; inspect worker log")
                        terminate_own_children()
                    status["completed_arms"].append(arm)
            finally:
                terminate_own_children()
        status.update(status="completed_model_calls", prediction_sha256={
            arm: sha256_file(output / f"{arm}_predictions.jsonl") for arm in ("stock", "p3")})
    except BaseException as exc:
        status["error"] = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        signal.alarm(0)
        status.update(utc=utc(), own_live_children=[p.pid for p in children if p.poll() is None])
        write_json(output / "status.json", status)
        write_json(output / "gpu_after.json", dict(utc=utc(), gpus=gpu_rows(),
                                                  own_live_children=status["own_live_children"]))


if __name__ == "__main__":
    main()
