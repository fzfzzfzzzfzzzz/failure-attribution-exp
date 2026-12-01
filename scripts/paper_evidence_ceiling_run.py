"""Run a frozen public-request plan on one idle GPU with the existing Kev mount isolation."""
import argparse
import fcntl
import os
import signal
import socket
import subprocess
import sys
import time
from pathlib import Path

from p3f_common import ROOT, frozen
from p3f_run import foreign_gpu_pids, utc
from fa_exp.io import read_json, sha256_file, write_json
from fa_exp.models.kev import KevSystemOne
import paper_mount_run
import p5_fixed_requests_wholehost as fixed
import run_p2


def run_on_card(plan_path, output, expected_sha, card):
    plan = read_json(plan_path)
    fixed.validate(plan)
    if sha256_file(plan_path) != expected_sha or plan["tag"] != "lr2e-5_s42":
        raise ValueError("Mismatch in plan digest or checkpoint")
    port = frozen()["config"]["service_port"]
    output.mkdir(parents=True, exist_ok=False)
    status = dict(status="stopped_with_error", gpu=card, plan_sha256=expected_sha,
                  split=plan["split"], runner_sha256=sha256_file(Path(__file__)))
    env = dict(os.environ, OMP_NUM_THREADS="8", PYTHONUNBUFFERED="1")

    def interrupt(signum, frame):
        raise SystemExit(f"Received signal {signum}")

    for sig in (signal.SIGTERM, signal.SIGHUP, signal.SIGINT, signal.SIGALRM):
        signal.signal(sig, interrupt)
    signal.alarm(5400)
    try:
        with (ROOT / f".cache/p2_gpu{card}.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            for attempt in range(2):
                rows = run_p2.gpu_rows()
                _, uuid, free, util = next(row for row in rows if int(row[0]) == card)
                mode = subprocess.check_output(["nvidia-smi", "-i", uuid, "--query-gpu=compute_mode",
                                                "--format=csv,noheader"], text=True).strip()
                if mode == "Prohibited":
                    raise RuntimeError(f"GPU {card} prohibits compute")
                if foreign_gpu_pids(uuid) or int(free) < 21000 or int(util) > 5:
                    raise RuntimeError(f"GPU {card} already in use")
                if attempt == 0:
                    time.sleep(2)
            status["gpu_uuid"] = uuid
            env["CUDA_VISIBLE_DEVICES"] = uuid
            status["start_utc"] = utc()
            write_json(output / "gpu_before.json", dict(utc=utc(), gpus=rows, selected=card))
            with socket.socket() as check:
                check.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
                check.bind(("127.0.0.1", port))
            with (output / "server.log").open("x") as server_log, (output / "worker.log").open("x") as worker_log:
                try:
                    service = run_p2.spawn([sys.executable, "scripts/p3f_serve.py", "--tag", plan["tag"],
                                            "--split", "dev"], env=env.copy(), stdout=server_log, stderr=subprocess.STDOUT)
                    deadline = time.monotonic() + 400
                    client = KevSystemOne(f"http://127.0.0.1:{port}", timeout=5)
                    while service.poll() is None and time.monotonic() < deadline:
                        if foreign_gpu_pids(uuid):
                            raise RuntimeError(f"Another job needs GPU {card}")
                        try:
                            client.metadata()
                            break
                        except OSError:
                            time.sleep(2)
                    else:
                        raise RuntimeError("Kev startup failed, see server.log")
                    worker = run_p2.spawn([sys.executable, str(Path(fixed.__file__).resolve()), "worker",
                                           "--plan", str(plan_path), "--output", str(output), "--port", str(port)],
                                          env=env.copy(), stdout=worker_log, stderr=subprocess.STDOUT)
                    while worker.poll() is None:
                        if foreign_gpu_pids(uuid) or service.poll() is not None:
                            raise RuntimeError("Selected GPU contested or Kev exited")
                        time.sleep(1)
                    if worker.returncode:
                        raise RuntimeError("Request worker failed, see worker.log")
                finally:
                    run_p2.terminate_own_children()
        predictions = output / "predictions.jsonl"
        with predictions.open(encoding="utf-8") as stream:
            count = sum(1 for line in stream)
        if count != len(plan["cases"]):
            raise ValueError("Request count mismatch")
        status.update(status="completed_model_calls", cases=count, prediction_sha256=sha256_file(predictions))
    except BaseException as exc:
        status["error"] = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        signal.alarm(0)
        status.update(utc=utc(), own_live_children=[child.pid for child in run_p2.children if child.poll() is None])
        write_json(output / "status.json", status)
        write_json(output / "gpu_after.json", dict(utc=utc(), gpus=run_p2.gpu_rows(),
                                                   own_live_children=status["own_live_children"]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("plan", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("sha")
    parser.add_argument("--gpu", type=int, required=True)
    args = parser.parse_args()
    # The existing wrapper installs bubblewrap on *both* spawn calls before
    # invoking its supervisor. Supply the per-card scheduler at this boundary.
    fixed.supervise = lambda plan, output, sha: run_on_card(plan, output, sha, args.gpu)
    paper_mount_run.supervisor(args.plan.resolve(), args.output.resolve(), args.sha)
