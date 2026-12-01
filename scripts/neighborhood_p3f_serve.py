"""Serve the formal P3 model on a chosen loopback port, in the existing mount sandbox."""
import argparse
import os
from pathlib import Path
import runpy
import sys


def run_model():
    # The frozen adapter, model configuration and checkpoint hashes remain the
    # same across replicas. Only native Kev's final HTTP bind port varies.
    parse_args = argparse.ArgumentParser.parse_args

    def parse_native_port(parser, *args, **kwargs):
        parsed = parse_args(parser, *args, **kwargs)
        if sys.argv[0] == "kev.serve":
            parsed.port = int(os.environ["NEIGHBORHOOD_PORT"])
        return parsed

    argparse.ArgumentParser.parse_args = parse_native_port
    runpy.run_path(str(Path(__file__).with_name("p3f_serve.py")), run_name="__main__")


def start(card, port, output, native_landlock):
    import fcntl
    import signal
    import socket
    import subprocess
    import time
    from p3f_common import ROOT
    from p3f_run import foreign_gpu_pids, utc
    from fa_exp.io import sha256_file, write_json
    from fa_exp.models.kev import KevSystemOne
    import run_p2

    output.mkdir(parents=True, exist_ok=False)
    public = output / "service_plan.json"
    write_json(public, {"tag": "lr2e-5_s42", "port": port, "gpu": card, "native_landlock": native_landlock})

    def interrupt(signum, frame):
        raise SystemExit(f"Terminated by signal {signum}")

    def serve(plan, directory, sha):
        for sig in (signal.SIGHUP, signal.SIGTERM, signal.SIGINT):
            signal.signal(sig, interrupt)
        status = dict(start=utc(), gpu=card, port=port, launcher_sha256=sha256_file(Path(__file__)))
        try:
            with (ROOT / f".cache/p2_gpu{card}.lock").open("a") as lock:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                for probe in range(2):
                    rows = run_p2.gpu_rows()
                    _, uuid, free, util = next(row for row in rows if int(row[0]) == card)
                    mode = subprocess.check_output(["nvidia-smi", "-i", uuid, "--query-gpu=compute_mode",
                                                    "--format=csv,noheader"], text=True).strip()
                    if mode == "Prohibited" or foreign_gpu_pids(uuid) or int(free) < 21000 or int(util) > 5:
                        raise RuntimeError(f"GPU {card} unavailable")
                    if probe == 0:
                        time.sleep(2)
                with socket.socket() as check:
                    check.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
                    check.bind(("127.0.0.1", port))
                status["gpu_uuid"] = uuid
                write_json(output / "gpu_before.json", {"utc": utc(), "gpus": rows})
                env = dict(os.environ, CUDA_VISIBLE_DEVICES=uuid, OMP_NUM_THREADS="8",
                           PYTHONUNBUFFERED="1", NEIGHBORHOOD_PORT=str(port))
                with (output / "server.log").open("x") as log:
                    service = run_p2.spawn([sys.executable, str(Path(__file__).resolve()), "--tag",
                                            "lr2e-5_s42", "--split", "dev"], env=env, stdout=log, stderr=subprocess.STDOUT)
                    client = KevSystemOne(f"http://127.0.0.1:{port}", timeout=90)
                    deadline = time.monotonic() + 400
                    while service.poll() is None and time.monotonic() < deadline:
                        if foreign_gpu_pids(uuid):
                            raise RuntimeError("Another job started on the selected GPU")
                        try:
                            meta = client.metadata()
                            break
                        except OSError:
                            time.sleep(2)
                    else:
                        raise RuntimeError("Service did not start")
                    warm = client.predict(dict(model="kev-4b", state="The user requested three items. The answer had two.",
                                               questions={"step": {"type": "choice", "instructions": "Select the failing step.",
                                                                   "criteria": {"s1": "User request", "s2": "Final answer"}}}))
                    write_json(output / "identity.json", warm["provenance"])
                    write_json(output / "ready.json", {"utc": utc(), "service": meta, "warmup": warm})
                    while not (output / "STOP").exists():
                        if service.poll() is not None or foreign_gpu_pids(uuid):
                            raise RuntimeError("Model exited or selected GPU acquired another job")
                        time.sleep(3)
                    status["status"] = "closed_on_request"
        except BaseException as exc:
            status.update(status="stopped", error=repr(exc))
            raise
        finally:
            run_p2.terminate_own_children()
            status.update(end=utc(), own_live_children=[child.pid for child in run_p2.children if child.poll() is None])
            write_json(output / "status.json", status)
            write_json(output / "gpu_after.json", {"utc": utc(), "gpus": run_p2.gpu_rows()})

    if native_landlock:
        # The formal service itself requires a kernel read allowlist on these
        # hosts; it raises before loading weights when Landlock is unavailable.
        serve(public, output, sha256_file(public))
    else:
        import paper_mount_run
        import p5_fixed_requests_wholehost as fixed
        fixed.supervise = serve
        paper_mount_run.supervisor(public, output, sha256_file(public))


if __name__ == "__main__":
    if sys.argv[1] == "--tag":
        run_model()
    else:
        parser = argparse.ArgumentParser(description=__doc__)
        parser.add_argument("--gpu", type=int, required=True)
        parser.add_argument("--port", type=int, required=True)
        parser.add_argument("--output", type=Path, required=True)
        parser.add_argument("--native-landlock", action="store_true")
        args = parser.parse_args()
        start(args.gpu, args.port, args.output.resolve(), args.native_landlock)
