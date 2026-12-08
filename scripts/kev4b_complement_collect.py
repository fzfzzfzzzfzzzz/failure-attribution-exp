"""Start checked, resumable native-KEV workers on the experiment host."""
import argparse
from datetime import datetime, timezone
from importlib.metadata import version
import json
from pathlib import Path
import subprocess
import sys


def main(root, old_gpus, new_gpus):
    assert len(set(old_gpus + new_gpus)) == len(old_gpus + new_gpus)
    reference = root / "results/kev4b_probability_20261202"
    code = reference / "code"
    dest = root / "results/kev4b_complement_20261202"
    previous = json.loads((reference / "new/model.json").read_bytes())
    assert version("torch") == previous["torch"] and version("transformers") == previous["transformers"]
    sys.path.insert(0, str(code))
    from kev4b_signal_collect import gpu_row
    audit = dict(timestamp_utc=datetime.now(timezone.utc).isoformat(),
                 gpus={g: gpu_row(g) for g in old_gpus + new_gpus})
    (dest / "preflight.json").write_text(json.dumps(audit, indent=2) + "\n")
    for stage, devices in (("old", old_gpus), ("new", new_gpus)):
        target = dest / stage
        def launch(args, log):
            with (target / log).open("ab") as stream:
                child = subprocess.Popen([sys.executable, *args], cwd=root, stdin=subprocess.DEVNULL,
                                         stdout=stream, stderr=subprocess.STDOUT, start_new_session=True)
            print(stage, log, child.pid, flush=True)
        launch([code / "kev4b_probability_collection_audit.py", "encode", "--root", root, "--folder", dest,
                "--stage", stage], "encoding.log")
        for gpu in devices:
            launch([code / "kev4b_three_collect.py", "collect", "--root", root, "--out", target,
                    "--inputs", target / "inputs.jsonl", "--manifest", target / "probe_manifest.jsonl",
                    "--gpu", str(gpu)], f"worker_gpu{gpu}.log")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--old-gpus", nargs="+", type=int, required=True)
    parser.add_argument("--new-gpus", nargs="+", type=int, required=True)
    args = parser.parse_args()
    main(args.root.resolve(), args.old_gpus, args.new_gpus)
