"""Replay the public duel selector with only question scores and the historical weights readable."""
import argparse
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import runpy
import shutil
import subprocess
import sys
import tempfile

from kev4b_invariance_replication_score import save, sha
from kev4b_signal_design import read


ROOT = Path(__file__).resolve().parents[1]
STUDY = ROOT / "results/kev4b_duel_replication_20261202"
MODEL = ROOT / "results/kev4b_complement_20261202/model/fitted.json"
CLI = ROOT / "scripts/kev4b_duel_replication_score.py"


def execute(public):
    accesses = set()
    def guard(event, args):
        if event != "open" or not isinstance(args[0], (str, bytes)):
            return
        p = Path(args[0].decode() if isinstance(args[0], bytes) else args[0]).resolve()
        if (ROOT / "results") in p.parents or p.name.endswith("_labels.jsonl"):
            if p != MODEL:
                raise PermissionError(f"Unexpected read during answer selection: {p}")
            accesses.add(p.name)
    sys.addaudithook(guard)
    sys.argv = [str(CLI), "select", "--input", str(public)]
    buffer = io.StringIO()
    with redirect_stdout(buffer):
        runpy.run_path(str(CLI), run_name="__main__")
    assert accesses == {MODEL.name}
    sys.stdout.write(buffer.getvalue())


def check():
    results = {}
    with tempfile.TemporaryDirectory() as folder:
        temp = Path(folder)
        for part in ("natural", "matched"):
            original = STUDY / f"{part}_bundles.jsonl"
            public = temp / "scores.jsonl"
            shutil.copyfile(original, public)
            proc = subprocess.run([sys.executable, str(Path(__file__).resolve()), "--input", str(public)],
                                  capture_output=True, cwd=temp, check=True, text=True, encoding="utf-8")
            got = [json.loads(line) for line in proc.stdout.splitlines()]
            expected = read(STUDY / f"scoring/{part}_blind.jsonl")
            assert len(got) == len(expected)
            for observed, ref in zip(got, expected, strict=True):
                assert observed["qid"] == ref["qid"]
                assert observed["choice"] == ref["choices"]["transfer_wins_B"]
                assert observed["probabilities"] == dict(zip(ref["pool"], ref["probs"]["transfer_wins_B"], strict=True))
            results[part] = {"rows": len(got), "exactly_equal_choices_and_probabilities": len(got),
                             "bundle": sha(original)}
    save(STUDY / "scoring/cli_validation.json", {
        "populations": results, "model_sha256": sha(MODEL), "selector_sha256": sha(CLI),
        "guard": "CLI executed from a temporary working directory with copied unlabeled scores. Python audit hook allows only the old fitted model to open under the results tree and rejects any label file. Predictions and complete five-way probability vectors compared outside the guarded subprocess."})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path)
    args = parser.parse_args()
    if args.input:
        execute(args.input)
    else:
        check()
