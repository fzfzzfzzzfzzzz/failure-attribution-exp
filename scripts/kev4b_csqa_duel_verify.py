"""Replay label-free choices with results access blocked, then publish question-level official scoring."""
import argparse
import json
from pathlib import Path
import runpy
import shutil
import subprocess
import sys
import tempfile

from kev4b_csqa_duel_score import OUT, PARTS, STUDY, save
from kev4b_signal_design import dump, frozen, read
from kev4b_three_design import sha


SCRIPT = Path(__file__).with_name("kev4b_csqa_duel_score.py").resolve()


def run_unlabeled(path):
    def guard(event,args):
        if event=="open" and isinstance(args[0],str):
            dest=Path(args[0]).resolve()
            if STUDY.parent in dest.parents or dest.name.endswith("_labels.jsonl"):
                raise PermissionError(f"Answer selector attempted a protected read at {dest}")
    sys.addaudithook(guard)
    sys.argv=[str(SCRIPT),"select","--input",str(path)]
    runpy.run_path(str(SCRIPT),run_name="__main__")


def verify():
    parts={}
    for part in PARTS:
        assert json.loads((OUT/f"{part}_manifest.json").read_bytes())["predictions"]==sha(OUT/f"{part}_blind.jsonl")
    with tempfile.TemporaryDirectory() as tmp:
        for part in PARTS:
            bundle=STUDY/f"{part}_bundles.jsonl"
            copy=Path(tmp)/"scores.jsonl"
            shutil.copyfile(bundle,copy)
            proc=subprocess.run([sys.executable,str(Path(__file__).resolve()),"--input",str(copy)],
                                check=True,capture_output=True,cwd=tmp,encoding="utf8")
            seen=[json.loads(line) for line in proc.stdout.splitlines()]
            blind=read(OUT/f"{part}_blind.jsonl")
            public=read(STUDY/f"{part}_inputs.jsonl")
            gold={q["qid"]:q["gold"][0] for q in read(STUDY/f"{part}_labels.jsonl")}
            joined=[]
            for actual,stored,q in zip(seen,blind,public,strict=True):
                assert actual=={k:stored[k] for k in ("qid","choices","win_counts","utilities")}
                assert actual["qid"]==q["qid"]
                key=gold[q["qid"]]
                joined.append({**{k:q[k] for k in ("qid","split","source_split","evidence","candidates")},
                               "official":key,"choices":actual["choices"],"original_top_probability":stored["top_probability"],
                               "double_order_wins":actual["win_counts"],"centered_margin_utility":actual["utilities"]})
            dest=OUT/f"{part}_scored_questions.jsonl"
            frozen(dest,dump(joined))
            parts[part]={"n":len(joined),"source":sha(bundle),"scored_questions":sha(dest),"fully_reproduced":True}
    save(OUT/"cli_audit.json",{"populations":parts,"selection_code":sha(SCRIPT),
         "execution":"Selector executed in a temporary directory with copied unlabeled native scores. An audit hook rejected reads from any project's results directory or any label file. All rule selections and candidate-level win counts and continuous utilities matched the frozen output before joining human-readable questions and official labels."})


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input",type=Path)
    args=p.parse_args()
    if args.input:
        run_unlabeled(args.input)
    else:
        verify()
