"""Generate gold-free CLI fixtures, invoke the native executable, and check both probability vectors."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys


STUDY = "kev4b_invariance_replication_20261202"
RULES = {"neutral":["word1","word2","word3","format1","format2"],
         "structured":["original","table","relation","inverse"]}


def single(path):
    with path.open(encoding="utf-8-sig") as f:
        return json.loads(next(f))


def store(path, row):
    payload=(json.dumps(row,ensure_ascii=False,separators=(",",":"),allow_nan=False)+"\n").encode()
    if path.exists() and path.read_bytes()!=payload:
        raise RuntimeError(f"Refusing to change sealed file: {path.name}")
    path.write_bytes(payload)


def prepare(study):
    demo=study/"native_cli_smoke"
    demo.mkdir(exist_ok=True)
    row=single(study/"matched_inputs.jsonl")
    assert row["question_id"]=="answer" and row["instruction"]=="Choose the correct answer to the question from the available choices."
    source={k:row[k] for k in ("qid","evidence","candidates")}
    annotation=single(study/"matched_annotations.jsonl")
    assert row["dataset"]==annotation["dataset"] and row["qid"]==annotation["qid"]
    store(demo/"neutral_input.jsonl",source)
    store(demo/"structured_input.jsonl",source|{"annotations":{k:annotation[k] for k in ("table","relation","inverse")}})


def execute(root):
    import time
    from datetime import datetime, timezone
    study=root/"results"/STUDY
    if not (study/"matched_gpu_release.json").exists():
        raise RuntimeError("Wait until matched data collection is released")
    demo=study/"native_cli_smoke"
    software=study/"code/native_cli"
    archive=root/"results/kev4b_probability_20261202/code"
    sys.path.insert(0,str(archive))
    from kev4b_signal_collect import gpu_row
    env=dict(os.environ,PYTHONPATH=str(archive)+os.pathsep+str(software))
    observations=[]
    for rule in RULES:
        chosen=None
        for _ in range(25):
            for g in (1,2,3,4):
                try:
                    pre=gpu_row(g)
                    chosen=g
                    break
                except RuntimeError:
                    continue
            if chosen is not None:
                break
            time.sleep(3)
        if chosen is None:
            raise RuntimeError("No idle GPU found for CLI call")
        output=demo/f"{rule}_output.jsonl"
        started=datetime.now(timezone.utc).isoformat()
        if output.is_file():
            raise RuntimeError(f"CLI output already exists for {rule}")
        subprocess.run([sys.executable,software/"kev4b_select_invariant.py","--input",demo/f"{rule}_input.jsonl",
                        "--output",output,"--rule",rule,"--gpu",str(chosen),"--root",root],env=env,cwd=root,check=True)
        observations.append({"rule":rule,"menus":len(RULES[rule]),"gpu":chosen,"preflight":pre,
                             "start_utc":started,"end_utc":datetime.now(timezone.utc).isoformat()})
    gpus=[]
    for g in sorted({r["gpu"] for r in observations}):
        raw=subprocess.check_output(["nvidia-smi","-i",str(g),"--query-gpu=uuid,memory.used,utilization.gpu",
                                     "--format=csv,noheader,nounits"],text=True)
        uuid,used,util=(v.strip() for v in raw.split(","))
        live=subprocess.check_output(["nvidia-smi","--query-compute-apps=gpu_uuid,pid","--format=csv,noheader,nounits"],text=True)
        pids=[int(r.split(",")[1]) for r in live.splitlines() if r.split(",")[0].strip()==uuid]
        gpus.append({"index":g,"uuid":uuid,"memory_used_mib":int(used),"utilization_percent":int(util),"compute_pids":pids})
    store(demo/"gpu_audit.json",{"timestamp_utc":datetime.now(timezone.utc).isoformat(),"alias":"lab158",
          "cli_sha256":hashlib.sha256((software/"kev4b_select_invariant.py").read_bytes()).hexdigest(),
          "runs":observations,"released_gpus":gpus,"observed_native_queries":sum(x["menus"] for x in observations)})


def verify(study):
    demo=study/"native_cli_smoke"
    bundle=single(study/"matched_bundles.jsonl")
    row=single(study/"matched_inputs.jsonl")
    assert row["qid"]==bundle["qid"] and row["dataset"]==bundle["dataset"]
    menu={x["id"]:x["text"] for x in row["candidates"]}
    keys=list("ABCDE")
    assert bundle["pool"]==list(menu)==keys
    audit=single(demo/"gpu_audit.json")
    assert audit["observed_native_queries"]==9 and len(audit["runs"])==2
    assert audit["cli_sha256"]==hashlib.sha256((Path(__file__).with_name("kev4b_select_invariant.py")).read_bytes()).hexdigest()
    views=bundle["views"]|bundle["extra_views"]
    result={}
    for rule, names in RULES.items():
        response=single(demo/f"{rule}_output.jsonl")
        assert response["qid"]==row["qid"] and list(response["mean_probability"])==keys
        vectors=[]
        expected_choices={}
        for name in names:
            z=views[name]["logits"]
            largest=max(z)
            exps=[math.exp(x-largest) for x in z]
            vectors.append([e/sum(exps) for e in exps])
            expected_choices[name]=keys[z.index(largest)]
        expected=[sum(col)/len(vectors) for col in zip(*vectors)]
        actual=[response["mean_probability"][k] for k in keys]
        max_error=max(abs(a-b) for a,b in zip(actual,expected))
        expected_choice=keys[expected.index(max(expected))]
        assert response["view_choices"]==expected_choices and response["choice"]==expected_choice
        assert max_error<1e-7 and response["answer_text"]==menu[expected_choice] and abs(sum(actual)-1)<1e-7
        result[rule]=dict(n_views=len(names),choice=expected_choice,max_absolute_probability_error=max_error,
                          independent_mean=expected)
    store(demo/"validation.json",{"qid":row["qid"],"gold_read":False,"atol":1e-7,"official_cli_sha256":audit["cli_sha256"],
                                  "computation":"Independent Python math.exp softmax of saved per-view native logits.",
                                  "rules":result})
    print(result,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=("prepare","execute","verify"))
    p.add_argument("--root",type=Path,default=Path(__file__).resolve().parents[1])
    a=p.parse_args()
    root=a.root.resolve()
    if a.action=="execute":
        execute(root)
    else:
        {"prepare":prepare,"verify":verify}[a.action](root/"results"/STUDY)
