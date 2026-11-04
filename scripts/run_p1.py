"""Sequential actual P1: non-test smoke -> dev prompts -> frozen locked reads.

Requires the instrumented native service to be running. This process scores
offline; each inference phase is a separately guarded child with public inputs.
"""
import collections
import json
from pathlib import Path
import subprocess
import sys
import time
import yaml

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"src"))
from fa_exp.io import read_json,read_jsonl,write_json


def cli(*args):
    print("RUN",*args,flush=True)
    subprocess.run([sys.executable,"-m","fa_exp.cli",*args],cwd=ROOT,check=True)


def validate_actual(directory,n):
    rows=list(read_jsonl(ROOT/directory/"predictions.jsonl"))
    if len(rows)!=n or len({r["trace_id"] for r in rows})!=n:
        raise RuntimeError("missing or duplicate actual prediction records")
    if not all(r["valid_output"] for r in rows):
        raise RuntimeError("dev validation failed: fix actual invalid/OOM/timeout rows before test")
    return rows


def main():
    started=time.perf_counter()
    cli("validate-data","--config","configs/data.yaml")
    subprocess.run([sys.executable,"-m","pytest","-q"],cwd=ROOT,check=True)
    subprocess.run([sys.executable,"scripts/validate_native_contract.py"],cwd=ROOT,check=True)
    cfgs={"v1":"configs/p1_kev_zeroshot.yaml","v2":"configs/p1_dev_v2.yaml","v3":"configs/p1_dev_v3.yaml"}
    smoke=Path("results/p1_dev_v1_n20")
    cli("run","--config",cfgs["v1"],"--split","dev","--limit","20","--resume")
    validate_actual(smoke,20)
    cli("report","--results",str(smoke))
    comparison=[]
    traces={t["trace_id"]:t for t in read_jsonl(ROOT/"data/processed/traces.jsonl")}
    for version,config in cfgs.items():
        directory=Path(f"results/p1_dev_{version}_n100")
        cli("run","--config",config,"--split","dev","--limit","100","--resume")
        rows=validate_actual(directory,100)
        cli("report","--results",str(directory))
        positions=collections.Counter()
        for row in rows:
            candidates=[s["step_id"] for s in traces[row["trace_id"]]["steps"] if s["candidate"] and s["agent_id"]]
            if row["pred_step_id"]==candidates[0]:positions["first"]+=1
            if row["pred_step_id"]==candidates[-1]:positions["last"]+=1
        metrics=read_json(ROOT/directory/"metrics.json")
        comparison.append(dict(version=version,config=config,directory=str(directory),
                               joint=metrics["overall"]["joint_accuracy"],position_counts=dict(positions)))
    write_json(ROOT/"results/p1_dev_prompt_comparison.json",comparison)
    winner=sorted(comparison,key=lambda r:(-r["joint"],r["version"]))[0]
    if max(winner["position_counts"].values(),default=0)>=95:
        raise RuntimeError("selected dev model predicts an endpoint >=95/100; inspect position bias before opening locked test")
    cli("freeze-prompt","--config",winner["config"],"--smoke-results",str(smoke),"--dev-results",*(r["directory"] for r in comparison))
    version=winner["version"]
    for order in [None,42,43]:
        args=["run","--config",winner["config"],"--split","ww_locked","--resume"]
        suffix=""
        if order is not None:args += ["--order-seed",str(order)];suffix=f"_order{order}"
        cli(*args)
        cli("report","--results",f"results/p1_ww_locked_{version}{suffix}")
    write_json(ROOT/"results/p1_pipeline_status.json",dict(status="completed",primary_version=version,
        elapsed_seconds=time.perf_counter()-started,smoke_n=20,dev_per_prompt=100,locked_per_order=184,
        candidate_order_seeds=[None,42,43],fine_tuning_executed=False))


if __name__=="__main__":
    try:main()
    except Exception as e:
        write_json(ROOT/"results/p1_pipeline_status.json",dict(status="stopped_with_error",error=f"{type(e).__name__}: {e}",fine_tuning_executed=False))
        raise
