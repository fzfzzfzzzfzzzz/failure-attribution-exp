import argparse
import json
from pathlib import Path
import subprocess
import sys
import os
import yaml
from .io import digest,read_json,read_jsonl,write_json


def as_wsl(path):
    p=Path(path).resolve()
    return "/mnt/"+p.drive[0].lower()+p.as_posix()[2:]


def main():
    ap=argparse.ArgumentParser(description="P0/P1 failure attribution; inference never receives private labels")
    sub=ap.add_subparsers(dest="command",required=True)
    for command in ("audit-data","prepare-data","validate-data"):
        p=sub.add_parser(command);p.add_argument("--config",default="configs/data.yaml")
    p=sub.add_parser("run");p.add_argument("--config",required=True);p.add_argument("--split",required=True)
    p.add_argument("--limit",type=int);p.add_argument("--resume",action="store_true");p.add_argument("--order-seed",type=int)
    p.add_argument("--dry-run",action="store_true")
    p.add_argument("--runtime",choices=["native","wsl"],default="native")
    p=sub.add_parser("report");p.add_argument("--results",required=True)
    p=sub.add_parser("freeze-prompt");p.add_argument("--config",required=True);p.add_argument("--smoke-results",required=True)
    p.add_argument("--dev-results",required=True,nargs="+")
    a=ap.parse_args();root=Path.cwd()
    if a.command in {"audit-data","prepare-data","validate-data"}:
        from .data.prepare import audit,prepare,validate
        cfg=yaml.safe_load(Path(a.config).read_text(encoding="utf-8"))
        if cfg.get("dataset_version")!="canonical-v2":raise ValueError("unsupported data version")
        fn={"audit-data":audit,"prepare-data":prepare,"validate-data":validate}[a.command]
        print(json.dumps(fn(root),ensure_ascii=False,indent=2))
    elif a.command=="run":
        config=Path(a.config).resolve()
        if sys.platform=="win32" and a.runtime=="wsl":
            args=["wsl","-d","Debian","--",as_wsl(root/".venv-kev-wsl/bin/python"),"-m","fa_exp.worker",
                  "--root",as_wsl(root),"--config",as_wsl(config)]
        else:
            args=[sys.executable,"-m","fa_exp.worker","--root",str(root),"--config",str(config)]
        args += ["--split",a.split]
        if a.limit is not None:args += ["--limit",str(a.limit)]
        if a.order_seed is not None:args += ["--order-seed",str(a.order_seed)]
        if a.resume:args += ["--resume"]
        if a.dry_run:args += ["--dry-run"]
        environment=os.environ.copy()
        code_revision=subprocess.run(["git","rev-parse","HEAD"],capture_output=True,text=True)
        if code_revision.returncode==0:
            environment["FA_EXP_GIT_COMMIT"]=code_revision.stdout.strip()
            # WSL copies only explicitly listed environment variables.
            environment["WSLENV"]=(environment.get("WSLENV","")+":FA_EXP_GIT_COMMIT").lstrip(":")
        raise SystemExit(subprocess.call(args,env=environment))
    elif a.command=="report":
        from .eval.score import report
        print(json.dumps(report(root,a.results),ensure_ascii=False,indent=2))
    elif a.command=="freeze-prompt":
        # Caller supplies only Pro-dev run directories. Test metrics are never read.
        cfg=yaml.safe_load(Path(a.config).read_text(encoding="utf-8"))
        smoke=Path(a.smoke_results)
        m=read_json(smoke/"run_manifest.json")
        assert m["identity"]["split"]=="dev" and not m["identity"]["dry_run"]
        smoke_rows=list(read_jsonl(smoke/"predictions.jsonl"))
        assert len(smoke_rows)>=20 and all(r["valid_output"] for r in smoke_rows)
        comparisons=[]
        for directory in a.dev_results:
            p=Path(directory);m=read_json(p/"run_manifest.json")
            assert m["identity"]["split"]=="dev" and not m["identity"]["dry_run"]
            metrics=read_json(p/"metrics.json")
            assert metrics["status"]=="completed" and metrics["attempted"]>=100
            comparisons.append(dict(directory=str(p),config_hash=m["identity"]["config_hash"],
                                    source_hash=m["identity"]["source_hash"],version=m["config"]["prompt_version"],joint=metrics["overall"]["joint_accuracy"],n=metrics["attempted"]))
        assert {r["version"] for r in comparisons}>={"v1","v2","v3"},"all three preregistered dev prompts required"
        assert len({r["source_hash"] for r in comparisons})==1,"source changed across dev prompts"
        winner=sorted(comparisons,key=lambda r:(-r["joint"],r["version"]))[0]
        assert winner["config_hash"]==digest(cfg),"config must match best dev joint, ties use v1/v2/v3 order"
        record=dict(config_hash=digest(cfg),source_hash=winner["source_hash"],dev_smoke_valid=len(smoke_rows),dev_comparison_n=winner["n"],comparisons=comparisons)
        dest=root/"data/splits/p1_prompt_freeze.json"
        if dest.exists() and read_json(dest)!=record:raise RuntimeError("prompt freeze already exists")
        write_json(dest,record);print(json.dumps(record,indent=2))


if __name__=="__main__":main()
