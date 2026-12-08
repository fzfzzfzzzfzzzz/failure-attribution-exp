"""Verify frozen inputs, released checkpoints and independent item counts at the two stage gates."""
import argparse
import csv
import json
import re
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from system_one_followup_common import DATA, RESULT, ROOT, rows, save_json, sha, verified_run
from system_one_followup_native_confirm import MODELS, PANEL, freeze_filters
from system_one_followup_sansi import verified as verified_sansi
from system_one_math_models import RELEASES


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def sign(path, content):
    if path.exists():
        existing=json.loads(path.read_bytes())
        if {k:v for k,v in existing.items() if k!="verified_at_utc"}!=content:
            raise ValueError(f"Previously verified inputs or outputs changed: {path}")
        return
    save_json(path,dict(verified_at_utc=datetime.now(timezone.utc).isoformat(),**content))


def stage2():
    first=RESULT/"e1/analysis_complete.json"
    completed=json.loads(first.read_bytes())
    assert sha(RESULT/"e1/report.md")==completed["report_sha256"]
    assert completed["stimuli"]==1920 and completed["programs"]==120
    panel=DATA/"sansi_validation.jsonl"
    summary_path=RESULT/"sansi/summary.json"
    report=ROOT/"reports/SYSTEM_ONE_FOLLOWUP_SANSI_20261204.md"
    summary=json.loads(summary_path.read_bytes())
    expected={s+"_sansi-"+m for s in ("discovery","validation") for m in ("1.4b","2.6b")}
    assert set(summary)==expected
    assert sha(panel)=="796e48b768e7eb9de2c53f2b87d9fd9a6c16abb0b82a4e2c17907ccb8c6d7a11"
    assert Counter(v["group"] for v in rows(panel))=={"native_math":600,"controlled":175}
    audit={}
    for model,sub in [("sansi-1.4b","sansi14"),("sansi-2.6b","sansi26")]:
        folder=RESULT/"sansi"/sub
        cfg=json.loads((folder/"config.json").read_bytes())
        assert cfg["model"]==model and cfg["revision"]==RELEASES[model][1]
        data=verified_sansi(folder,panel)
        for group in ("native_math","controlled"):
            g=[v for v in data if v["group"]==group]
            answers=np.array([v["gold"] for v in g])
            t6=np.array([np.argmax(v["loop_probabilities"][5]) for v in g])==answers
            t8=np.array([np.argmax(v["loop_probabilities"][7]) for v in g])==answers
            stats=summary["validation_"+model][group]
            assert (stats["T6"],stats["T8"],stats["WC"],stats["CW"])==(sum(t6),sum(t8),sum(~t6&t8),sum(t6&~t8))
            assert len(g)==stats["n"] and all(v["revision"]==cfg["revision"] and v["model"]==model for v in g)
        audit[model]=sha(folder/"predictions.jsonl")
    assert report.is_file() and report.stat().st_size>1000
    sign(RESULT/"stage2_complete.json",dict(prior_stage_sha256=sha(first),input_sha256=sha(panel),
         predictions=audit,scored_inputs=1550,summary_sha256=sha(summary_path),report_sha256=sha(report)))
    print("Stage 2 verified: 2 x 775, eight distributions per item.")


def local_links(source):
    for target in re.findall(r"\]\(([^)]+)\)",source.read_text(encoding="utf-8")):
        if "://" not in target and not target.startswith("#"):
            dest=(source.parent/target.removeprefix("<").removesuffix(">").split("#")[0]).resolve()
            if not dest.exists():
                raise ValueError(f"Broken link in {source}: {target}")


def final():
    stage2()
    base=RESULT/"e3"
    first=json.loads((RESULT/"e1/analysis_complete.json").read_bytes())
    for m,folder in [("clef","clef27"),("kev-27b","kev27")]:
        raw_e1=RESULT/"e1"/folder
        assert len(verified_run(raw_e1,DATA/"counterfactual.jsonl",m,RELEASES[m][1]))==1920
        assert sha(raw_e1/"predictions.jsonl")==first["predictions"][m]
    filters=freeze_filters()
    expected=json.loads((base/"confirm_filters.json").read_bytes())["retained"]
    ranks=read_csv(base/"rankings.csv")
    pairs=read_csv(base/"paired.csv")
    by_item=read_csv(base/"paired_items.csv")
    assert len(ranks)==len(pairs)==4*len(filters) and len(by_item)==1815
    raw={}
    for m,folder in MODELS.items():
        raw[m]=verified_run(base/folder,PANEL,m,RELEASES[m][1])
        assert all(int(r[m])==raw[m][r["item_id"]]["pred"] for r in by_item)
    for row in ranks:
        m=row["model"]; excluded=filters[row["panel"]]
        groups=defaultdict(list)
        for v in raw[m].values():
            if v["item_id"] not in excluded:
                groups[v["benchmark"]].append(v["gold"]==v["pred"])
        assert len(groups)==10 and sum(map(len,groups.values()))==expected[row["panel"]]==int(row["n"])
        assert sum(map(sum,groups.values()))==int(row["correct"])
        assert abs(np.mean([np.mean(g) for g in groups.values()])-float(row["macro"]))<1e-12
    for row in pairs:
        same=[r for r in ranks if r["panel"]==row["panel"]]
        macro={r["model"]:float(r["macro"]) for r in same}
        assert abs(macro[row["first"]]-macro[row["second"]]-float(row["macro_delta"]))<1e-12
    audit_input=base/"parity64/input.jsonl"
    for m,folder in [("clef","clef27"),("kev-27b","kev27")]:
        sub=base/"parity64"/folder
        singleton=verified_run(sub,audit_input,m,RELEASES[m][1])
        check=json.loads((sub/"comparison.json").read_bytes())
        assert len(singleton)==check["n"]==64
        assert check["formal_predictions_sha256"]==sha(base/folder/"predictions.jsonl")
        assert check["singleton_predictions_sha256"]==sha(sub/"predictions.jsonl")
        assert sum(singleton[q]["pred"]!=raw[m][q]["pred"] for q in singleton)==check["changed"]
    main=ROOT/"reports/SYSTEM_ONE_FOLLOWUP_20261204.md"
    reports=[main,ROOT/"reports/SYSTEM_ONE_FOLLOWUP_SANSI_20261204.md",RESULT/"e1/report.md",base/"report.md",base/"parity64/report.md"]
    for file in reports:
        local_links(file)
    assert (RESULT/"overview.png").stat().st_size>10000
    sign(RESULT/"verification.json",dict(stages=[3840,1550,7260],scored_inputs=12650,
         prior_stages={"one":sha(RESULT/"e1/analysis_complete.json"),"two":sha(RESULT/"stage2_complete.json")},
         main_and_detail_reports={p.relative_to(ROOT).as_posix():sha(p) for p in reports},
         data_inputs={p.name:sha(p) for p in [DATA/"counterfactual.jsonl",DATA/"sansi_validation.jsonl",PANEL]},
         native_predictions={m:sha(base/f/"predictions.jsonl") for m,f in MODELS.items()},
         sensitivity_samples=expected,overview_sha256=sha(RESULT/"overview.png")))
    print("Three studies verified, 12,650 scored model inputs.")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=["stage2","final"])
    {"stage2":stage2,"final":final}[parser.parse_args().action]()
