"""Preserve the pre-test development pass that incorrectly included MathChat."""
import json
from pathlib import Path
import shutil
ROOT=Path(__file__).resolve().parents[1]
if (ROOT/"data/splits/p1_prompt_freeze.json").exists():raise RuntimeError("prompt was already frozen; audit before changing development eligibility")
if any((ROOT/"results").glob("p1_ww_locked_*/predictions.jsonl")):raise RuntimeError("locked test had already started; refusing a development reset")
version=ROOT/"data/versions/canonical-v1"
version.mkdir(parents=True,exist_ok=True)
for part in ["processed","splits"]:
    target=version/part
    if target.exists():raise FileExistsError(target)
    shutil.move(str(ROOT/"data"/part),str(target))
old_labels=ROOT/"data/private_labels/canonical-v1_labels.jsonl"
if not old_labels.exists():shutil.copy2(ROOT/"data/private_labels/labels.jsonl",old_labels)
archive=ROOT/"results/development_v1_includes_aux_mathchat"
archive.mkdir(exist_ok=False)
for p in (ROOT/"results").glob("p1_dev_*"):
    shutil.move(str(p),str(archive/p.name))
record=dict(status="archived_not_used_for_prompt_selection",reason="Official Pro leaderboard defines MathChat as architecturally single-agent despite user_proxy tool turns; old role-ID counting was incorrect.",
    original_who_when_test_started=False,original_test_modified=False,fine_tuning_executed=False)
(archive/"ARCHIVED.json").write_text(json.dumps(record,indent=2),encoding="utf-8")
print(record)
