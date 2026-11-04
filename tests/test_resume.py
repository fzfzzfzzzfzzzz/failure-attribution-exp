import json
import pytest
import subprocess
import sys
import yaml
from fa_exp.io import digest,write_json,write_jsonl
from fa_exp.eval.score import report
from fa_exp.models.future import DeferredPredictor
from fa_exp.worker import recover_tail


def test_stable_identity_hash():
    assert digest(dict(seed=42,prompt="v1"))==digest(dict(prompt="v1",seed=42))
    assert digest(dict(seed=43,prompt="v1"))!=digest(dict(seed=42,prompt="v1"))


def test_report_rejects_dryrun(tmp_path):
    write_json(tmp_path/"run_manifest.json",dict(identity=dict(dry_run=True)))
    with pytest.raises(ValueError,match="cannot be scored"):
        report(tmp_path,tmp_path)


def test_report_rejects_duplicate_predictions(tmp_path):
    write_json(tmp_path/"run_manifest.json",dict(identity=dict(dry_run=False,trace_ids=["a"])))
    write_jsonl(tmp_path/"predictions.jsonl",[dict(trace_id="a"),dict(trace_id="a")])
    with pytest.raises(AssertionError,match="duplicate"):
        report(tmp_path,tmp_path)


def test_future_stages_cannot_silently_run():
    with pytest.raises(NotImplementedError):DeferredPredictor("P3")


def test_actual_worker_resume_no_duplicates_and_rejects_config_change(tmp_path,encoder,trace):
    cache=tmp_path/".cache";cache.mkdir()
    encoder.tokenizer.save(str(cache/"tokenizer.json"))
    config=dict(method="kev_choice_zs",seed=42,prompt_version="v1",model_revision="unit",tokenizer_json=".cache/tokenizer.json")
    cfg=tmp_path/"unit.yaml";cfg.write_text(yaml.safe_dump(config),encoding="utf-8")
    trace["subset"]="synthetic"
    write_jsonl(tmp_path/"data/processed/traces.jsonl",[trace])
    write_json(tmp_path/"data/splits/dev.json",[trace["trace_id"]])
    command=[sys.executable,"-m","fa_exp.worker","--root",str(tmp_path),"--config",str(cfg),"--split","dev","--dry-run"]
    first=subprocess.run(command,capture_output=True,text=True)
    assert first.returncode==0,first.stderr
    output=tmp_path/"results/p1_dev_v1_dryrun/input_audit.jsonl"
    before=output.read_bytes()
    resumed=subprocess.run(command+["--resume"],capture_output=True,text=True)
    assert resumed.returncode==0,resumed.stderr
    assert output.read_bytes()==before
    config["seed"]=43;cfg.write_text(yaml.safe_dump(config),encoding="utf-8")
    changed=subprocess.run(command+["--resume"],capture_output=True,text=True)
    assert changed.returncode!=0 and "mismatch" in changed.stderr


def test_interrupted_final_append_is_recovered_without_dropping_complete_rows(tmp_path):
    path=tmp_path/"predictions.jsonl"
    path.write_bytes(b'{"trace_id":"completed"}\n{"trace_id":"part')
    recover_tail(path,True)
    assert path.read_bytes()==b'{"trace_id":"completed"}\n'


def test_complete_row_missing_newline_is_preserved(tmp_path):
    path=tmp_path/"predictions.jsonl";path.write_bytes(b'{"trace_id":"complete"}')
    recover_tail(path,True)
    assert path.read_bytes()==b'{"trace_id":"complete"}\n'
