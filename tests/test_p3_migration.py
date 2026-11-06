"""Migration must preserve trained weights and never silently rerun predictions."""
import json
from pathlib import Path
import sys
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import p3f_migrate as migration


def setup_recovery(tmp_path, monkeypatch):
    out = tmp_path / 'results/p3_formal_v1'
    audit = out / 'migration_lab157'
    audit.mkdir(parents=True)
    (audit / 'verified.json').write_text(json.dumps({'status': 'passed_full_migration_hash_check'}))
    failed = out / 'evaluation/lr1e-5_s42/dev'
    failed.mkdir(parents=True)
    (failed / 'server.log').write_bytes(b'')
    (out / 'status.json').write_text('{"status":"stopped_with_error"}')
    weight = tmp_path / 'runs/p3_formal_v1_lr1e-5_s42/adapter_model.safetensors'
    weight.parent.mkdir(parents=True)
    weight.write_bytes(b'already trained checkpoint')
    monkeypatch.setattr(migration, 'ROOT', tmp_path)
    monkeypatch.setattr(migration, 'OUT', out)
    monkeypatch.setattr(migration, 'AUDIT', audit)
    monkeypatch.setattr(migration, 'checked', lambda: {})
    return failed, audit, weight


def test_empty_interruption_is_archived_without_changing_checkpoint(tmp_path, monkeypatch):
    failed, audit, weight = setup_recovery(tmp_path, monkeypatch)
    migration.recover_empty_dev()
    assert not failed.exists()
    assert (audit / 'lab158_interrupted_dev/server.log').read_bytes() == b''
    assert (audit / 'lab158_status.json').read_text() == '{"status":"stopped_with_error"}'
    assert weight.read_bytes() == b'already trained checkpoint'
    result = json.loads((audit / 'recovery.json').read_text())
    assert result['prior_predictions'] == 0 and not result['retrained_completed_checkpoint']
    with pytest.raises(AssertionError):
        migration.recover_empty_dev()


@pytest.mark.parametrize('name,content', [('server.log', b'partial load output'), ('predictions.jsonl', b'{}\n')])
def test_recovery_refuses_any_inference_or_nonempty_log(tmp_path, monkeypatch, name, content):
    failed, audit, weight = setup_recovery(tmp_path, monkeypatch)
    (failed / name).write_bytes(content)
    with pytest.raises(AssertionError):
        migration.recover_empty_dev()
    assert failed.exists() and not (audit / 'recovery.json').exists()
    assert weight.read_bytes() == b'already trained checkpoint'
