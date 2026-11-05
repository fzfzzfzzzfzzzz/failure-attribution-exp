from pathlib import Path
import subprocess
import sys


def test_trainer_can_read_only_approved_sanitized_training_labels(tmp_path):
    scripts=Path(__file__).resolve().parents[1]/'scripts'
    private=tmp_path/'data/private_labels';private.mkdir(parents=True)
    for name in ['train.jsonl','dev.jsonl','labels.jsonl']:(private/name).write_text('CANARY')
    code=f"""
import sys
from pathlib import Path
sys.path.insert(0,{str(scripts)!r})
import train_p3_native as module
module.ROOT=Path({str(tmp_path)!r})
allowed=module.ROOT/'data/private_labels/train.jsonl'
module.train_read_guard(allowed)
assert allowed.read_text()=='CANARY'
for name in ['dev.jsonl','labels.jsonl']:
    try:(allowed.parent/name).read_text()
    except PermissionError:pass
    else:raise AssertionError('non-training label file was readable')
"""
    result=subprocess.run([sys.executable,'-c',code],capture_output=True,text=True)
    assert result.returncode==0,result.stderr
