"""Recovery implementation identity, separate from the unchanged science freeze."""
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/'src'), str(ROOT/'scripts')]
from fa_exp.io import read_json, sha256_file, digest
from p3f_common import frozen, OUT

RECOVERY = OUT/'recovery_v1'
FREEZE = ROOT/'data/splits/p3_resume_v1_freeze.json'
CODE = ['p3r_io.py','p3r_common.py','p3r_train.py','p3r_run.py','p3r_prepare.py','p3r_validate.py','p3r_diagnostic.py']


def code_hash():
    return digest({n:sha256_file(ROOT/'scripts'/n) for n in CODE})


def checked():
    f = read_json(FREEZE)
    assert f['scientific_protocol_hash'] == digest(frozen())
    assert f['recovery_source_hash'] == code_hash(), 'recovery implementation changed after registration'
    assert sha256_file(ROOT/'vendor/kev/kev/train.py') == f['native_train_sha256']
    return f


def validation_passed():
    f = checked(); result = read_json(RECOVERY/'validation/result.json')
    assert result['status'] == 'passed_bitwise_native_resume_equivalence'
    assert result['recovery_source_hash'] == f['recovery_source_hash']
    assert result['scientific_protocol_hash'] == f['scientific_protocol_hash']
    assert result['private_test_labels_read'] is False
    return f
