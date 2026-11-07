"""Original formal controller with versioned recovery-only wiring."""
import difflib
import json
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'src'),str(ROOT/'scripts')]
from p3r_common import validation_passed, RECOVERY
from p3r_io import latest_header, replace_once
from p3f_common import OUT, checkpoint
from fa_exp.io import read_json


def pending_training(tag):
    validation_passed()
    dest=checkpoint(tag);logdir=OUT/'training'/tag
    if dest.exists():
        header=latest_header(dest)
        assert header['identity_hash'], 'unbound resume state'
        assert not (logdir/'completed.json').exists()
    elif logdir.exists():
        assert not list(logdir.iterdir()), 'partial startup has no recovery point; inspect and archive first'


def controller_source():
    source=(ROOT/'scripts/p3f_run.py').read_text()
    changed=replace_once(source,
        "assert not checkpoint(tag).exists(),'partial training output is immutable; inspect before explicit recovery'",
        '_p3r_pending(tag)')
    changed=replace_once(changed,"with (dest/'console.log').open('x') as log:",
        "with (dest/'console.log').open('a' if checkpoint(tag).exists() else 'x') as log:")
    changed=replace_once(changed,"'scripts/p3f_train.py'","'scripts/p3r_train.py'")
    assert changed.count("'scripts/p3f_run.py'")==1 and changed.count("b'p3f_run.py'")==1
    changed=changed.replace("'scripts/p3f_run.py'","'scripts/p3r_run.py'").replace("b'p3f_run.py'","b'p3r_run.py'")
    return source,changed


if __name__=='__main__':
    validation_passed()
    source,changed=controller_source()
    RECOVERY.mkdir(parents=True,exist_ok=True)
    (RECOVERY/'controller_io_patch.diff').write_text(''.join(difflib.unified_diff(source.splitlines(True),changed.splitlines(True),
        fromfile='frozen-p3f-controller',tofile='recovery-wiring-only')))
    space=dict(__name__='__main__',__file__=str(ROOT/'scripts/p3r_run.py'),_p3r_pending=pending_training)
    exec(compile(changed,str(ROOT/'scripts/p3f_run.py')+':recovery-wiring-v1','exec'),space)
