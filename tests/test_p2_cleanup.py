import os
from pathlib import Path
import subprocess
import sys
import time
import pytest
pytestmark=pytest.mark.skipif(sys.platform!='linux',reason='Linux process-group and parent-death contract')


def test_owned_process_group_is_terminated():
    if sys.platform!='linux':pytest.skip('Linux required')
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
    import run_p2
    child=run_p2.spawn([sys.executable,'-c','import time;time.sleep(60)'])
    try:
        assert child.poll() is None
        run_p2.terminate_own_children()
        assert child.poll() is not None
    finally:
        if child.poll() is None:child.kill();child.wait()


def test_model_child_dies_if_supervisor_disappears():
    if sys.platform!='linux':pytest.skip('Linux required')
    scripts=Path(__file__).resolve().parents[1]/'scripts'
    code=f"import sys,time,os;sys.path.insert(0,{str(scripts)!r});import run_p2;p=run_p2.spawn([sys.executable,'-c','import time;time.sleep(60)']);print(p.pid,flush=True);time.sleep(.1);os._exit(0)"
    helper=subprocess.run([sys.executable,'-c',code],capture_output=True,text=True,check=True,timeout=10)
    pid=int(helper.stdout.strip());status=Path(f'/proc/{pid}/stat')
    for _ in range(100):
        if not status.exists() or status.read_text().split()[2]=='Z':return
        time.sleep(.05)
    pytest.fail('owned child survived the supervisor death')
