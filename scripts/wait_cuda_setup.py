"""Continue this task's setup once all verified local wheels are available."""
from pathlib import Path
import subprocess
import sys
import time
ROOT=Path(__file__).resolve().parents[1]
deadline=time.monotonic()+900
while len(list((ROOT/".cache/cuda-wheels").glob("*.whl")))<14:
    if time.monotonic()>deadline:raise TimeoutError("verified CUDA wheel transfer did not complete in 15 minutes")
    time.sleep(2)
wsl_path="/mnt/"+ROOT.drive[0].lower()+ROOT.as_posix()[2:]+"/scripts/finish_setup_wsl.sh"
print("All 14 verified wheels present; installing isolated WSL runtime",flush=True)
raise SystemExit(subprocess.call(["wsl","-d","Debian","--","bash",wsl_path],cwd=ROOT,
    creationflags=subprocess.CREATE_NO_WINDOW if sys.platform=="win32" else 0))
