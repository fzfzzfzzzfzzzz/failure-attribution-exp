"""Install isolated P2 runtime from the exact actually-used P1 package lock."""
from pathlib import Path
import os
import subprocess
ROOT=Path(__file__).resolve().parents[1]
os.chdir(ROOT)
os.environ.update(UV_CACHE_DIR=str(ROOT/'.cache/uv'),UV_PYTHON_INSTALL_DIR=str(ROOT/'.cache/python'),UV_HTTP_TIMEOUT='90')
lock=(ROOT/'results/environment/requirements-kev-remote.lock.txt').read_text().replace('/home/fangc/failure-attribution-exp-20261104',str(ROOT))
lines=[s for s in lock.splitlines() if s.strip() and not s.startswith('-e ')]
path=ROOT/'.cache/p2-runtime-lock.txt';path.write_text('\n'.join(lines)+'\n')
python=ROOT/'.venv-p2/bin/python'
subprocess.run([str(ROOT/'uv'),'pip','install','--python',str(python),'--no-deps',*[str(p) for p in (ROOT/'.cache/cuda-wheels').glob('*.whl')]],check=True)
subprocess.run([str(ROOT/'uv'),'pip','install','--python',str(python),'--no-deps','--find-links',str(ROOT/'.cache/linux-wheels'),'-r',str(path),'--index-url','https://pypi.org/simple'],check=True)
subprocess.run([str(ROOT/'uv'),'pip','install','--python',str(python),'--no-deps','-e','./vendor/kev','-e','.'],check=True)
result=subprocess.check_output([str(ROOT/'uv'),'pip','freeze','--python',str(python)],text=True)
(ROOT/'results/environment/requirements-p2-remote.lock.txt').write_text(result)
print('isolated P2 runtime ready',flush=True)
