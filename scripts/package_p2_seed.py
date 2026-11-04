"""New host seed; existing P1 data, predictions and source stay unchanged."""
from pathlib import Path
import tarfile
ROOT=Path(__file__).resolve().parents[1]
paths=[]
for folder in ['src','scripts','tests','configs','reports','data/processed','data/splits','data/private_labels','vendor/kev/kev']:
    paths.extend(p for p in (ROOT/folder).rglob('*') if p.is_file() and '__pycache__' not in p.parts)
for folder in ['models--jaredpalmer--kev-4b','models--Qwen--Qwen3.5-4B-Base']:
    paths.extend(p for p in (ROOT/'.cache/huggingface/hub'/folder/'snapshots').rglob('*') if p.is_file() and not (p.name.endswith('.safetensors') and 'Base' in folder) and '.chunks.' not in p.name and not p.name.endswith('.ranged'))
for name in ['README.md','pyproject.toml','.gitignore','.gitattributes','models/manifest.json','models/qwen_p2_source.json','vendor/kev/pyproject.toml','vendor/kev/README.md','vendor/kev/LICENSE','vendor/kev/uv.lock']:
    paths.append(ROOT/name)
out=ROOT/'results/p2-seed.tar.gz'
with tarfile.open(out,'w:gz',compresslevel=3) as tar:
    for p in sorted(set(paths)):tar.add(p,arcname=p.relative_to(ROOT).as_posix(),recursive=False)
print(out,out.stat().st_size)
