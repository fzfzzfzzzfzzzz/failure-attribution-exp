"""Package public inference inputs and isolated offline scoring data for authorized SSH host."""
from pathlib import Path
import tarfile
ROOT=Path(__file__).resolve().parents[1]
paths=[]
for directory in ["src","configs","tests","scripts","reports","data/processed","data/splits","data/private_labels","data/raw/whowhen_pro", "vendor/whowhen_pro"]:
    paths.extend(p for p in (ROOT/directory).rglob("*") if p.is_file() and "__pycache__" not in p.parts)
for directory in ["vendor/kev/kev","vendor/who_when/Who&When","vendor/who_when/Automated_FA"]:
    paths.extend(p for p in (ROOT/directory).rglob("*") if p.is_file() and "__pycache__" not in p.parts)
for name in ["README.md","pyproject.toml",".gitignore",".gitattributes","data/raw/sources.json","models/manifest.json",
             "vendor/kev/pyproject.toml","vendor/kev/uv.lock","vendor/kev/AGENTS.md","vendor/kev/README.md","vendor/kev/LICENSE",
             "vendor/who_when/README.md","vendor/who_when/LICENSE"]:
    paths.append(ROOT/name)
for repo in ["models--jaredpalmer--kev-4b","models--Qwen--Qwen3.5-4B-Base"]:
    for p in (ROOT/".cache/huggingface/hub"/repo/"snapshots").rglob("*"):
        if p.is_file() and ("kev-4b" in repo or not p.name.endswith(".safetensors")) and ".chunks." not in p.name:
            paths.append(p)
out=ROOT/"results/remote_transfer.tar.gz"
with tarfile.open(out,"w:gz",compresslevel=1) as tar:
    for p in sorted(set(paths)):tar.add(p,arcname=p.relative_to(ROOT).as_posix(),recursive=False)
print(out,out.stat().st_size)
