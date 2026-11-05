"""Transfer only pilot train supervision, public dev and frozen P3 metadata."""
from pathlib import Path
import tarfile
ROOT=Path(__file__).resolve().parents[1]
paths=[]
for directory in ['data/processed/p3_pilot','data/private_labels/p3_pilot']:
    paths.extend(p for p in (ROOT/directory).rglob('*') if p.is_file())
paths.extend((ROOT/'scripts').glob('*p3*.py'))
paths.extend((ROOT/'tests').glob('test_p3*.py'))
paths += [ROOT/'configs/p3_pilot.yaml',ROOT/'configs/p3_finetune.yaml',ROOT/'data/splits/p3_pilot_freeze.json',ROOT/'data/splits/p3_pilot_preflight_initial.json',ROOT/'reports/P3_DATA_REVIEW.json',ROOT/'reports/P3_PILOT_PROTOCOL.md',ROOT/'results/p3_pilot/input_audit.jsonl']
out=ROOT/'results/p3-inputs.tar.gz'
with tarfile.open(out,'w:gz',compresslevel=3) as tar:
    for p in sorted(set(paths)):tar.add(p,arcname=p.relative_to(ROOT).as_posix(),recursive=False)
print(out.stat().st_size)
