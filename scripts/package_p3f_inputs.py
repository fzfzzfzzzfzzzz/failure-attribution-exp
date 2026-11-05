"""Transfer immutable formal inputs; never include held-out labels."""
from pathlib import Path
import argparse
import tarfile
ROOT=Path(__file__).resolve().parents[1]
parser=argparse.ArgumentParser();parser.add_argument('--code-only',action='store_true');args=parser.parse_args()
paths=list((ROOT/'scripts').glob('p3f_*.py'))+[ROOT/'tests/test_p3_formal.py',ROOT/'configs/p3_formal.yaml',ROOT/'reports/P3_FORMAL_PROTOCOL.md']
if not args.code_only:
    paths+=[ROOT/'data/splits/p3_formal_v1_freeze.json',ROOT/'results/p3_formal_v1/input_audit.jsonl']
    for folder in ['data/processed/p3_formal_v1','data/private_labels/p3_formal_v1']:
        paths.extend(p for p in (ROOT/folder).rglob('*') if p.is_file())
dest=ROOT/('results/p3f-code.tar.gz' if args.code_only else 'results/p3f-inputs.tar.gz')
with tarfile.open(dest,'w:gz',compresslevel=3) as tar:
    for path in sorted(paths):tar.add(path,arcname=path.relative_to(ROOT).as_posix(),recursive=False)
print(dict(bytes=dest.stat().st_size,files=len(paths)))
