"""Validate delivery paths and every member before extraction; no shell paths."""
from pathlib import Path,PurePosixPath
import argparse
import hashlib
import json
import shutil
import tarfile
ROOT=Path(__file__).resolve().parents[1]


def main():
    parser=argparse.ArgumentParser();parser.add_argument('archive');parser.add_argument('--sha256',required=True)
    parser.add_argument('--manifest',default='results/delivery_files.json')
    args=parser.parse_args();archive=Path(args.archive)
    assert hashlib.sha256(archive.read_bytes()).hexdigest()==args.sha256,'transport checksum mismatch'
    with tarfile.open(archive,'r:gz') as tar:
        manifest=json.load(tar.extractfile(args.manifest))
        expected={f['path']:f for f in manifest['files']}
        assert len(expected)==len(manifest['files'])
        members=tar.getmembers()
        assert len({m.name for m in members})==len(members)
        assert {m.name for m in members}==set(expected)|{args.manifest}
        for m in members:
            p=PurePosixPath(m.name)
            assert m.isfile() and not p.is_absolute() and '..' not in p.parts and ':' not in m.name
            assert p.parts[0] in {'results','reports','configs','data'}
            assert (ROOT/m.name).resolve().is_relative_to(ROOT)
            if m.name in expected:
                data=tar.extractfile(m).read();entry=expected[m.name]
                assert len(data)==entry['bytes'] and hashlib.sha256(data).hexdigest()==entry['sha256'],m.name
        # Mutate only after the entire archive has passed validation.
        for m in members:
            target=ROOT/m.name;target.parent.mkdir(parents=True,exist_ok=True)
            with tar.extractfile(m) as src,target.open('wb') as dst:shutil.copyfileobj(src,dst)
    print(f'Validated and extracted {len(members)} actual artifact files to {ROOT}')


if __name__=='__main__':main()
