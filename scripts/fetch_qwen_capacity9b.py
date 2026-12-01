"""Prepare an isolated pinned 9B capacity control; never overwrite the 4B manifest."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import urllib.request
from download_ranges import download

ROOT = Path(__file__).resolve().parents[1]
REPO = 'Qwen/Qwen3.5-9B'
REV = 'c202236235762e1c871ad0ccb60c8ee5ba337b9a'


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--metadata-only', action='store_true')
    args = parser.parse_args()
    with urllib.request.urlopen(f'https://huggingface.co/api/models/{REPO}/revision/{REV}?blobs=true', timeout=60) as response:
        info = json.load(response)
    if info['sha'] != REV or info['id'] != REPO:
        raise ValueError('official checkpoint metadata differs')
    selected = [x for x in info['siblings'] if '/' not in x['rfilename'] and x['rfilename'] != '.gitattributes'
                and (not args.metadata_only or not x['rfilename'].endswith('.safetensors'))]
    destination = ROOT / '.cache/huggingface/hub/models--Qwen--Qwen3.5-9B/snapshots' / REV
    needed = sum(x['size'] for x in selected if not (destination / x['rfilename']).exists())
    free = shutil.disk_usage(ROOT).free
    if free < needed + 30 * 2 ** 30:
        raise RuntimeError(f'insufficient space to retain 30 GiB buffer: free={free}, needed={needed}')
    destination.mkdir(parents=True, exist_ok=True)
    files = []
    for item in sorted(selected, key=lambda x: (x['rfilename'].endswith('.safetensors'), x['rfilename'])):
        name = item['rfilename']
        expected = item.get('lfs', {}).get('sha256')
        if name.endswith('.safetensors'):
            if not expected:
                raise ValueError('weight has no official SHA256')
            path = download(REPO, REV, name, item['size'], expected)
        else:
            path = destination / name
            if not path.exists() or path.stat().st_size != item['size']:
                with urllib.request.urlopen(f'https://huggingface.co/{REPO}/resolve/{REV}/{name}?capacity_metadata=1', timeout=60) as response:
                    data = response.read()
                if len(data) != item['size']:
                    raise ValueError('metadata length differs')
                path.write_bytes(data)
        actual = sha(path)
        if expected and actual != expected:
            raise ValueError('official SHA256 differs: ' + name)
        files.append(dict(file=name, bytes=path.stat().st_size, sha256=actual))
        print('VERIFIED', name, path.stat().st_size, actual, flush=True)
    manifest = dict(repo=REPO, revision=REV, path=destination.relative_to(ROOT).as_posix(), files=files)
    (ROOT / 'models').mkdir(exist_ok=True)
    filename = 'qwen_capacity9b_metadata_manifest.json' if args.metadata_only else 'qwen_capacity9b_manifest.json'
    (ROOT / 'models' / filename).write_text(json.dumps(manifest, indent=2) + '\n', encoding='utf8')
    print('MANIFEST', filename, sha(ROOT / 'models' / filename), flush=True)


if __name__ == '__main__':
    main()
