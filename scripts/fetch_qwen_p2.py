"""Download the pinned instruction checkpoint with official SHA256 validation."""
import concurrent.futures
import hashlib
import json
from pathlib import Path
import sys
import time
import urllib.request
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'scripts'))
from download_ranges import download
REPO='Qwen/Qwen3.5-4B'
REV='851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a'


def main():
    metadata_only='--metadata-only' in sys.argv
    info=json.load(urllib.request.urlopen(f'https://huggingface.co/api/models/{REPO}/revision/{REV}?blobs=true',timeout=60))
    assert info['sha']==REV
    destination=ROOT/'.cache/huggingface/hub/models--Qwen--Qwen3.5-4B/snapshots'/REV
    destination.mkdir(parents=True,exist_ok=True)
    files=[]
    for item in sorted(info['siblings'],key=lambda x:(x['rfilename'].endswith('.safetensors'),x['rfilename'])):
        name=item['rfilename']
        if name=='.gitattributes' or '/' in name:continue
        if metadata_only and name.endswith('.safetensors'):continue
        expected=item.get('lfs',{}).get('sha256')
        if name.endswith('.safetensors'):
            path=download(REPO,REV,name,item['size'],expected)
        else:
            path=destination/name
            if not path.exists() or path.stat().st_size!=item['size']:
                for attempt in range(4):
                    try:
                        data=urllib.request.urlopen(f'https://huggingface.co/{REPO}/resolve/{REV}/{name}?p2_metadata=1',timeout=60).read()
                        assert len(data)==item['size']
                        path.write_bytes(data);break
                    except Exception:
                        if attempt==3:raise
                        time.sleep(1)
        h=hashlib.sha256()
        with path.open('rb') as stream:
            for block in iter(lambda:stream.read(8*1024*1024),b''):h.update(block)
        if expected:assert h.hexdigest()==expected,name
        files.append(dict(file=name,bytes=path.stat().st_size,sha256=h.hexdigest()))
        print('VERIFIED',name,path.stat().st_size,flush=True)
    manifest=dict(repo=REPO,revision=REV,path=destination.relative_to(ROOT).as_posix(),files=files)
    (ROOT/'models').mkdir(exist_ok=True)
    filename='qwen_p2_metadata_manifest.json' if metadata_only else 'qwen_p2_manifest.json'
    (ROOT/'models'/filename).write_text(json.dumps(manifest,indent=2)+'\n',encoding='utf-8')


if __name__=='__main__':main()
