"""Verify a fully transferred pinned checkpoint offline against official metadata."""
import argparse
import hashlib
import json
from pathlib import Path
from fetch_qwen_capacity9b import ROOT,REPO,REV,sha


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--metadata',type=Path,required=True)
    parser.add_argument('--metadata-sha256',required=True);a=parser.parse_args()
    if sha(a.metadata)!=a.metadata_sha256:raise ValueError('official metadata bytes changed during transfer')
    info=json.loads(a.metadata.read_text(encoding='utf8'))
    if info['id']!=REPO or info['sha']!=REV:raise ValueError('pinned checkpoint differs')
    destination=ROOT/'.cache/huggingface/hub/models--Qwen--Qwen3.5-9B/snapshots'/REV
    files=[];weights=0
    for item in sorted(info['siblings'],key=lambda x:(x['rfilename'].endswith('.safetensors'),x['rfilename'])):
        name=item['rfilename']
        if '/' in name or name=='.gitattributes':continue
        path=destination/name
        if not path.is_file() or path.stat().st_size!=item['size']:raise ValueError('file missing or wrong length: '+name)
        actual=sha(path);expected=item.get('lfs',{}).get('sha256')
        if expected:
            if actual!=expected:raise ValueError('official SHA256 mismatch: '+name)
        else:
            data=path.read_bytes();git=hashlib.sha1(f'blob {len(data)}\0'.encode()+data).hexdigest()
            if git!=item['blobId']:raise ValueError('official Git blob ID mismatch: '+name)
        weights+=name.endswith('.safetensors')
        files.append(dict(file=name,bytes=item['size'],sha256=actual))
        print('VERIFIED_OFFLINE',name,flush=True)
    if weights!=4:raise ValueError('complete four-shard checkpoint required')
    manifest=dict(repo=REPO,revision=REV,path=destination.relative_to(ROOT).as_posix(),files=files,
        official_metadata_sha256=a.metadata_sha256,verification='All LFS SHA256 and non-LFS Git blob IDs checked offline after transfer.')
    target=ROOT/'models/qwen_capacity9b_manifest.json'
    if target.exists():raise FileExistsError('do not overwrite an existing complete manifest')
    target.parent.mkdir(parents=True,exist_ok=True);target.write_text(json.dumps(manifest,indent=2)+'\n',encoding='utf8')
    print('COMPLETE_MANIFEST',sha(target),flush=True)


if __name__=='__main__':main()
