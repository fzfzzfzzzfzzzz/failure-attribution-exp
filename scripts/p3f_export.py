"""Read live status or export stopped/completed runs, keeping weights on server."""
import argparse
import json
import socket
from pathlib import Path
import subprocess
import sys
import tarfile
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'src'),str(ROOT/'scripts')]
from p3f_common import frozen,OUT,PRIVATE,PUBLIC,run_tag,checkpoint
from fa_exp.io import read_json,write_json,sha256_file,digest


def observed_status():
    result=read_json(OUT/'status.json')
    if result['status']=='running':
        try:cmd=Path(f"/proc/{result['pid']}/cmdline").read_bytes()
        except FileNotFoundError:cmd=b''
        if not any(name in cmd for name in [b'p3f_run.py',b'p3r_run.py']):result={**result,'status':'controller_missing','last_recorded_status':'running'}
    return result


def export():
    f=frozen();status=observed_status();assert status['status']!='running','never package a moving experiment'
    recovery_status=OUT/'recovery_v1/validation/status.json'
    if recovery_status.exists():
        validation_state=read_json(recovery_status)
        if validation_state['status']=='running':
            try:validation_command=Path(f"/proc/{validation_state['pid']}/cmdline").read_bytes()
            except FileNotFoundError:validation_command=b''
            assert b'p3r_validate.py' not in validation_command,'never package moving recovery validation'
    if status['status']!='controller_missing':
        assert not read_json(OUT/'gpu_after.json')['own_live_children'],'wait for own-process cleanup'
    suffix=digest(status)[:12];archive=ROOT/f'results/p3-formal-records-{suffix}.tar.gz'
    manifest=ROOT/f'results/p3-formal-{suffix}-files.json'
    inventory={}
    for lr in f['config']['learning_rates']:
        for seed in f['config']['seeds']:
            tag=run_tag(lr,seed);folder=checkpoint(tag)
            if not folder.exists():continue
            inventory[tag]=dict(remote_path=str(folder),files=[dict(name=p.name,bytes=p.stat().st_size,sha256=sha256_file(p)) for p in folder.iterdir() if p.is_file()])
    migration=OUT/'migration_lab157/recovery.json'
    host=read_json(migration)['actual_host'] if migration.exists() else 'lab158'
    write_json(OUT/'remote_checkpoint_inventory.json',dict(host=host,hostname=socket.gethostname(),checkpoints=inventory,weights_exported_locally=False))
    validation=OUT/'recovery_v1/validation'
    numeric=list((OUT/'recovery_v1').glob('**/final_numeric_state.pt'))
    if numeric:
        write_json(validation/'numeric_state_inventory.json',dict(weights_exported_locally=False,
            files=[dict(path=p.relative_to(ROOT).as_posix(),bytes=p.stat().st_size,sha256=sha256_file(p)) for p in numeric]))
    paths=[]
    for folder in [OUT,PUBLIC,PRIVATE]:
        paths.extend(p for p in folder.rglob('*') if p.is_file() and p not in numeric)
    paths+=[ROOT/'data/splits/p3_formal_v1_freeze.json',ROOT/'configs/p3_formal.yaml',ROOT/'reports/PROGRESS.md']
    paths.extend((ROOT/'reports').glob('P3_FORMAL*.md'))
    recovery_freeze=ROOT/'data/splits/p3_resume_v1_freeze.json'
    if recovery_freeze.exists():paths.append(recovery_freeze)
    for tag in inventory:
        source=checkpoint(tag)/'training_metrics.json'
        if source.exists():
            dest=OUT/'training'/tag/'native_training_metrics.json';dest.write_bytes(source.read_bytes());paths.append(dest)
    paths=sorted(set(paths));write_json(manifest,dict(status=status['status'],protocol_hash=digest(f),
        files=[dict(path=p.relative_to(ROOT).as_posix(),bytes=p.stat().st_size,sha256=sha256_file(p)) for p in paths]))
    with tarfile.open(archive,'w:gz',compresslevel=3) as tar:
        for path in paths+[manifest]:tar.add(path,arcname=path.relative_to(ROOT).as_posix(),recursive=False)
    print(json.dumps(dict(status=status['status'],remote_archive=str(archive),manifest=manifest.relative_to(ROOT).as_posix(),
        bytes=archive.stat().st_size,sha256=sha256_file(archive)),ensure_ascii=False))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--export',action='store_true');a=p.parse_args()
    if a.export:export()
    else:print(json.dumps(observed_status(),ensure_ascii=False))
