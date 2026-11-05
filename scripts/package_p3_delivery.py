"""Package measured pilot artifacts and both checkpoints with per-file hashes."""
from pathlib import Path
import argparse
import shutil
import sys
import tarfile
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from fa_exp.io import read_json,write_json,sha256_file,digest


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--metadata-only',action='store_true');args=parser.parse_args()
    out=ROOT/'results/p3_pilot';acceptance=read_json(out/'acceptance.json')
    assert acceptance['status']=='passed_actual_small_pilot_acceptance'
    freeze=read_json(ROOT/'data/splits/p3_pilot_freeze.json')
    for kind in ['smoke','pilot']:
        source=ROOT/f'runs/p3_pilot_v1_{kind}';target=out/f'checkpoints/{kind}';target.mkdir(parents=True,exist_ok=True)
        for p in source.rglob('*'):
            if not p.is_file():continue
            dest=target/p.relative_to(source);dest.parent.mkdir(parents=True,exist_ok=True)
            if dest.exists():assert sha256_file(dest)==sha256_file(p)
            else:shutil.copy2(p,dest)
    write_json(out/'experiment_manifest.json',dict(status='completed_actual_small_pilot_and_offline_acceptance',
        host='lab158',physical_gpu=0,protocol_hash=digest(freeze),p3_source_hash=freeze['p3_source_hash'],
        training_git_commit=(out/'training_source_commit.txt').read_text().strip(),
        continuation_git_commit=(out/'continuation_source_commit.txt').read_text().strip(),
        original_data_manifest_sha256=freeze['original_frozen_manifest_sha256'],seed=42,
        kev_upstream_commit='2074cc44256200bb37540103fa4572901faa10f3',
        kev_init_revision='6cfce5c2fa4b4bd64026336ab649c5ca78857d52',base_revision='1001bb4d826a52d1f399e183466143f4da7b741b',
        smoke_train_records=8,pilot_train_records=128,dev_predictions=420,synthetic_warmups=3,
        full_p3_completed=False,heldout_predictions=0,p4_p5_executed=False,original_test_data_modified=False,
        labels_supplied_to_model_token_input=False,supervised_targets_only=True,own_model_processes_released=True,
        original_completed_phases_preserved_after_telemetry_stop=True))
    paths=[]
    for directory in ['results/p3_pilot','data/processed/p3_pilot','data/private_labels/p3_pilot']:
        paths.extend(p for p in (ROOT/directory).rglob('*') if p.is_file())
    paths.extend(p for p in (ROOT/'results/environment').glob('*p3*') if p.is_file())
    paths.extend(p for p in (ROOT/'data/splits').glob('p3*') if p.is_file())
    paths.extend(p for p in (ROOT/'reports').glob('P3*') if p.is_file())
    paths += [ROOT/'configs/p3_pilot.yaml',ROOT/'configs/p3_finetune.yaml',ROOT/'reports/PROGRESS.md']
    if args.metadata_only:
        full_manifest=read_json(ROOT/'results/p3_delivery_files.json')
        inventory=out/'remote_checkpoint_inventory.json'
        write_json(inventory,dict(host='lab158',project=str(ROOT),full_archive='results/p3-delivery.tar.gz',
            full_archive_sha256=sha256_file(ROOT/'results/p3-delivery.tar.gz'),
            files=[f for f in full_manifest['files'] if f['path'].startswith('results/p3_pilot/checkpoints/')]))
        paths=[p for p in paths if 'checkpoints' not in p.relative_to(ROOT).parts or p.name in {'training_metrics.json','adapter_config.json'}]+[inventory]
    manifest=ROOT/('results/p3_metadata_delivery_files.json' if args.metadata_only else 'results/p3_delivery_files.json');paths=sorted(set(paths))
    write_json(manifest,dict(files=[dict(path=p.relative_to(ROOT).as_posix(),bytes=p.stat().st_size,sha256=sha256_file(p)) for p in paths]))
    archive=ROOT/('results/p3-metadata-delivery.tar.gz' if args.metadata_only else 'results/p3-delivery.tar.gz')
    with tarfile.open(archive,'w:gz',compresslevel=3) as tar:
        for p in paths+[manifest]:tar.add(p,arcname=p.relative_to(ROOT).as_posix(),recursive=False)
    print(dict(path=str(archive),files=len(paths)+1,bytes=archive.stat().st_size,sha256=sha256_file(archive)))


if __name__=='__main__':main()
