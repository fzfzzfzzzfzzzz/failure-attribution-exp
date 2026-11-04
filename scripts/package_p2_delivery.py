"""Deliver only the completed P2 artifacts, without replacing historical P1 runs."""
from pathlib import Path
import shutil
import sys
import tarfile
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from fa_exp.io import read_json,write_json,sha256_file,digest


def main():
    acceptance=read_json(ROOT/'results/p2_comparison/acceptance.json')
    assert acceptance['status']=='passed_actual_p2_acceptance'
    freeze=read_json(ROOT/'data/splits/p2_protocol_freeze.json')
    shutil.copy2(ROOT/'models/qwen_p2_manifest.json',ROOT/'results/environment/p2_model_manifest.json')
    shutil.copy2(ROOT/'models/qwen_p2_source.json',ROOT/'results/environment/p2_model_source.json')
    write_json(ROOT/'results/p2_comparison/experiment_manifest.json',dict(
        status='completed_actual_p2_and_offline_acceptance',delivery_date='2026-11-05',timezone='Asia/Shanghai',
        host='lab158',physical_gpu=0,protocol_hash=digest(freeze),qwen_revision=freeze['model_revision'],
        p2_source_hash=freeze['p2_source_hash'],p1_source_hash=freeze['p1_source_hash'],
        prediction_records=408,full_test_records_per_model=184,smoke_records_per_model=20,
        synthetic_warmup_records=len(list((ROOT/'results').glob('p2_*_*/warmup.json'))),
        labels_supplied_to_experimental_models=False,test_data_modified=False,
        p2_actor_identity_rule_fixed_before_inference=True,historical_p1_outputs_preserved=True,
        own_model_processes_released=True,fine_tuning=False,p3_p5_executed=False))
    paths=[]
    for folder in (ROOT/'results').glob('p2_*'):
        if folder.is_dir():paths.extend(p for p in folder.rglob('*') if p.is_file())
        elif folder.is_file() and folder.suffix in {'.json','.log'}:paths.append(folder)
    for p in (ROOT/'results/environment').iterdir():
        if p.is_file() and ('p2' in p.name or p.name.startswith(('qwen_','lan_transfer','lan_transport'))):paths.append(p)
    for folder in (ROOT/'data/splits').glob('p2_*'):
        if folder.is_file():paths.append(folder)
        else:paths.extend(p for p in folder.rglob('*') if p.is_file())
    paths += [ROOT/'configs/p2_qwen.yaml',ROOT/'reports/P2_QWEN_COMPARE.md',ROOT/'reports/P2_FAILURE_CASES.md',ROOT/'reports/PROGRESS.md']
    paths=sorted(set(p for p in paths if p.name!='p2_delivery_files.json'))
    manifest=ROOT/'results/p2_delivery_files.json'
    write_json(manifest,dict(files=[dict(path=p.relative_to(ROOT).as_posix(),bytes=p.stat().st_size,sha256=sha256_file(p)) for p in paths]))
    archive=ROOT/'p2-delivery.tar.gz'
    with tarfile.open(archive,'w:gz',compresslevel=6) as tar:
        for p in paths+[manifest]:tar.add(p,arcname=p.relative_to(ROOT).as_posix(),recursive=False)
    print(dict(path=str(archive),files=len(paths)+1,bytes=archive.stat().st_size,sha256=sha256_file(archive)))


if __name__=='__main__':main()
