"""Package actual run artifacts for the user's authorized local workspace."""
import hashlib
from pathlib import Path
import sys
import tarfile
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from fa_exp.io import read_json,write_json,sha256_file


def main():
    assert read_json(ROOT/'results/p1_acceptance_verification.json')['status']=='passed_offline_verification'
    state=ROOT/'results/remote_execution_status.json'
    if state.exists() and read_json(state).get('stage')!='completed':
        archived=ROOT/'results/remote_execution_status_before_v2_completion.json'
        if not archived.exists():archived.write_bytes(state.read_bytes())
    write_json(state,dict(stage='completed',pipeline='results/p1_pipeline_status.json',
        acceptance='results/p1_acceptance_verification.json',fine_tuning_executed=False,
        model_service_stopped=True,gpu_release_evidence='results/environment/postrun_gpu.csv',
        previous_interruption_record='results/remote_execution_status_before_v2_completion.json'))
    paths=[]
    for directory in ['results','reports','data/splits']:
        paths.extend(p for p in (ROOT/directory).rglob('*') if p.is_file() and '__pycache__' not in p.parts and p.name not in {'remote_transfer.tar.gz','p1-delivery.tar.gz','delivery_files.json'})
    paths += [ROOT/'configs/p1_selected.yaml',ROOT/'data/processed/step_actor_mapping.jsonl']
    paths=sorted(set(paths))
    manifest=ROOT/'results/delivery_files.json'
    write_json(manifest,dict(files=[dict(path=p.relative_to(ROOT).as_posix(),bytes=p.stat().st_size,sha256=sha256_file(p)) for p in paths]))
    out=ROOT/'p1-delivery.tar.gz'
    with tarfile.open(out,'w:gz',compresslevel=6) as tar:
        for p in paths+[manifest]:tar.add(p,arcname=p.relative_to(ROOT).as_posix(),recursive=False)
    print(dict(path=str(out),bytes=out.stat().st_size,sha256=sha256_file(out)))


if __name__=='__main__':main()
