"""Register recovery code and train-only validation; archive the known failed run."""
import argparse
import datetime
import json
import os
from pathlib import Path
import shutil
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'src'),str(ROOT/'scripts')]
from p3r_common import RECOVERY, FREEZE, code_hash, validation_passed
from p3r_io import NATIVE_SHA
from p3f_common import frozen, OUT, PRIVATE, checkpoint
from fa_exp.io import read_json, read_jsonl, write_json, write_jsonl, sha256_file, digest


def prepare():
    f=frozen();assert not FREEZE.exists(), 'recovery execution registration is immutable'
    assert sha256_file(ROOT/'vendor/kev/kev/train.py')==NATIVE_SHA
    assert not (OUT/'heldout_gate.json').exists()
    rows=list(read_jsonl(PRIVATE/'train1181.jsonl'));assert [r['_meta']['id'] for r in rows]==f['splits']['train']
    assert sha256_file(PRIVATE/'train1181.jsonl')==f['train_sha256']
    audit={r['trace_id']:r for r in read_jsonl(OUT/'input_audit.jsonl') if r['split']=='train'}
    selected=[];used=set()
    # Exercise a full-budget request, multi-positive loss, all four frameworks,
    # and the short final accumulation group; never read held-out labels.
    long=max(rows,key=lambda r:audit[r['_meta']['id']]['input_tokens'])
    selected.append(long);used.add(long['_meta']['id'])
    multi=next(r for r in rows if len(r['questions']['decisive_step']['target'])>1 and r['_meta']['id'] not in used)
    selected.append(multi);used.add(multi['_meta']['id'])
    frameworks=sorted({audit[r['_meta']['id']]['subset'] for r in rows})
    pools={s:sorted([r for r in rows if audit[r['_meta']['id']]['subset']==s],key=lambda r:(audit[r['_meta']['id']]['input_tokens'],r['_meta']['id'])) for s in frameworks}
    while len(selected)<17:
        for s in frameworks:
            r=next(r for r in pools[s] if r['_meta']['id'] not in used)
            selected.append(r);used.add(r['_meta']['id'])
            if len(selected)==17:break
    data=PRIVATE/'resume_validation17.jsonl';assert not data.exists()
    write_jsonl(data,selected)
    result=dict(status='registered_recovery_io_only_before_validation',scientific_protocol_hash=digest(f),
        recovery_revision=3,previous_attempts=['recovery_v1/attempt00_before_orphan_fix','recovery_v1/attempt01_native_nondeterminism'],
        recovery_source_hash=code_hash(),native_train_sha256=NATIVE_SHA,
        validation_ids=[r['_meta']['id'] for r in selected],validation_data_sha256=sha256_file(data),
        validation_input_tokens=[audit[r['_meta']['id']]['input_tokens'] for r in selected],
        validation_arms=['unmodified_native_continuous','snapshot_continuous','two_process_interruptions'],
        acceptance='bitwise_equal_parameters_buffers_optimizer_scheduler_rng_and_losses',
        validation_only_runtime='deterministic_algorithms+cudnn_deterministic+cublas4096:8; native CUDA cumsum retained',
        formal_runtime_controls_unchanged=True,
        optimizer_step_interval=10,first_and_last_step_saved=True,retained_states=2,
        preserve_original_scientific_freeze=True,private_test_labels_read=False,
        registered_utc=datetime.datetime.now(datetime.timezone.utc).isoformat())
    write_json(FREEZE,result);print(json.dumps(result,indent=2))


def archive():
    validation_passed();assert not (OUT/'heldout_gate.json').exists()
    status=read_json(OUT/'status.json')
    assert status['status']=='stopped_with_error' and status['phase']=='train/lr1e-5_s43'
    assert not read_json(OUT/'gpu_after.json')['own_live_children']
    good=read_json(OUT/'training/lr1e-5_s42/completed.json');good_ck=checkpoint('lr1e-5_s42')
    for name,key in [('adapter_model.safetensors','adapter_sha256'),('head.pt','head_sha256')]:
        assert sha256_file(good_ck/name)==good[key]
    failed=checkpoint('lr1e-5_s43');log=OUT/'training/lr1e-5_s43'
    assert {p.name for p in failed.iterdir()}=={'training_config.json'}
    assert not (log/'completed.json').exists()
    assert len(list(read_jsonl(log/'loss.jsonl')))==996
    assert not (OUT/'evaluation/lr1e-5_s43').exists()
    target=RECOVERY/'failed_seed43_20261106';assert not target.exists();target.mkdir(parents=True)
    inventory=[]
    for folder in [failed,log]:
        for p in folder.rglob('*'):
            if p.is_file():inventory.append(dict(original_path=p.relative_to(ROOT).as_posix(),bytes=p.stat().st_size,sha256=sha256_file(p)))
    for source,dest in [(failed,target/'checkpoint'),(log,target/'training')]:
        assert source.resolve().is_relative_to(ROOT.resolve()) and dest.resolve().is_relative_to(ROOT.resolve())
        os.replace(source,dest)
    for name in ['status.json','launch.json','supervisor.log','gpu_before.json','gpu_after.json']:
        shutil.copy2(OUT/name,target/name)
    result=dict(status='archived_failed_seed43_without_checkpoint',files=inventory,
        original_failure_status=status,restart_seed43_from_original_initialization=True,
        seed42_reused_adapter_sha256=good['adapter_sha256'],seed42_reused_head_sha256=good['head_sha256'],
        scientific_protocol_hash=digest(frozen()),archived_utc=datetime.datetime.now(datetime.timezone.utc).isoformat())
    write_json(target/'archive_manifest.json',result);print(json.dumps(result))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['prepare','archive']);a=p.parse_args()
    prepare() if a.mode=='prepare' else archive()
