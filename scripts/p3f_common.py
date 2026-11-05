"""Frozen formal-P3 identities; the pilot and P1/P2 source stay untouched."""
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'src'),str(ROOT/'scripts')]
from fa_exp.io import read_json,sha256_file,digest
from p3_common import joint_targets,training_record

OUT=ROOT/'results/p3_formal_v1'
FREEZE=ROOT/'data/splits/p3_formal_v1_freeze.json'
PUBLIC=ROOT/'data/processed/p3_formal_v1'
PRIVATE=ROOT/'data/private_labels/p3_formal_v1'
INIT=ROOT/'.cache/huggingface/hub/models--jaredpalmer--kev-4b/snapshots/6cfce5c2fa4b4bd64026336ab649c5ca78857d52'
BASE_REV='1001bb4d826a52d1f399e183466143f4da7b741b'
CODE=['p3f_common.py','p3f_prepare.py','p3f_contract.py','p3f_train.py','p3f_serve.py','p3f_worker.py','p3f_run.py','p3f_score.py']
DEPS=['p3_common.py','prepare_p3_pilot.py','train_p3_native.py','run_p2.py','p2_common.py']


def source_hash():return digest({n:sha256_file(ROOT/'scripts'/n) for n in CODE+DEPS})


def frozen():
    f=read_json(FREEZE);assert source_hash()==f['source_hash'],'formal source changed after freeze'
    return f


def run_tag(lr,seed):return f'lr{lr:.0e}'.replace('e-0','e-')+f'_s{seed}'


def checkpoint(tag):
    assert tag in {run_tag(lr,s) for lr in [1e-5,2e-5] for s in [42,43,44]}
    return ROOT/'runs'/('p3_formal_v1_'+tag)


def heldout_gate(tag):
    selection=read_json(OUT/'selection.json');gate=read_json(OUT/'heldout_gate.json')
    assert gate['selection_sha256']==sha256_file(OUT/'selection.json')
    assert gate['protocol_hash']==digest(frozen())
    assert tag=='zs_unmerged' or tag in selection['selected_tags']
    for t,weights in selection['checkpoints'].items():
        assert sha256_file(checkpoint(t)/'adapter_model.safetensors')==weights['adapter_sha256']
        assert sha256_file(checkpoint(t)/'head.pt')==weights['head_sha256']
    return selection
