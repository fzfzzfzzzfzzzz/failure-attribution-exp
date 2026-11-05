"""Measured native System One service for a pinned original or local pilot run."""
import argparse
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import sys
import time
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'src'),str(ROOT/'scripts')]
parser=argparse.ArgumentParser();parser.add_argument('--arm',required=True,choices=['zs_merged_reference','zs_unmerged_matched','pilot_ft_unmerged']);parser.add_argument('--port',type=int,default=8011)
args=parser.parse_args()
os.environ.update(HF_HOME=str(ROOT/'.cache/huggingface'),HF_HUB_CACHE=str(ROOT/'.cache/huggingface/hub'),HF_HUB_OFFLINE='1',
    TRANSFORMERS_OFFLINE='1',TMPDIR=str(ROOT/'.cache/tmp'),OMP_NUM_THREADS='8',KEV_DTYPE='bf16',KEV_BACKEND='torch',
    KEV_FUSED='0',KEV_CUDA_GRAPHS='0',KEV_PREFIX_CACHE='0',KEV_DATE_FACTS='0',KEV_TRUNCATE_STATES='0',KEV_MAX_BATCH='1',
    KEV_MERGE='1' if args.arm=='zs_merged_reference' else '0',KEV_TEMPERATURE='1.0')
(ROOT/'.cache/tmp').mkdir(parents=True,exist_ok=True)
from fa_exp.io import read_json,write_json,sha256_file,digest
from fa_exp.security import install_audit_guard,landlock_read_allowlist,system_read_paths
from p3_common import p3_source_hash
freeze=read_json(ROOT/'data/splits/p3_pilot_freeze.json');assert p3_source_hash()==freeze['p3_source_hash']
source=ROOT/'.cache/huggingface/hub/models--jaredpalmer--kev-4b/snapshots/6cfce5c2fa4b4bd64026336ab649c5ca78857d52'
checkpoint=ROOT/'runs/p3_pilot_v1_pilot' if args.arm=='pilot_ft_unmerged' else source
identity=dict(arm=args.arm,adapter_sha256=sha256_file(checkpoint/'adapter_model.safetensors'),head_sha256=sha256_file(checkpoint/'head.pt'),
    init_revision='6cfce5c2fa4b4bd64026336ab649c5ca78857d52',base_revision='1001bb4d826a52d1f399e183466143f4da7b741b',
    merge=args.arm=='zs_merged_reference',temperature=1.,checkpoint=str(checkpoint.relative_to(ROOT)),p3_source_hash=freeze['p3_source_hash'])
model_id='p3-pilot@'+digest(identity) if args.arm=='pilot_ft_unmerged' else '6cfce5c2fa4b4bd64026336ab649c5ca78857d52'
install_audit_guard(ROOT,allow_subprocess=True)
isolation=landlock_read_allowlist(system_read_paths()+[ROOT/'src',ROOT/'scripts',ROOT/'vendor/kev',ROOT/'.cache',ROOT/'models',checkpoint,
    ROOT/'data/splits/p3_pilot_freeze.json'],required=False)
import torch
import kev.serve as native
torch.manual_seed(42);torch.set_num_threads(8);native.MAX_BATCH=1
original_run=native.Server._run;original_body=native.Server._body


def measured_run(self,encs):
    torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats();started=time.perf_counter()
    result=original_run(self,encs);torch.cuda.synchronize()
    for _,stats in result:stats['measurement']=dict(model_wall_ms=(time.perf_counter()-started)*1000,
        peak_vram_mb=torch.cuda.max_memory_allocated()/2**20,peak_reserved_mb=torch.cuda.max_memory_reserved()/2**20,device='cuda',isolation=isolation)
    return result


def measured_body(self,req,meta,ps,stats):
    body=original_body(self,req,meta,ps,stats);body['measurement']=stats['measurement']
    body['provenance']=dict(model_revision=model_id,checkpoint_identity=identity,wrapper_sha256=sha256_file(Path(__file__)),
        kernel_environment=dict(packages={n:importlib.metadata.version(n) for n in ['torch','transformers','peft','triton']},
            cuda=torch.version.cuda,gpu=torch.cuda.get_device_name(),attention=getattr(self.model.lm.config,'_attn_implementation',None),
            dtype=self.model.dtype,merge=identity['merge'],temperature=1.,fused=False,cuda_graphs=False,prefix_cache=False,isolation=isolation,
            tf32_matmul=torch.backends.cuda.matmul.allow_tf32,tf32_cudnn=torch.backends.cudnn.allow_tf32))
    return body


native.Server._run=measured_run;native.Server._body=measured_body
sys.argv=['kev.serve','--run',str(checkpoint),'--device','cuda','--port',str(args.port)]
print('P3 native service',json.dumps(identity),flush=True)
native.main()
