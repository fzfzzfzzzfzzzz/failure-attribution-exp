"""Pinned, measured, unmerged native System One for a formal checkpoint."""
import argparse
import importlib.metadata
import json
import os
from pathlib import Path
import sys
import time
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'src'),str(ROOT/'scripts')]
from p3f_common import frozen,OUT,INIT,BASE_REV,checkpoint,heldout_gate
from fa_exp.io import sha256_file,digest
from fa_exp.security import install_audit_guard,landlock_read_allowlist,system_read_paths
p=argparse.ArgumentParser();p.add_argument('--tag',required=True);p.add_argument('--split',required=True);a=p.parse_args()
f=frozen();c=f['config'];assert a.split in ['dev',*c['test_splits']]
if a.split!='dev':heldout_gate(a.tag)
ck=INIT if a.tag=='zs_unmerged' else checkpoint(a.tag)
os.environ.update(HF_HOME=str(ROOT/'.cache/huggingface'),HF_HUB_CACHE=str(ROOT/'.cache/huggingface/hub'),HF_HUB_OFFLINE='1',
    TRANSFORMERS_OFFLINE='1',TMPDIR=str(ROOT/'.cache/tmp'),OMP_NUM_THREADS='8',KEV_DTYPE='bf16',KEV_BACKEND='torch',KEV_FUSED='0',
    KEV_CUDA_GRAPHS='0',KEV_PREFIX_CACHE='0',KEV_DATE_FACTS='0',KEV_TRUNCATE_STATES='0',KEV_MAX_BATCH='1',KEV_MERGE='0',KEV_TEMPERATURE='1.0')
identity=dict(tag=a.tag,adapter_sha256=sha256_file(ck/'adapter_model.safetensors'),head_sha256=sha256_file(ck/'head.pt'),
    base_revision=BASE_REV,init_revision=INIT.name,protocol_hash=digest(f),source_hash=f['source_hash'],merge=False,temperature=1.,checkpoint=str(ck.relative_to(ROOT)))
install_audit_guard(ROOT,allow_subprocess=True)
isolation=landlock_read_allowlist(system_read_paths()+[ROOT/'src',ROOT/'scripts',ROOT/'vendor/kev',ROOT/'.cache',ROOT/'models',ck,
    ROOT/'data/splits/p3_formal_v1_freeze.json'],required=True)
import torch
import kev.serve as native
torch.manual_seed(42);torch.set_num_threads(8);native.MAX_BATCH=1
original_run=native.Server._run;original_body=native.Server._body


def measured(self,encs):
    torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats();started=time.perf_counter();result=original_run(self,encs);torch.cuda.synchronize()
    for _,stats in result:stats['measurement']=dict(model_wall_ms=(time.perf_counter()-started)*1000,
        peak_vram_mb=torch.cuda.max_memory_allocated()/2**20,peak_reserved_mb=torch.cuda.max_memory_reserved()/2**20,isolation=isolation,device='cuda')
    return result


def body(self,req,meta,ps,stats):
    result=original_body(self,req,meta,ps,stats);result['measurement']=stats['measurement']
    result['provenance']=dict(model_revision='formal-p3@'+digest(identity),checkpoint_identity=identity,
        kernel_environment=dict(packages={n:importlib.metadata.version(n) for n in ['torch','transformers','peft','triton']},cuda=torch.version.cuda,
            gpu=torch.cuda.get_device_name(),dtype=self.model.dtype,attention=getattr(self.model.lm.config,'_attn_implementation',None),
            merge=False,temperature=self.model.head.temperature,fused=False,cuda_graphs=False,prefix_cache=False,isolation=isolation,
            tf32_matmul=torch.backends.cuda.matmul.allow_tf32,tf32_cudnn=torch.backends.cudnn.allow_tf32))
    return result


native.Server._run=measured;native.Server._body=body
print(json.dumps(identity),flush=True)
sys.argv=['kev.serve','--run',str(ck),'--device','cuda','--port',str(c['service_port'])];native.main()
