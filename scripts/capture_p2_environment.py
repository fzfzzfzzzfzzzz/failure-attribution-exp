"""Record the new host separately from historical P1 evidence; no CUDA context."""
import importlib.metadata
import json
from pathlib import Path
import platform
import subprocess
import sys
ROOT=Path(__file__).resolve().parents[1]
record=dict(hostname=platform.node(),platform=platform.platform(),python=sys.version,root=str(ROOT),packages={})
for name in ['torch','transformers','tokenizers','peft','triton','numpy','pytest','pyyaml']:
    record['packages'][name]=importlib.metadata.version(name)
for key,args in {
    'gpu':['nvidia-smi','--query-gpu=index,uuid,name,driver_version,memory.total,memory.free,utilization.gpu,temperature.gpu,clocks.sm,power.draw','--format=csv'],
    'git':['git','rev-parse','HEAD'],'memory':['free','-h']}.items():
    result=subprocess.run(args,cwd=ROOT,capture_output=True,text=True)
    record[key]=dict(returncode=result.returncode,stdout=result.stdout,stderr=result.stderr)
(ROOT/'results/environment/p2_machine.json').write_text(json.dumps(record,indent=2)+'\n',encoding='utf-8')
print(json.dumps(record,indent=2))
