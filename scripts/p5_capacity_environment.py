"""Read-only environment and tokenizer inventory; never initializes CUDA."""
import hashlib
import importlib.metadata
import json
from pathlib import Path
import shutil

root=Path(__file__).resolve().parents[1]
packages={}
for name in ('torch','transformers','tokenizers','peft','triton'):
    try:packages[name]=importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:packages[name]=None
paths={
    '4b':root/'.cache/huggingface/hub/models--Qwen--Qwen3.5-4B/snapshots/851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a',
    '9b':root/'.cache/huggingface/hub/models--Qwen--Qwen3.5-9B/snapshots/c202236235762e1c871ad0ccb60c8ee5ba337b9a'}
files={size:{name:hashlib.sha256((path/name).read_bytes()).hexdigest() if (path/name).is_file() else None
             for name in ('tokenizer.json','tokenizer_config.json','chat_template.jinja')} for size,path in paths.items()}
print(json.dumps(dict(packages=packages,tokenizer_files=files,free_bytes=shutil.disk_usage(root).free),indent=2))
