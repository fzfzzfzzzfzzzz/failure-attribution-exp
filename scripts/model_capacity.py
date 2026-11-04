"""Static parameter storage audit, not an inference/memory benchmark."""
import collections
import json
from pathlib import Path
import struct
import math
ROOT=Path(__file__).resolve().parents[1]
base=ROOT/".cache/huggingface/hub/models--Qwen--Qwen3.5-4B-Base/snapshots/1001bb4d826a52d1f399e183466143f4da7b741b"
counts=collections.Counter();bytes_=collections.Counter()
for path in base.glob("*.safetensors"):
    with path.open("rb") as f:
        length=struct.unpack("<Q",f.read(8))[0]
        header=json.loads(f.read(length))
    for key,t in header.items():
        if key=="__metadata__":continue
        group="text" if key.startswith("model.language_model") or key.startswith("model.embed_tokens") or "language_model" in key else key.split('.')[0]+"."+key.split('.')[1]
        counts[group]+=math.prod(t["shape"])
        bytes_[group]+=t["data_offsets"][1]-t["data_offsets"][0]
result=dict(status="static_storage_only",parameter_counts=dict(counts),serialized_bytes=dict(bytes_),
            note="This is stored tensor size, not measured GPU memory. Kev drops the vision/LM heads and adds its decision head and adapter.")
(ROOT/"reports/model_capacity.json").write_text(json.dumps(result,indent=2),encoding="utf-8")
print(json.dumps(result,indent=2))
