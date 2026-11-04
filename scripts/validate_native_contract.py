"""20 non-test API/tokenization contract checks, explicitly not a model smoke."""
from pathlib import Path
import sys
import yaml
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"src"))
import os
os.environ["HF_HOME"]=str(ROOT/".cache/huggingface")
os.environ["HF_HUB_CACHE"]=str(ROOT/".cache/huggingface/hub")
os.environ["HF_HUB_OFFLINE"]="1"
os.environ.pop("TRANSFORMERS_CACHE",None)
from fa_exp.io import read_json,read_jsonl,write_json,digest
from fa_exp.prompts.build import Encoder,build_request
from fa_exp.security import install_audit_guard
install_audit_guard(ROOT)
from kev.api import SystemOneRequest,to_record
from kev.model import load_tokenizer,encode

cfg=yaml.safe_load((ROOT/"configs/p1_kev_zeroshot.yaml").read_text(encoding="utf-8"))
ids=set(read_json(ROOT/"data/splits/dev.json"))
traces={r["trace_id"]:r for r in read_jsonl(ROOT/"data/processed/traces.jsonl") if r["trace_id"] in ids}
strata={}
for trace_id,t in traces.items():strata.setdefault(t["subset"],[]).append(trace_id)
for group in strata.values():group.sort(key=lambda i:digest([cfg["seed"],i]))
chosen=[]
while len(chosen)<20:
    for key in sorted(strata):
        if strata[key] and len(chosen)<20:chosen.append(strata[key].pop(0))
encoder=Encoder(ROOT/cfg["tokenizer_json"])
tok=load_tokenizer("Qwen/Qwen3.5-4B-Base",revision=cfg["base_revision"])
records=[]
for trace_id in chosen:
    request,info=build_request(traces[trace_id],encoder,cfg)
    rec,_=to_record(SystemOneRequest(**request))
    encoded=encode(tok,rec,max_state=8192,max_branch=8192,strict=True)
    assert len(encoded["ids"])==info["input_tokens"],trace_id
    assert set(request["questions"]["decisive_step"]["criteria"])=={s["step_id"] for s in traces[trace_id]["steps"] if s["candidate"] and s["agent_id"]}
    records.append(dict(trace_id=trace_id,token_count=len(encoded["ids"]),prompt_hash=info["prompt_hash"],truncated=info["truncated"]))
out=dict(status="passed",n=20,model_forward_executed=False,scope="schema/token/candidate contract only, not model smoke or accuracy",records=records)
write_json(ROOT/"results/environment/native_contract20.json",out)
print(out)
