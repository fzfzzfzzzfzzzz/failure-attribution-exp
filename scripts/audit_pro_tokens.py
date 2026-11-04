"""Full public-input token distribution; no labels or model forwards."""
import collections
from pathlib import Path
import sys
import yaml
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"src"))
from fa_exp.io import read_jsonl,write_json
from fa_exp.data.prepare import distribution
from fa_exp.prompts.build import Encoder,build_request
cfg=yaml.safe_load((ROOT/"configs/p1_kev_zeroshot.yaml").read_text(encoding="utf-8"))
cfg["max_input_tokens"]=10000000  # audit full content; not an inference setting
enc=Encoder(ROOT/cfg["tokenizer_json"])
groups=collections.defaultdict(list)
for n,t in enumerate(read_jsonl(ROOT/"data/processed/traces.jsonl")):
    if t["dataset"]!="who_when_pro":continue
    _,info=build_request(t,enc,cfg)
    groups[t["subset"]].append(info["full_input_tokens"])
    if n%1000==0:print("public token audit",n,flush=True)
result=dict(scope="full public P1 representation before compression; no model forwards",n=sum(map(len,groups.values())),
            overall=distribution(sum(groups.values(),[])),by_framework={k:dict(n=len(v),tokens=distribution(v),over_8192=sum(x>8192 for x in v)) for k,v in groups.items()})
write_json(ROOT/"reports/pro_token_audit.json",result)
print(result)
