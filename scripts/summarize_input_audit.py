import collections
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"src"))
from fa_exp.io import read_jsonl,write_json
from fa_exp.data.prepare import distribution

rows=list(read_jsonl(ROOT/"results/p1_ww_locked_v1_dryrun/input_audit.jsonl"))
result=dict(status="input_audit_only_not_model_predictions",n=len(rows),errors=[dict(trace_id=r["trace_id"],error=r["error"]) for r in rows if r["error"]],
            length_buckets=dict(collections.Counter(r["length_bucket"] for r in rows)),
            full_input_tokens=distribution([r["full_input_tokens"] for r in rows]),
            used_input_tokens=distribution([r["input_tokens"] for r in rows]),
            compressed=sum(r["truncated"] for r in rows),selection_strategies=dict(collections.Counter(r["selection_strategy"] for r in rows)),
            excluded=0)
write_json(ROOT/"reports/input_audit.json",result)
print(result)
