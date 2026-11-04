"""Order-sensitive hashes of saved public HTTP requests; never edits predictions.

The initial prompt_hash sorted object keys, so it is insensitive to criterion
insertion order. Preserve that legacy field and provide exact body SHA256 here.
"""
import hashlib
import json
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"src"))
from fa_exp.io import read_json,read_jsonl,write_json,write_jsonl


def main():
    status=read_json(ROOT/"results/p1_pipeline_status.json")
    if status.get("status")!="completed":raise RuntimeError("actual P1 pipeline is not complete")
    version=status["primary_version"]
    baseline_states={};supplement_checks={}
    for order in [None,42,43]:
        out=ROOT/(f"results/p1_ww_locked_{version}"+(f"_order{order}" if order is not None else ""))
        manifests=[]
        rows=list(read_jsonl(out/"predictions.jsonl"))
        for row in rows:
            for i,rr in enumerate(row["request_records"],1):
                path=out/"requests"/f"{row['trace_id']}-{i}.json"
                request=read_json(path)
                # This is exactly the JSON serialization used by KevSystemOne.
                body=json.dumps(request,ensure_ascii=False).encode()
                state_hash=hashlib.sha256(request["state"].encode()).hexdigest()
                actual_order=list(request["questions"]["decisive_step"]["criteria"])
                assert actual_order==rr["candidate_order"]
                if order is None:baseline_states[(row['trace_id'],i)]=state_hash
                else:assert baseline_states[(row['trace_id'],i)]==state_hash,"public state changed across candidate orders"
                manifests.append(dict(trace_id=row["trace_id"],request_number=i,
                    request_body_sha256=hashlib.sha256(body).hexdigest(),state_sha256=state_hash,
                    candidate_order=actual_order,legacy_prompt_content_hash=rr["prompt_hash"],
                    reconstruction="json.dumps(saved_request, ensure_ascii=False).encode('utf-8')"))
        write_jsonl(out/"request_manifest.jsonl",manifests)
        supplement_checks[str(order)]=dict(n=len(manifests),state_identical_to_primary=True)
    write_json(ROOT/"results/p1_request_provenance_audit.json",dict(status="passed",orders=supplement_checks,
        note="Legacy prompt_hash sorts dictionary keys and cannot distinguish option order. request_manifest.jsonl records order-sensitive exact HTTP-body hashes without changing any prediction or model input."))
    print(supplement_checks)


if __name__=="__main__":main()
