"""Verify physical shards against public prompts before publishing the complete run."""
import hashlib
import json
import math

from qwen_base_candidate_flip import OUT, REVISION, ROOT, file_hash, render, rows


def main():
    source=OUT/"public_cases.jsonl"
    cases={r["trace_id"]:r for r in rows(source)}
    records={}
    expected={}
    dest=OUT/"qwen"
    for shard in range(3):
        manifest=json.loads((dest/f"manifest{shard}.json").read_text(encoding="utf8"))
        check_script=file_hash(ROOT/"scripts/qwen_base_candidate_flip.py")
        if not (manifest["public_sha256"]==file_hash(source) and manifest["revision"]==REVISION
                and manifest["script_sha256"]==check_script and manifest["dtype"]=="torch.bfloat16"
                and manifest["model_class"]=="Qwen3_5ForConditionalGeneration"):
            raise ValueError("Inconsistent model or prompt identity")
        if shard==0:
            expected=manifest["weight_sha256"]
        if expected!=manifest["weight_sha256"]:
            raise ValueError("Replica weight mismatch")
        for row in rows(dest/f"shard{shard}.jsonl"):
            key=(row["trace_id"],row["mapping"],row["menu"])
            if key in records:
                raise ValueError(f"Duplicate {key}")
            case=cases[key[0]]
            text=render(case,key[2],row["step_to_code"])
            opts=list(case[key[2]+"_criteria"])
            letters="ABCDEFGHIJKLMNOPQRSTUVWXYZ"[:len(case["full_criteria"])]
            if key[1]=="reverse":
                letters=letters[::-1]
            assert row["step_to_code"]==dict(zip(case["full_criteria"],letters))
            assert hashlib.sha256(text.encode()).hexdigest()==row["prompt_sha256"]
            assert all(list(row[v])==opts for v in ("logits","vocabulary_logprobs","probabilities","native_token_ids"))
            assert row["choice"]==max(row["logits"],key=row["logits"].get)
            assert abs(sum(row["probabilities"].values())-1)<1e-5
            logits=row["logits"];high=max(logits.values());z=sum(math.exp(x-high) for x in logits.values())
            assert all(abs(math.exp(x-high)/z-row["probabilities"][s])<2e-6 for s,x in logits.items())
            records[key]=row
    wanted={(tid,m,s) for tid in cases for m in ("forward","reverse") for s in ("full","reduced")}
    if set(records)!=wanted:
        raise ValueError("Incomplete cross product")
    path=dest/"predictions.jsonl"
    tmp=dest/"predictions.partial"
    tmp.write_text("".join(json.dumps(records[k],ensure_ascii=False)+"\n" for k in sorted(wanted)),encoding="utf8")
    tmp.replace(path)
    status=dict(traces=len(cases),requests=len(records),status="passed",model_revision=REVISION,
                pub_sha256=file_hash(source),results_sha256=file_hash(path),max_tokens=max(r["input_tokens"] for r in records.values()),
                sum_tokens=sum(r["input_tokens"] for r in records.values()),weight_sha256=expected)
    (dest/"audit.json").write_text(json.dumps(status,indent=2),encoding="utf8")
    print(json.dumps(status,indent=2))


if __name__=="__main__":
    main()
