"""Verify and join six blind generation shards on the D1-D3 recovery reference subset."""
from collections import Counter
import hashlib
import json
from pathlib import Path

from system_one_lm_baselines import BASE, codes, lines, parse_answer, render, sha


def main():
    from transformers import AutoTokenizer
    root=Path(__file__).resolve().parents[1]
    data=root/"results/system_one_d123_20261202"
    out=data/"reference"
    public=data/"reference_public.jsonl"
    panel={(r["dataset"],r["qid"]):r for r in lines(public)}
    assert len(panel)==96 and sha(public)=="4b69baf28a174ccff692ceb74f9a091404f28018ef8a3eab99608d523d5b2dac"
    tokenizer_dir=root/".cache/huggingface/hub/models--Qwen--Qwen3.5-4B-Base/snapshots"/BASE
    tok=AutoTokenizer.from_pretrained(tokenizer_dir,local_files_only=True)
    joined={}
    datasets={}
    files={}
    for i in range(6):
        path=out/f"reference_{i}.jsonl"
        meta=json.loads(path.with_suffix(".meta.json").read_bytes())
        assert meta["script_sha256"]==sha(root/"scripts/system_one_lm_long.py")
        assert meta["baseline_sha256"]==sha(root/"scripts/system_one_lm_baselines.py")
        assert meta["panel_sha256"]==sha(public) and meta["base"]==BASE and meta["max_new_tokens"]==1536
        assert meta["shard"]==i and meta["shards"]==6
        files[path.name]=sha(path)
        for r in lines(path):
            key=(r["dataset"],r["qid"])
            item=panel[key]
            assert key not in joined and r["method"]=="E2-long" and r["max_new_tokens"]==1536
            assert r["letter_to_id"]==codes(item) and r["prompt_sha256"]==hashlib.sha256(render(item).encode()).hexdigest()
            assert tok.decode(r["completion_ids"],skip_special_tokens=True)==r["completion"]
            assert len(r["completion_ids"])==r["output_tokens"] and parse_answer(r["completion"],item)==(r["prediction"],r["extraction"])
            joined[key]=r
            counts=datasets.setdefault(r["dataset"],Counter())
            counts["total"]+=1; counts["invalid"]+=r["prediction"] is None
            counts["capped"]+=not r["ended_with_eos"]; counts["tokens"]+=r["output_tokens"]
    assert set(joined)==set(panel)
    assert all(counts["total"]==32 for counts in datasets.values()) and len(datasets)==3
    merged=out/"predictions.jsonl"
    stream="".join(json.dumps(joined[k],ensure_ascii=False,allow_nan=False)+"\n" for k in panel).encode()
    if merged.exists():
        assert merged.read_bytes()==stream
    else:
        with merged.open("xb") as f:
            f.write(stream)
    audit=dict(n=len(panel),datasets=datasets,source_sha256=files,public_sha256=sha(public),output_sha256=sha(merged),
               parser_verified=len(panel),tokenizer_decode_verified=len(panel),gold_read=False)
    (out/"verification.json").write_text(json.dumps(audit,indent=2)+"\n",encoding="utf8")


if __name__=="__main__":
    main()
