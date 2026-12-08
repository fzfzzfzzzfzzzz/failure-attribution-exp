"""Verify Laya predictions against the data freeze, probabilities and label-audit sensitivity."""
import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
from statistics import median

from system_one_math_data import OUT as DATA, ROOT, checksum, freeze, read_rows


FLAGGED = {
    "AQuA-RAT/65/original":"4 letters generate 4+6=10 codes. Source selects the number of codes.",
    "TAL-SCQ5K-EN/f70d4790f3924952a1f720e5b08d8a2a/original":
        "65(n+3)=80n gives n=13, the following June; no option is June.",
}
AMBIGUOUS="MathQA/57/original"


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--set",choices=("compact","core","native_options"),required=True)
    ap.add_argument("--weights",type=Path,required=True)
    args=ap.parse_args()
    if args.set=="native_options":
        from transformers import AutoTokenizer
        from system_one_math_laya import full_input, runtime
        from system_one_math_run import INSTRUCTION
        runtime()
        tok=AutoTokenizer.from_pretrained(str(args.weights/"tokenizer"),local_files_only=True)
        run=ROOT/"results/system_one_math_20261203/new/laya_native_options"
        raw=read_rows(run/"predictions.jsonl")
        assert checksum(run/"predictions.jsonl")==json.loads((run/"complete.json").read_bytes())["sha256"]
        observed={r["item_id"]:r["ids_sha256"] for r in raw}
        source=DATA/"native_options_exploratory.jsonl"
        evidence=[]
        for q in read_rows(source):
            seq,n,full=full_input(tok,q["question"],INSTRUCTION,q["choices"])
            token_digest=hashlib.sha256(json.dumps(seq).encode()).hexdigest()
            assert full and n==len(seq) and token_digest==observed[q["item_id"]]
            evidence.append(dict(item_id=q["item_id"],full_input_tokens=n,ids_sha256=token_digest))
        assert len(evidence)==len(raw)==len(observed)==36
        freeze(DATA/"laya_native_options_eligibility.json",dict(passed=len(raw),source_sha256=checksum(source),items=evidence))
        print("All 36 actual forward-pass input sequences matched complete frozen requests.")
        return
    run=ROOT/"results/system_one_math_20261203/new/laya"
    eligibility=json.loads((DATA/"laya_eligibility.json").read_text(encoding="utf8"))[args.set]
    source=read_rows(DATA/(args.set+".jsonl"))
    rejected={r["item_id"] for r in eligibility["rejected"]}
    expected={r["item_id"]:r for r in source if r["item_id"] not in rejected}
    if args.set=="core":
        marker=json.loads((run/"complete.json").read_bytes())
        assert marker["sha256"]==checksum(run/"predictions.jsonl")
    seen=set();actual=[]
    with (run/"predictions.jsonl").open(encoding="utf8") as f:
        for line in f:
            r=json.loads(line)
            if r["item_id"] not in expected:
                continue
            assert r["item_id"] not in seen
            seen.add(r["item_id"])
            assert all(r[k]==v for k,v in expected[r["item_id"]].items())
            p=r["probs"];z=r["option_logits"];t=r["temperature"]
            weights=[math.exp((x-max(z))/t) for x in z]
            assert all(math.isclose(val,w/sum(weights),abs_tol=1e-9) for val,w in zip(p,weights,strict=True))
            assert r["pred"]==p.index(max(p)) and len(p)==len(r["choices"])
            assert r["output_tokens"]==0 and r["input_tokens"]<=512
            actual.append(r)
            if seen==expected.keys():
                break
    assert len(actual)==eligibility["eligible"]==len(expected)
    if args.set=="compact":
        freeze(run/"compact.jsonl",actual)
    def performance(items):
        return dict(correct=sum(r["pred"]==r["gold"] for r in items),n=len(items))
    orig=[r for r in actual if r["group"]=="native_math" and r["variant"]=="original"]
    by_bench={b:performance([r for r in orig if r["benchmark"]==b]) for b in sorted({r["benchmark"] for r in orig})}
    weights=args.weights/"model.safetensors"
    with weights.open("rb") as f:
        weights_sha=hashlib.file_digest(f,"sha256").hexdigest()
    assert weights_sha=="891102d372688fc2a094dac56a384bc537b87c63f21f9f3dac0be2b7cbc8d86c"
    result=dict(set=args.set,coverage=f"{len(actual)}/{len(source)}",
                by_benchmark=by_bench,official_key=performance(orig),
                remove_two=performance([r for r in orig if r["item_id"] not in FLAGGED]),
                remove_two_and_one_ambiguous=performance([r for r in orig if r["item_id"] not in {*FLAGGED,AMBIGUOUS}]),
                flagged=FLAGGED,ambiguous=AMBIGUOUS,weights_sha256=weights_sha,
                revision=args.weights.name,adapter_sha256=checksum(ROOT/"scripts/system_one_math_laya.py"),
                smoke_load_seconds=json.loads((run/"smoke.json").read_bytes())["load_seconds"],
                precision="official Laya CPU FP32; four intra-op threads",batch_size=1,
                latency_scope="warm full predict call incl. tokenizer, native inference and output decoding/verification",
                warm_median_ms=median(r["latency_ms"] for r in actual),runtime="laya==0.3.21",
                eligibility_exclusions=eligibility["excluded_by_benchmark"])
    freeze(run/(args.set+"_audit.json"),result)
    print(json.dumps(result,ensure_ascii=True))


if __name__=="__main__":
    main()
