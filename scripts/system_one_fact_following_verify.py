"""Verify the sealed design, live artifacts and exact parity of unchanged original questions."""
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import struct

from system_one_fact_following_freeze import ROOT, OUT, DESIGN, digest, lines, serialize, write


def verify():
    frozen = json.loads((DESIGN/"freeze.json").read_bytes())
    for relative, signature in frozen["sha256"].items():
        assert digest(ROOT/relative) == signature, relative
    public = lines(DESIGN/"public.jsonl")
    pairs = lines(DESIGN/"pairs.jsonl")
    assert all(set(row) == {"opaque_id","evidence","instruction","question_id","candidates"} for row in public)
    assert len(set(row["opaque_id"] for row in public)) == len(public)
    predictions = lines(OUT/"online/predictions.jsonl")
    receipt = json.loads((OUT/"online/complete.json").read_bytes())
    assert receipt["inputs_sha256"] == digest(DESIGN/"public.jsonl")
    assert receipt["predictions_sha256"] == digest(OUT/"online/predictions.jsonl")
    assert receipt["features_sha256"] == digest(OUT/"online/features.pt")
    assert receipt["endpoints"] == len(public) == receipt["backbone_forwards"]
    index = {(r["opaque_id"],r["method"],r["seed"]):r for r in predictions}
    assert len(predictions) == len(index) == 7*len(public)
    options = 0
    for r in predictions:
        values = r["logits"]
        order = r["candidate_ids"]
        assert order[values.index(max(values))] == r["prediction"]
        if r["method"] != "native":
            z = index[r["opaque_id"],"native",None]["logits"]
            fused = [struct.unpack("f",struct.pack("f",a+b))[0] for a,b in zip(z,r["fusion_residual"],strict=True)]
            assert fused == values
        options += len(order)

    previous = lines(ROOT/"results/system_one_candidate_reader_20261203/online/predictions.jsonl")
    old = {(r["qid"],r["branch"],r["seed"]):r for r in previous}
    records = []
    for p in pairs:
        if p["family"] != "source_fact":
            continue
        for method, seeds in (("native",[None]),("shared",[101,211,307]),("candidate",[101,211,307])):
            for seed in seeds:
                a, b = old[p["qid"],method,seed], index[p["original_id"],method,seed]
                assert a["order"] == b["candidate_ids"] and a["tokens"] == b["tokens"]
                delta = max(abs(a["logits"][k] - v) for k,v in zip(a["order"],b["logits"],strict=True))
                records.append(dict(qid=p["qid"], panel=p["panel"], method=method, seed=seed,
                                    max_abs_logit_delta=delta, exact=delta==0, same_top1=a["prediction"]==b["prediction"]))
    audit = OUT/"audit"
    write(audit/"original_parity.jsonl", serialize(records))
    result = dict(endpoints=len(public), forwards=len(public), paired_edits=len(pairs),
                  source_questions=frozen["unique_source_questions"], score_vectors=len(predictions),
                  candidate_scores=options, reconstructed_fused_vectors=sum(r["method"]!="native" for r in predictions),
                  old_original_vectors=len(records), originals_same_top1=sum(r["same_top1"] for r in records),
                  originals_bit_exact=sum(r["exact"] for r in records), max_original_difference=max(r["max_abs_logit_delta"] for r in records),
                  code_sha256=sha256(Path(__file__).read_bytes()).hexdigest())
    write(audit/"verification.json",json.dumps(result,indent=2).encode())
    print(result)


if __name__ == "__main__":
    verify()
