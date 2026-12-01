"""Check the closest FP32 Kev decisions against alternate full-context attention layouts."""
import argparse
import fcntl
import json
import os
import subprocess
import sys

from who_dev_native_precision_run import (
    BASE, DATA, OUT, PREV, PREV_HASH, REVISION, ROOT, bounded_attention,
    digest, get_query, read_jsonl, score, write_json,
)


def ranking(logits):
    first, second, *_ = sorted(logits, key=logits.get, reverse=True)
    return dict(first=first, second=second, margin=logits[first]-logits[second])


def compare(baseline, alternative):
    assert baseline["logits"].keys() == alternative["logits"].keys()
    order = ranking(alternative["logits"])
    assert order["first"] == alternative["choice"]
    return dict(**order, same_choice=baseline["choice"] == alternative["choice"],
                max_logit_delta=max(abs(v-alternative["logits"][k]) for k, v in baseline["logits"].items()),
                logits=alternative["logits"])


def run(gpu):
    cache = ROOT/".cache/huggingface"
    os.environ.update(CUDA_VISIBLE_DEVICES=str(gpu), HF_HOME=str(cache), HF_HUB_CACHE=str(cache/"hub"),
                      HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", OMP_NUM_THREADS="2",
                      KEV_BACKEND="torch", KEV_ATTN="sdpa", KEV_DTYPE="fp32", KEV_MERGE="0",
                      KEV_FUSED="0", KEV_CUDA_GRAPHS="0", KEV_TEMPERATURE="1.0", KEV_MAX_BATCH="1",
                      KEV_PREFIX_CACHE="0", KEV_DATE_FACTS="0", KEV_TRUNCATE_STATES="0")
    sys.path.insert(0, str(ROOT/"vendor/kev"))
    import torch
    from kev.checkpoint import Checkpoint, LoadOptions

    manifest = json.loads((OUT/"inference_manifest.json").read_text())
    assert manifest["previous_sha256"] == digest(PREV) == PREV_HASH
    predicted = OUT/"predictions.jsonl"
    assert manifest["predictions_sha256"] == digest(predicted) and manifest["requests_sha256"] == digest(DATA)
    requests = {r["sample_id"]: r for r in read_jsonl(DATA)}
    previous = {r["sample_id"]: r for r in read_jsonl(PREV)}
    predictions = {r["sample_id"]: r for r in read_jsonl(predicted)}
    assert len(predictions) == manifest["rows"] and requests.keys() == predictions.keys()
    tie_ids = {k for k, r in predictions.items() if len(r["logits"]) >= 2 and ranking(r["logits"])["margin"] < .002}
    dense_ids = {k for k, r in manifest["checks"].items() if r["tokens"] in (3449,4699)}
    assert {predictions[k]["tokens"] for k in dense_ids} == {3449,4699}
    torch.set_num_threads(2)
    torch.manual_seed(42)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    ck = Checkpoint(str(cache/"hub/models--jaredpalmer--kev-4b/snapshots"/REVISION))
    assert ck.meta.base_revision == BASE
    rows = []
    with (ROOT/f".cache/p2_gpu{gpu}.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        free_mib = int(subprocess.check_output(["nvidia-smi", "-i", str(gpu),
                       "--query-gpu=memory.free", "--format=csv,noheader,nounits"],text=True).strip())
        assert free_mib > 20500
        tok, model = ck.load("cuda", LoadOptions.from_env())
        assert model.dtype == "float32" and not model.training
        assert {p.dtype for p in model.parameters()} == {torch.float32}
        with torch.inference_mode():
            for k in sorted(tie_ids | dense_ids, key=lambda k: predictions[k]["tokens"]):
                r, base = requests[k], predictions[k]
                q, meta = get_query(tok, model, r, previous[k])
                def evaluate(**attention):
                    with bounded_attention(**attention):
                        prefix = model.prefix(q)
                        return score(model, q, meta, r["question_id"], prefix)
                fresh = evaluate()
                assert all(base[field] == value for field, value in fresh.items())
                alt = evaluate(limit=0, block=173)
                result = dict(sample_id=k, question_id=r["question_id"], tokens=base["tokens"],
                              state_tokens=base["state_tokens"], within_margin_threshold=k in tie_ids,
                              baseline=ranking(base["logits"]), baseline_replay_exact=True,
                              query_blocks_173=compare(base, alt))
                if k in dense_ids:
                    result["unmodified_dense"] = compare(base, evaluate(limit=99999))
                    result["individual_heads"] = compare(base, evaluate(limit=0, block=0))
                rows.append(result)
                print(k, result["baseline"]["first"], result["query_blocks_173"]["first"], flush=True)
    write_json(OUT/"near_ties_validation.json",
               dict(predictions_sha256=digest(predicted), requests_sha256=digest(DATA),
                    previous_sha256=PREV_HASH, checkpoint=REVISION, base=BASE, precision="float32",
                    tf32=False, threshold_logit_margin=.002, query_block_size=173,
                    original_menus=len(predictions), near_ties=len(tie_ids), dense_probes=len(dense_ids),
                    rows=rows))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu", type=int, required=True)
    run(parser.parse_args().gpu)
