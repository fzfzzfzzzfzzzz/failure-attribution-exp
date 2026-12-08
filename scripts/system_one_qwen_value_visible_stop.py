"""Complete the fixed 58 early-stopped Qwen generations outside literal thinking tags."""

import argparse
import json
import re
from pathlib import Path

import system_one_qwen_value_generate as base


PREVIOUS = base.DEST.with_name("online_generate_1536")
OUT = base.DEST.with_name("online_visible_1536")
PRIOR_SHA = "8d0cb2c4a7669edc82798f427b66a5dda6ffb907ea1157ce6cf2ee65c63fc55f"
TAG = re.compile(r"</?think>")
original_jobs = base.jobs
original_freeze = base.freeze


def parse_visible_line(text):
    tags = iter(TAG.finditer(text))
    tag = next(tags, None)
    depth = 0
    for line in base.LINE.finditer(text):
        while tag is not None and tag.start() < line.start():
            depth = depth + 1 if tag.group() == "<think>" else max(0, depth - 1)
            tag = next(tags, None)
        if depth == 0:
            return line.group(1).upper()
    return None


def baseline():
    source = PREVIOUS / "predictions.jsonl"
    if base.file_hash(source) != PRIOR_SHA:
        raise ValueError("Long-budget source changed")
    old = {r["opaque_id"]: r for r in base.rows(source)}
    targets = {qid for qid, r in old.items() if r["stop_reason"] == "answer_line"}
    if len(old) != 384 or len(targets) != 58 or any(parse_visible_line(old[q]["completion"]) for q in targets):
        raise ValueError("Wrong target set or prior visible conclusion")
    return old, targets


def write_design():
    _, targets = baseline()
    OUT.mkdir(parents=True, exist_ok=True)
    body = dict(prior_sha256=PRIOR_SHA, target_rule="Previous stop_reason == answer_line",
                target_count=len(targets), targets=sorted(targets),
                stop="Stop at the first complete canonical line outside unclosed literal <think> tags, EOS, or 1536 total newly generated tokens.")
    path = OUT / "target_ids.json"
    if path.exists():
        if json.loads(path.read_bytes()) != body:
            raise ValueError("Existing design mismatch")
    else:
        base.write_json(path, body)


def selected_jobs(data, tok):
    _, targets = baseline()
    return [group for group in original_jobs(data, tok) if any(r["opaque_id"] in targets for r, _ in group)]


def freeze():
    return {**original_freeze(), "visible_wrapper_sha256": base.file_hash(Path(__file__)),
            "prior_sha256": PRIOR_SHA, "target_ids_sha256": base.file_hash(OUT / "target_ids.json"),
            "stop": "First full canonical line followed by LF and outside nested literal <think>...</think> tags, EOS, or token limit.",
            "decision_at_eos_or_cap": "First canonical line outside tags, including the final line without a newline."}


def collect():
    source, targets = baseline()
    rerun, manifests = {}, []
    original_batches = {}
    for path in sorted(PREVIOUS.glob("shard*.jsonl")):
        for item in base.rows(path):
            key = (item["shard"], item["batch_index"])
            original_batches.setdefault(key, []).append(item["opaque_id"])
    selected = {tuple(batch) for batch in original_batches.values() if targets.intersection(batch)}
    replay_batches = {}
    for sh in range(base.N_SHARDS):
        manifest = json.loads((OUT / f"shard{sh}.json").read_bytes())
        if any(manifest[k] != v for k, v in freeze().items()):
            raise ValueError("Different run settings")
        manifests.append(manifest)
        group = base.rows(OUT / f"shard{sh}.jsonl")
        if [r["opaque_id"] for r in group] != manifest["expected_ids"]:
            raise ValueError("Incomplete physical shard")
        for r in group:
            qid = r["opaque_id"]
            replay_batches.setdefault((sh,r["batch_index"]), []).append(qid)
            before = source[qid]
            if (qid in rerun or r["prompt_ids"] != before["prompt_ids"] or r["prompt"] != before["prompt"]
                    or r["completion_ids"][:len(before["completion_ids"])] != before["completion_ids"]
                    or r["predicted_option"] != parse_visible_line(r["completion"])
                    or r["n_generated_tokens"] > 1536):
                raise ValueError("Prefix, settings, or parse mismatch: " + qid)
            if qid not in targets and (r["completion_ids"] != before["completion_ids"] or
                    r["stop_reason"] != before["stop_reason"] or r["predicted_option"] != before["predicted_option"]):
                raise ValueError("Replay changed a non-target: " + qid)
            rerun[qid] = r
    if not targets.issubset(rerun) or selected != {tuple(batch) for batch in replay_batches.values()}:
        raise ValueError("Missing target or changed batch membership/order")
    out = OUT / "predictions.jsonl"
    with out.open("x", encoding="utf8", newline="\n") as stream:
        for qid, before in source.items():
            rec = rerun[qid] if qid in targets else before
            if rec["predicted_option"] != parse_visible_line(rec["completion"]):
                raise ValueError("Inconsistent merged readout")
            stream.write(json.dumps(rec, ensure_ascii=False) + "\n")
    digest = base.file_hash(out)
    final = {r["opaque_id"]: r for r in base.rows(out)}
    reused = sum(final[k] == source[k] for k in source.keys() - targets)
    if reused != 326:
        raise ValueError("Modified an unselected row")
    base.write_json(OUT / "merge_audit.json", dict(prior_sha256=PRIOR_SHA,predictions_sha256=digest,
        target_count=len(targets),reused_count=reused,target_prefix_matches=len(targets),
        reused_rows_identical=reused,all_fields_reused_without_change=True,
        replayed_in_original_batches=len(rerun),non_target_replays_identical=len(rerun)-len(targets),
        batch_count=len({(r["shard"],r["batch_index"]) for r in rerun.values()})))
    base.write_json(OUT / "manifest.json", dict(**freeze(),records=len(final),predictions_sha256=digest,
        weights_sha256=manifests[0]["weights_sha256"],model_class=manifests[0]["model_class"],
        physical_gpus=[m["physical_gpu"] for m in manifests],
        packages={k:manifests[0][k] for k in ("torch","transformers")},
        timing="Merged output retains original timing for reused rows and new timing for targets; sum the unique batches in shard JSONL to measure new compute.",
        shard_files={p.name:base.file_hash(p) for p in sorted(OUT.glob("shard*.json*"))}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--design", action="store_true")
    parser.add_argument("--collect", action="store_true")
    parser.add_argument("--shard", type=int)
    parser.add_argument("--gpu", type=int)
    args = parser.parse_args()
    base.DEST = OUT
    base.LIMIT = 1536
    base.N_SHARDS = 7
    base.freeze = freeze
    base.jobs = selected_jobs
    base.parse_final_line = parse_visible_line
    if args.design:
        write_design()
    elif args.collect:
        collect()
    elif args.shard is not None and args.gpu is not None:
        base.run(args.shard, args.gpu)
    else:
        parser.error("Supply --design, --collect, or both --shard and --gpu")
