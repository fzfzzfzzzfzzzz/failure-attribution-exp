"""Prepare the full-text, 8K original Who&When cohort for the frozen deletion protocol."""

from collections import Counter
from functools import lru_cache
import hashlib
import json
from pathlib import Path

from fa_exp.io import digest, read_json, read_jsonl, sha256_file
from fa_exp.prompts.build import Encoder, INSTRUCTIONS
from kev_deletion_design_check import FILLERS, make_variants
from kev_deletion_dev_sample import SEED, order
from kev_deletion_pilot_infer import check_input, expected_calls
from kev_deletion_pilot_prepare import as_jsonl
from kev_recursive_full_run import complete_state
from p2_common import body_hash


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/kev_original_8k_deletion"


def save(name, data):
    path = OUT / name
    if path.is_file():
        if path.read_bytes() != data:
            raise ValueError(f"Existing inputs differ: {path}")
    else:
        with path.open("xb") as handle:
            handle.write(data)
    return hashlib.sha256(data).hexdigest()


def prepare():
    freeze = read_json(ROOT / "data/splits/p3_formal_v1_freeze.json")
    ids = freeze["splits"]["ww_locked"]
    assert ids == read_json(ROOT / "data/splits/ww_locked.json") and len(set(ids)) == 184
    audits = list(read_jsonl(ROOT / "results/p3_formal_v1/input_audit.jsonl"))
    assert digest(audits) == freeze["input_audit_hash"]
    audit = {r["trace_id"]: r for r in audits if r["split"] == "ww_locked"}
    assert set(audit) == set(ids)
    traces = {r["trace_id"]: r for r in read_jsonl(ROOT / "data/processed/traces.jsonl") if r["trace_id"] in audit}
    labels = {r["trace_id"]: r["gold_step_ids"] for r in read_jsonl(ROOT / "data/private_labels/labels.jsonl")
              if r["trace_id"] in audit}
    archived = {r["trace_id"]: r for r in read_jsonl(ROOT / "results/p2_kev_ww_locked/scored_predictions.jsonl")}
    assert set(archived) == set(labels) == set(traces) == set(ids)
    encoder = Encoder(ROOT / freeze["prompt_config"]["tokenizer_json"])

    @lru_cache(maxsize=None)
    def span(key, text):
        return tuple(encoder.ids(f"{key}: {text}" if text else key))

    inputs, answers, sample = [], [], []
    for tid in ids:
        a = audit[tid]
        req = read_json(ROOT / "data/processed/p3_formal_v1/ww_locked" / f"{tid}.json")
        assert body_hash(req) == a["request_sha256"] == archived[tid]["public_request_sha256"]
        q = req["questions"]["decisive_step"]
        menu = q["criteria"]
        state = complete_state(traces[tid])
        nt = encoder.count_request(dict(req, state=state))
        assert nt == a["full_input_tokens"] and list(menu) == a["candidate_order"]
        assert q["instructions"] == INSTRUCTIONS["v3"] and traces[tid]["subset"] == a["subset"]
        if nt > 8192:
            assert a["truncated"]
            continue
        assert not a["truncated"] and not a["truncation"] and nt == a["input_tokens"] and req["state"] == state
        gold = set(labels[tid])
        assert gold == set(archived[tid]["gold_step_ids"]) and len(gold) == 1 and gold <= menu.keys()
        # Exactly the seeded within-trace deletion rule used on the Pro development cohort.
        wrong = sorted(menu.keys() - gold, key=lambda sid: order(tid, sid))
        assert len(wrong) >= 2
        drops = wrong[:4]
        placeholders = {}
        for drop in drops:
            variants = make_variants(menu, drop, True, span)
            placeholders[drop] = {arm: variants[arm][drop] for arm in FILLERS}
        item = dict(dataset="Who&When", id=tid, state=state, criteria=menu, drop_ids=drops,
                    placeholders=placeholders, question_id="decisive_step", instructions=q["instructions"],
                    repeat_full=len(inputs) < 2)
        check_input(item)
        inputs.append(item)
        answers.append(dict(dataset=item["dataset"], id=tid, subset=a["subset"], group_id=a["group_id"],
                            gold_ids=[k for k in menu if k in gold]))
        sample.append(dict(dataset=item["dataset"], id=tid, group_id=a["group_id"], subset=a["subset"],
                           candidate_ids=list(menu), drop_ids=drops, full_tokens=nt, base_request_sha256=body_hash(req)))
    assert len(inputs) == 134
    OUT.mkdir(parents=True, exist_ok=True)
    manifest = dict(dataset="Who&When", split="ww_locked", full_source_rows=len(ids), questions=len(inputs),
                    task_groups=len({r["group_id"] for r in sample}), subsets=Counter(r["subset"] for r in sample),
                    seed=SEED, pairs=sum(len(r["drop_ids"]) for r in sample),
                    eligible_non_gold=sum(len(r["candidate_ids"])-1 for r in sample),
                    originally_last=sum(r["candidate_ids"][-1] in r["drop_ids"] for r in sample),
                    max_input_tokens=max(r["full_tokens"] for r in sample), repeats=sum(r["repeat_full"] for r in inputs),
                    calls=sum(map(expected_calls, inputs)), sample_sha256=save("sample.jsonl", as_jsonl(sample)),
                    inputs_sha256=save("pilot_inputs.jsonl", as_jsonl(inputs)),
                    labels_sha256=save("pilot_labels.jsonl", as_jsonl(answers)), input_audit_hash=freeze["input_audit_hash"],
                    script_sha256=sha256_file(Path(__file__)))
    save("preparation.json", (json.dumps(manifest, ensure_ascii=False, indent=2) + "\n").encode())
    print(json.dumps(manifest))


if __name__ == "__main__":
    prepare()
