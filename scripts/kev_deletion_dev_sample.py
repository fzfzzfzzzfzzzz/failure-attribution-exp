"""Freeze development menus for the candidate-deletion pilot. Output only to stdout."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import re
import sys

from kev_recursive_full_run import complete_state
from p2_common import body_hash
from prepare_kev_mcq_deletion import exclusion
from fa_exp.io import read_json, read_jsonl, sha256_file
from fa_exp.prompts.build import Encoder


ROOT = Path(__file__).resolve().parents[1]
SEED = "kev-deletion-dev-v1"
AQUA_COMMIT = "26b64ed1f22208c6742f47df547dfd65088ec30d"
SOURCES = {
    "freeze": ("data/splits/p3_formal_v1_freeze.json", "5faada9a6833304bfbbe7fe6c965e4e3a8b356d138e38c6983ddc27619d95b4e"),
    "who": ("results/kev_unfinetuned_dev/public_inputs.jsonl", "ed8cf04e4afa3bd380afcbf5c2752a1eff9f6780d4e2e2c4b78b25f2f708e1a3"),
    "labels": ("data/private_labels/p3_formal_v1/dev_labels.jsonl", "19f2a6cdab677d3fd09cdb6c7ff218d4c37a77aa5c0ec4899abe26ea3adefeac"),
    "csqa_pool": ("data/processed/kev_mcq_deletion/validation_eligible.jsonl", "26b041e6c8a81f4f5cb039c0f797e21e5470f7d8dc6ae9e7d183a2db8b6b8591"),
    "mcq_old": ("data/processed/kev_mcq_deletion/validation_sample.jsonl", "35593dcd32c5ad7d9aee33f478e6f7123b87c2f8cbf267fd648380e567256dda"),
    "aqua": (".cache/kev_mcq_sources/aqua_dev_26b64ed.jsonl", "4a52301d8a49ae0b286f8e697f9c5da1b109b247b825b47b4c6de34312dceec5"),
}
PUBLIC_FIELDS = ("dataset", "id", "candidate_ids", "drop_ids")
MENU_REFERENCE = re.compile(
    r"\b(?:all|none|both|either|neither|any)\s+of\s+(?:the\s+)?"
    r"(?:above|below|these|those|them|other (?:answers|options|choices))\b", re.I
)


def order(*parts):
    return hashlib.sha256("|".join((SEED, *parts)).encode()).digest()


def norm(text):
    return " ".join(text.casefold().split())


def who_sample(paths):
    freeze = read_json(paths["freeze"])
    encoder = Encoder(ROOT / freeze["prompt_config"]["tokenizer_json"])
    labels = {r["trace_id"]: set(r["gold_step_ids"]) for r in read_jsonl(paths["labels"])}
    cases = list(read_jsonl(paths["who"]))
    if not (set(labels) == set(freeze["splits"]["dev"]) == {r["trace_id"] for r in cases}):
        raise ValueError("Development IDs differ across sources")
    eligible = []
    excluded = Counter()
    for case in cases:
        tid = case["trace_id"]
        request = read_json(ROOT / "data/processed/p3_formal_v1/dev" / (tid + ".json"))
        menu = request["questions"]["decisive_step"]["criteria"]
        if body_hash(request) != case["base_request_sha256"] or not labels[tid] or not labels[tid] <= menu.keys():
            raise ValueError(f"Frozen request or acceptable steps mismatch for {tid}")
        state = complete_state(case)
        full_tokens = encoder.count_request(dict(request, state=state))
        drops = sorted(menu.keys() - labels[tid], key=lambda sid: order(tid, sid))
        if full_tokens > 8192 or len(drops) < 2:
            excluded["full_input_over_8192" if full_tokens > 8192 else "fewer_than_two_distractors"] += 1
            continue
        eligible.append(dict(dataset="Who&When-Pro", id=tid, candidate_ids=list(menu), drop_ids=drops[:4],
                             state=state, criteria=menu, group=case["group_id"], framework=case["framework"],
                             full_tokens=full_tokens))
    selected = sorted(eligible, key=lambda r: order(r["id"]))[:32]
    return selected, dict(eligible=len(eligible), excluded=excluded, groups=len({r["group"] for r in selected}),
                          frameworks=Counter(r["framework"] for r in selected))


def aqua_rows(path):
    for line_no, line in enumerate(path.read_bytes().splitlines(), 1):
        source = json.loads(line)
        choices = []
        for expected, raw in zip("ABCDE", source["options"]):
            match = re.fullmatch(r"([A-E])\)\s*(.*)", raw, flags=re.S)
            if not match or match[1] != expected:
                break
            choices.append(dict(label=expected, text=match[2].strip()))
        if len(source["options"]) != 5 or len(choices) != 5:
            choices = []
        yield dict(id=str(line_no), question=source["question"], choices=choices, answerKey=source["correct"])


def mcq_sample(dataset, rows, old):
    old_ids = {r["id"] for r in old}
    seen_stems = {norm(r["question"]) for r in old}
    excluded = Counter()
    eligible = []
    # For duplicate stems keep the first eligible item in the same stable hash order.
    for row in sorted(rows, key=lambda r: order(dataset, r["id"])):
        stem = norm(row["question"])
        reason = exclusion(row)
        texts = [norm(c["text"]).strip(" .!?") for c in row["choices"]]
        if row["id"] in old_ids:
            reason = "previous_sample_id"
        elif stem in seen_stems:
            reason = "duplicate_or_previous_stem"
        elif not stem:
            reason = "empty_stem"
        elif not reason and any(MENU_REFERENCE.search(t) for t in texts):
            reason = "explicit cross-option reference"
        elif not reason and dataset == "AQuA-RAT" and "none" in texts:
            # Bare "None" can denote zero, a stem quantity, or an implicit menu reference.
            # Exclude this ambiguous wording separately. Literal 0 and "zero" stay eligible.
            reason = "ambiguous bare None"
        if reason:
            excluded[reason] += 1
            continue
        seen_stems.add(stem)
        menu = {c["label"]: c["text"] for c in row["choices"]}
        eligible.append(dict(dataset=dataset, id=row["id"], state=row["question"], criteria=menu,
                             candidate_ids=list(menu), drop_ids=[k for k in menu if k != row["answerKey"]]))
    return eligible[:100], dict(eligible=len(eligible), excluded=excluded)


def select_pilot():
    paths = {name: ROOT / path for name, (path, _) in SOURCES.items()}
    for name, path in paths.items():
        if sha256_file(path) != SOURCES[name][1]:
            raise ValueError(f"Input SHA-256 mismatch: {path}")
    old = [r for r in read_jsonl(paths["mcq_old"]) if r["dataset"] == "CommonsenseQA"]
    pool = (r for r in read_jsonl(paths["csqa_pool"]) if r["dataset"] == "CommonsenseQA")
    cohorts = [who_sample(paths), mcq_sample("CommonsenseQA", pool, old),
               mcq_sample("AQuA-RAT", aqua_rows(paths["aqua"]), [])]
    rows, audit = [], {}
    for (sample, detail), target in zip(cohorts, (32, 100, 100), strict=True):
        if len(sample) != target:
            raise ValueError(f"Insufficient eligible questions for target of {target}")
        pairs = sum(len(r["drop_ids"]) for r in sample)
        already_last = sum(r["candidate_ids"][-1] in r["drop_ids"] for r in sample)
        audit[sample[0]["dataset"]] = dict(**detail, questions=target, pairs=pairs,
                                           original_last=already_last, candidates=sum(len(r["criteria"]) for r in sample),
                                           unique_forwards=target + 4 * pairs - already_last)
        rows.extend(sample)
    return rows, audit


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--list", action="store_true", help="Emit the canonical UTF-8/LF JSONL sampling manifest")
    args = parser.parse_args()
    rows, audit = select_pilot()
    public = [{k: r[k] for k in PUBLIC_FIELDS} for r in rows]
    listing = "".join(json.dumps(r, ensure_ascii=False, separators=(",", ":")) + "\n" for r in public).encode()
    if args.list:
        sys.stdout.buffer.write(listing)
    else:
        print(json.dumps(dict(seed=SEED, aqua_commit=AQUA_COMMIT, datasets=audit,
                              list_sha256=hashlib.sha256(listing).hexdigest()), indent=2))


if __name__ == "__main__":
    main()
