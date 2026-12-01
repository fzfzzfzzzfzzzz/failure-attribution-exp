"""Materialize the frozen pilot schedule and an independent local evaluation key."""

from collections import Counter
from functools import lru_cache
import hashlib
import json

from fa_exp.io import read_json, read_jsonl, sha256_file
from fa_exp.prompts.build import Encoder, INSTRUCTIONS
from kev_deletion_design_check import FILLERS, check, make_variants
from kev_deletion_dev_sample import PUBLIC_FIELDS, ROOT, SOURCES, aqua_rows, select_pilot
from kev_mcq_deletion_run import INSTRUCTION


OUT = ROOT / "results/kev_deletion_pilot_v1"
FIXTURE = ROOT / "research/fixtures/kev_deletion_dev_v1.jsonl"
FIXTURE_SHA = "e7f1f6cb8d3821769d27c83d205b7732faaca86c42105a82b074fab53e72b341"


def write_frozen(name, data):
    path = OUT / name
    if path.exists():
        if path.read_bytes() != data:
            raise ValueError(f"Existing file differs: {path}")
    else:
        with path.open("xb") as stream:
            stream.write(data)
    return hashlib.sha256(data).hexdigest()


def as_jsonl(rows):
    return "".join(json.dumps(r, ensure_ascii=False, separators=(",", ":")) + "\n" for r in rows).encode()


def main():
    rows, _ = select_pilot()
    listing = [{k: row[k] for k in PUBLIC_FIELDS} for row in rows]
    if sha256_file(FIXTURE) != FIXTURE_SHA or as_jsonl(listing) != FIXTURE.read_bytes():
        raise ValueError("Selected questions or deletions differ from the frozen pilot")
    audit = check(rows)
    pro = {r["trace_id"]: r["gold_step_ids"] for r in read_jsonl(ROOT / SOURCES["labels"][0])}
    csqa = {r["id"]: r["answerKey"] for r in read_jsonl(ROOT / SOURCES["csqa_pool"][0])
            if r["dataset"] == "CommonsenseQA"}
    aqua = {r["id"]: r["answerKey"] for r in aqua_rows(ROOT / SOURCES["aqua"][0])}
    cfg = read_json(ROOT / SOURCES["freeze"][0])["prompt_config"]
    encoder = Encoder(ROOT / cfg["tokenizer_json"])

    @lru_cache(maxsize=None)
    def span(key, text):
        return tuple(encoder.ids(f"{key}: {text}" if text else key))

    counts = Counter()
    inputs, answers = [], []
    for row in rows:
        ds, qid = row["dataset"], row["id"]
        is_trace = ds == "Who&When-Pro"
        menu = row["criteria"]
        drops = row["drop_ids"]
        if is_trace:
            gold = pro[qid]
            q = read_json(ROOT / "data/processed/p3_formal_v1/dev" / (qid + ".json"))
            if q["questions"]["decisive_step"]["instructions"] != INSTRUCTIONS["v3"]:
                raise ValueError("Frozen attribution instruction differs")
        else:
            gold = [(csqa if ds == "CommonsenseQA" else aqua)[qid]]
        if not gold or not set(gold) <= menu.keys() or set(drops) & set(gold):
            raise ValueError(f"Gold eligibility mismatch at {ds}/{qid}")
        placeholders = {}
        for drop in drops:
            variants = make_variants(menu, drop, is_trace, span)
            placeholders[drop] = {family: variants[family][drop] for family in FILLERS}
        inputs.append(dict(dataset=ds, id=qid, state=row["state"], criteria=menu,
                           drop_ids=drops, placeholders=placeholders,
                           question_id="decisive_step" if is_trace else "answer",
                           instructions=INSTRUCTIONS["v3"] if is_trace else INSTRUCTION,
                           repeat_full=counts[ds] < 2))
        answers.append(dict(dataset=ds, id=qid, gold_ids=gold, group_id=row.get("group", qid)))
        counts[ds] += 1
    OUT.mkdir(parents=True, exist_ok=True)
    manifest = dict(sample_sha256=FIXTURE_SHA,
                    inputs_sha256=write_frozen("pilot_inputs.jsonl", as_jsonl(inputs)),
                    labels_sha256=write_frozen("pilot_labels.jsonl", as_jsonl(answers)),
                    preflight=audit, repeats=sum(r["repeat_full"] for r in inputs))
    write_frozen("preparation.json", (json.dumps(manifest, ensure_ascii=False, indent=2) + "\n").encode())
    print(json.dumps(manifest, ensure_ascii=False))


if __name__ == "__main__":
    main()
