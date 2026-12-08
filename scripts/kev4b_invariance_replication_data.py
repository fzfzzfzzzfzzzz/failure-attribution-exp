"""Hash-sample untouched AQuA items, shielding prior wording and number-substituted templates."""
import json
import re
from collections import Counter
from pathlib import Path

from choice_response_data import INSTRUCTION, ROOT, as_jsonl, frozen_write, norm, rows, sha
from kev4b_invariance_data import prior_items, reason_to_exclude, validate_separation
from kev4b_probability_data import training_rows
from kev4b_signal_newdata import candidates, shingles, similar, words


OUT = ROOT / "results/kev4b_invariance_replication_20261202"
SEED = "native-kev-neutral-format-independent-aqua-confirm-reserve-v1"
DS = "AQuA-RAT"
SIZE = 1280
NUMBER = re.compile(r"\b\d[\d,]*(?:\.\d+)?(?:st|nd|rd|th)?\b|\d+", re.I)
NUMBER_WORDS = set(("zero one two three four five six seven eight nine ten eleven twelve thirteen "
                    "fourteen fifteen sixteen seventeen eighteen nineteen twenty thirty forty fifty "
                    "sixty seventy eighty ninety hundred thousand million billion first second third "
                    "fourth fifth sixth seventh eighth ninth tenth").split())
ANSWER_FRAGMENT = re.compile(
    r"(?:^|[.?!\n])\s*(?:solution|explanation|rationale|ans(?:wer)?)\s*[:=]"
    r"|(?:the correct answer is|therefore the answer is|hence the answer is)\s*[(\[]?[a-e0-9]\b"
    r"|[?]\s*\n+\s*(?:prob\.|solution|ans(?:wer)?\b|therefore\b|hence\b)",
    re.I)


def number_template(text):
    text = NUMBER.sub(" numbertoken ", norm(text))
    out = []
    for token in re.findall(r"\w+", text):
        if token in NUMBER_WORDS:
            token = "numbertoken"
        if not (out and out[-1] == token == "numbertoken"):
            out.append(token)
    return tuple(out)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    ids, stems, history = prior_items()
    last = ROOT/"results/kev4b_invariance_20261202"
    for name in ("old_inputs.jsonl", "natural_inputs.jsonl", "new_inputs.jsonl"):
        path = last/name
        history[path.relative_to(ROOT).as_posix()] = sha(path.read_bytes())
        for q in rows(path):
            stems[DS].add(norm(q["evidence"]))
            if q["dataset"] == DS:
                ids[DS].add(q["qid"])
    test, test_info = candidates(DS)
    stems[DS].update(norm(q["question"]) for q in test)
    all_stems = set().union(*stems.values())
    known = {words(s) for s in all_stems}
    known_templates = {number_template(s) for s in all_stems}
    seen_shingles = [shingles(w) for w in known]
    seen_templates = [shingles(w) for w in known_templates]
    historical_count = len(known)
    historical_template_count = len(known_templates)
    source, info = training_rows()
    if len({q["id"] for q in source}) != len(source):
        raise ValueError("Duplicate upstream row IDs")
    def key(q):
        return sha(json.dumps([SEED, DS, q["id"]], separators=(",", ":")).encode())
    chosen, excluded = [], Counter()
    for item in sorted(source, key=key):
        reason = reason_to_exclude(item, DS, ids[DS], known, seen_shingles)
        t = number_template(item["question"])
        if not reason and ANSWER_FRAGMENT.search(item["question"]):
            reason = "explicit answer or solution fragment in stem"
        if not reason and (t in known_templates or similar(shingles(t), seen_templates)):
            reason = "identical or near numeric template"
        if reason:
            excluded[reason] += 1
            continue
        w = words(item["question"])
        chosen.append(item)
        known.add(w)
        known_templates.add(t)
        seen_shingles.append(shingles(w))
        seen_templates.append(shingles(t))
        if len(chosen) == SIZE:
            break
    if len(chosen) != SIZE:
        raise ValueError("Insufficient untouched eligible questions")
    public = [dict(dataset=DS, qid=q["id"], group=DS+":"+sha(norm(q["question"]).encode()),
                   split="confirm" if i < SIZE//2 else "reserve", source_split="train",
                   instruction=INSTRUCTION, question_id="answer", evidence=q["question"],
                   candidates=[{"id":c["label"],"text":c["text"]} for c in q["choices"]])
              for i, q in enumerate(chosen)]
    keys = [dict(dataset=DS, qid=q["id"], gold=[q["answerKey"]]) for q in chosen]
    validate_separation(public, keys)
    manifest = dict(seed=SEED, prior_files_sha256=history, source=info, protected_test=test_info,
                    historic_ids=len(ids[DS]), historical_distinct_stems=historical_count,
                    historical_distinct_number_templates=historical_template_count,
                    selection="Sort all AQuA train IDs by SHA256([seed,dataset,ID]); first 640 eligible IDs confirm, next 640 reserve. Answer ID is tested for validity only and never changes sorting or other selection criteria.",
                    eligibility="Inherited five distinct choices, normalized numeric-equivalence and source eligibility; additionally exclude explicit answer/solution markers in the stem.",
                    dedup="Protect recorded project cohorts and all AQuA dev/test. Reject equal normalized word stems or 4-token shingle Jaccard >=.85; repeat on normalized numerical templates (Arabic integer, decimal, ordinals and ordinary English number words collapsed). Add every accepted candidate to both indices immediately.",
                    prior_exposure="Project-untouched upstream train; base model pretraining exposure unknown.",
                    selected=len(public), split_counts=dict(Counter(q["split"] for q in public)),
                    screened=len(public)+sum(excluded.values()), exclusions=dict(excluded),
                    public_sha256=frozen_write(OUT/"natural_inputs.jsonl",as_jsonl(public)),
                    gold_sha256=frozen_write(OUT/"natural_labels.jsonl",as_jsonl(keys)),
                    selection_code_sha256=sha(Path(__file__).read_bytes()))
    frozen_write(OUT/"natural_data_manifest.json",(json.dumps(manifest,ensure_ascii=False,indent=2)+"\n").encode())
    print("selected",len(public),"screened",manifest["screened"],manifest["public_sha256"],flush=True)


if __name__ == "__main__":
    main()
