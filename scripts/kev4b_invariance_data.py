"""Prepare label-separated historical and hash-selected prospective five-way questions."""
import argparse
from collections import Counter
import json
from pathlib import Path

from choice_response_data import INSTRUCTION, MENU_REFERENCE, ROOT, as_jsonl, exclusion, frozen_write, norm, rows, sha
from kev4b_probability_data import option_key, previous, training_rows
from kev4b_signal_newdata import candidates, shingles, similar, words


DESTINATION = ROOT / "results/kev4b_invariance_20261202"
ARCHIVE = ROOT / "results/kev4b_probability_20261202"
SEED = "kev4b-full-menu-invariance-prospective-v1"
DATASETS = ("CommonsenseQA", "AQuA-RAT")
PUBLIC_KEYS = {"dataset", "qid", "group", "split", "evidence", "source_split", "instruction",
               "question_id", "candidates"}


def validate_separation(public, keys):
    ids = [(r["dataset"], r["qid"]) for r in public]
    labels = {(r["dataset"], r["qid"]): r for r in keys}
    assert len(ids) == len(set(ids)) == len(labels) == len(keys) and set(ids) == set(labels)
    assert len({r["group"] for r in public}) == len(ids)
    for r in public:
        assert set(r) == PUBLIC_KEYS and r["instruction"] == INSTRUCTION and r["question_id"] == "answer"
        assert [o["id"] for o in r["candidates"]] == list("ABCDE")
        assert all(set(o) == {"id", "text"} and o["text"].strip() for o in r["candidates"])
        lab = labels[r["dataset"], r["qid"]]
        assert set(lab) == {"dataset", "qid", "gold"} and len(lab["gold"]) == 1 and lab["gold"][0] in list("ABCDE")


def historical(out):
    inputs, keys = ARCHIVE / "old/inputs.jsonl", ARCHIVE / "old_labels.jsonl"
    public, labels = rows(inputs), rows(keys)
    validate_separation(public, labels)
    assert Counter(r["dataset"] for r in public) == {"AQuA-RAT": 212, "CommonsenseQA": 212}
    expected_input = json.loads((ARCHIVE / "old/identity.json").read_bytes())["inputs_sha256"]
    recorded = json.loads((ARCHIVE / "pre_evaluation_digests.json").read_bytes())
    assert sha(inputs.read_bytes()) == expected_input and sha(keys.read_bytes()) == recorded[keys.relative_to(ROOT).as_posix()]
    return {name: frozen_write(out / (name + ".jsonl"), source.read_bytes())
            for name, source in [("old_inputs", inputs), ("old_labels", keys)]}


def prior_items():
    ids, stems, files = previous()
    # Inputs from other choices-based projects are part of previous(). The extra projections here
    # also capture preflight, historical source-set consolidations and the previous full K5 study.
    for directory in ("kev4b_probability_20261202", "kev4b_complement_20261202",
                      "kev4b_three_20261201", "kev4b_signal_search_20261201"):
        for path in sorted((ROOT / "results" / directory).rglob("inputs.jsonl")):
            files[path.relative_to(ROOT).as_posix()] = sha(path.read_bytes())
            for r in rows(path):
                dataset, qid = r["dataset"], str(r["qid"])
                if dataset not in DATASETS:
                    continue
                if dataset == "AQuA-RAT" and ":" not in qid:
                    qid = "dev:" + qid
                ids[dataset].add(qid)
                stems[dataset].add(norm(r["evidence"]))
    for relative in ("results/kev_mcq_deletion/scored_questions.jsonl",
                     "results/guy_amit_mcq_deletion/predictions.jsonl",
                     "results/kev_liu_tree_mcq/native_fp32/predictions.jsonl",
                     "results/kev_liu_tree_mcq/tree_fp32/predictions.jsonl"):
        path = ROOT / relative
        files[relative] = sha(path.read_bytes())
        for r in rows(path):
            if r["dataset"] in DATASETS:
                qid = str(r["id"])
                if r["dataset"] == "AQuA-RAT" and ":" not in qid:
                    qid = "dev:" + qid
                ids[r["dataset"]].add(qid)
    return ids, stems, files


def reason_to_exclude(item, dataset, ids, known, seen_shingles):
    stem = words(item["question"])
    if item["id"] in ids or stem in known:
        return "prior or duplicate ID/stem"
    reason = exclusion(item)
    if reason:
        return reason
    if not stem or [c["label"] for c in item["choices"]] != list("ABCDE"):
        return "empty stem or missing canonical five labels"
    texts = [c["text"] for c in item["choices"]]
    if any(MENU_REFERENCE.search(norm(text)) for text in texts):
        return "explicit cross-option reference"
    if dataset == "AQuA-RAT" and any(norm(text).strip(" .!?") == "none" for text in texts):
        return "ambiguous bare None"
    if len({option_key(text) for text in texts}) != 5:
        return "normalized or equivalent numeric option"
    if similar(shingles(stem), seen_shingles):
        return "near historical or duplicate stem"
    return None


def select_natural(out, historical_digests):
    ids, stems, files = prior_items()
    test, test_meta = candidates("AQuA-RAT")
    stems["AQuA-RAT"].update(norm(r["question"]) for r in test)
    known = {words(stem) for dataset in DATASETS for stem in stems[dataset]}
    past_shingles = [shingles(stem) for stem in known]
    public, keys, sources = [], [], {}
    for dataset in DATASETS:
        source, info = candidates(dataset) if dataset == "CommonsenseQA" else training_rows()
        assert len({r["id"] for r in source}) == len(source)
        def ranked(r):
            return sha(json.dumps([SEED, dataset, r["id"]], separators=(",", ":")).encode())
        chosen, exclusions = [], Counter()
        for item in sorted(source, key=ranked):
            reason = reason_to_exclude(item, dataset, ids[dataset], known, past_shingles)
            if reason:
                exclusions[reason] += 1
                continue
            chosen.append(item)
            stem = words(item["question"])
            known.add(stem)
            past_shingles.append(shingles(stem))
            if len(chosen) == 320:
                break
        if len(chosen) < 2:
            raise ValueError(f"Not enough eligible rows in {dataset}")
        # Preserve the same fixed prospective panel sizes even if a source is exhausted.
        keep = 2 * (len(chosen) // 2)
        sources[dataset] = dict(source=info, selected=keep, screened=len(chosen) + sum(exclusions.values()),
                                historical_ids=len(ids[dataset]), rejected=dict(exclusions),
                                parity_drop=len(chosen) - keep)
        for i, item in enumerate(chosen[:keep]):
            public.append(dict(dataset=dataset, qid=item["id"], group=f"{dataset}:{sha(norm(item['question']).encode())}",
                               split="confirm" if i < keep // 2 else "reserve", source_split=info["source_split"],
                               evidence=item["question"], instruction=INSTRUCTION, question_id="answer",
                               candidates=[dict(id=c["label"], text=c["text"]) for c in item["choices"]]))
            keys.append(dict(dataset=dataset, qid=item["id"], gold=[item["answerKey"]]))
    validate_separation(public, keys)
    manifest = dict(seed=SEED, selection="SHA256([seed,dataset,qualified_id]) ascending within task; first 160 eligible to confirm and next 160 to reserve (equal halves if source exhausted).",
                    dedup="Exclude all historical item IDs, exact NFKC/casefold word-token sequences and 4-word set Jaccard >= .85 against prior or already selected stems; protect the complete AQuA dev and test sources.",
                    eligibility="Five canonical distinct A–E options with official key; screen cross-option and external-figure references, bare AQuA None and numeric equivalence.",
                    source_scope="Unseen in the recorded project experiments. AQuA is upstream train; base pretraining exposure unknown. No rationales or gold fields in public rows.",
                    prior_files_sha256=files, protected_aqua_test=test_meta, datasets=sources, **historical_digests,
                    natural_inputs=frozen_write(out / "natural_inputs.jsonl", as_jsonl(public)),
                    natural_labels=frozen_write(out / "natural_labels.jsonl", as_jsonl(keys)),
                    generator_sha256=sha(Path(__file__).read_bytes()))
    frozen_write(out / "natural_data_manifest.json", (json.dumps(manifest, ensure_ascii=False, indent=2) + "\n").encode())
    print({ds: data["selected"] for ds, data in sources.items()}, manifest["natural_inputs"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default=DESTINATION, type=Path)
    parser.add_argument("--old-only", action="store_true")
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    hashes = historical(args.out)
    if not args.old_only:
        select_natural(args.out, hashes)
