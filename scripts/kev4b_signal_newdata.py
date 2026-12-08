"""Freeze fresh native-KEV confirm/reserve questions and independent official labels."""
import argparse
from collections import Counter
import json
from pathlib import Path
import re
import urllib.request

from choice_response_data import (AQUA_COMMIT, INSTRUCTION, MCQ_SOURCES, MENU_REFERENCE, ROOT,
                                  aqua_rows, as_jsonl, exclusion, frozen_write, history, norm,
                                  rows, sha, source_rows)


DEST = ROOT / "results/kev4b_signal_search_20261201"
CACHE = ROOT / ".cache/kev_mcq_sources"
AQUA_NAME = "aqua_test_26b64ed.jsonl"
AQUA_SHA = "de41581881ef95c5588c44ddc701c77fd480839241dd422a0d181262af24520c"
AQUA_URL = f"https://raw.githubusercontent.com/google-deepmind/AQuA/{AQUA_COMMIT}/test.json"
SEED = "kev4b-new-confirm-reserve-v1"
SPLIT = {"confirm":64, "reserve":32}


def words(text):
    return tuple(re.findall(r"\w+", norm(text)))


def shingles(sequence):
    if len(sequence) < 4:
        return {sequence}
    return {sequence[i:i+4] for i in range(len(sequence)-3)}


def similar(candidate, seen):
    # Jaccard similarity >= .85, with exact integer arithmetic.
    for previous in seen:
        if 20 * min(len(candidate), len(previous)) < 17 * max(len(candidate), len(previous)):
            continue
        if 20 * len(candidate & previous) >= 17 * len(candidate | previous):
            return True
    return False


def previous_inputs():
    ids, stems, hashes = history()
    recent = ROOT / "results/choice_response_20261201/inputs.jsonl"
    hashes[recent.relative_to(ROOT).as_posix()] = sha(recent.read_bytes())
    for r in rows(recent):
        ids[r["dataset"]].add(r["qid"])
        stems[r["dataset"]].add(norm(r["evidence"]))
    used = {name:len(ids[name]) for name in ("AQuA-RAT", "CommonsenseQA")}
    # Protect all AQuA dev stems, including any never selected in earlier samples.
    dev = CACHE / "aqua_dev_26b64ed.jsonl"
    dev_hash = sha(dev.read_bytes())
    if dev_hash != "4a52301d8a49ae0b286f8e697f9c5da1b109b247b825b47b4c6de34312dceec5":
        raise ValueError("Archived AQuA dev checksum differs")
    hashes[dev.relative_to(ROOT).as_posix()] = dev_hash
    stems["AQuA-RAT"].update(norm(row["question"]) for row in aqua_rows(dev))
    return ids, stems, hashes, used


def candidates(dataset):
    if dataset == "CommonsenseQA":
        name, url, checksum = MCQ_SOURCES[dataset]
        path = CACHE / name
        split = "dev"
    else:
        path, url, checksum, split = CACHE / AQUA_NAME, AQUA_URL, AQUA_SHA, "test"
        if not path.is_file():
            with urllib.request.urlopen(url,timeout=90) as resp:
                source = resp.read()
            if sha(source) != checksum:
                raise ValueError("Downloaded AQuA test checksum differs")
            frozen_write(path, source)
    if sha(path.read_bytes()) != checksum:
        raise ValueError(f"Source checksum differs: {path}")
    source = list(source_rows(dataset,path) if split == "dev" else aqua_rows(path))
    if split == "test":
        for item in source:
            item["id"] = "test:" + item["id"]
    return source, dict(source_split=split, url=url, sha256=checksum,
                        path=path.relative_to(ROOT).as_posix(), rows=len(source))


def rank(dataset, qid):
    return sha(json.dumps([SEED,dataset,qid], separators=(",",":")).encode())


def freeze(out):
    ids, past, past_hashes, used = previous_inputs()
    names = ("CommonsenseQA", "AQuA-RAT")
    seen = {words(s) for ds in names for s in past[ds]}
    known_shingles = [shingles(w) for w in seen]
    public, labels, datasets = [], [], {}
    for ds in names:
        data, info = candidates(ds)
        excluded, eligible = Counter(), []
        if len({r["id"] for r in data}) != len(data):
            raise ValueError("Duplicate source IDs")
        for r in sorted(data,key=lambda r:rank(ds,r["id"])):
            reason = exclusion(r)
            w = words(r["question"])
            sig = shingles(w)
            options = [norm(c["text"]).strip(" .!?") for c in r["choices"]]
            if r["id"] in ids[ds] or w in seen:
                reason = "historical/duplicate ID or normalized stem"
            elif not w:
                reason = "empty question"
            elif len(options) != 5:
                reason = "not five candidates"
            elif any(MENU_REFERENCE.search(t) for t in options):
                reason = "explicit cross-option reference"
            elif ds == "AQuA-RAT" and "none" in options:
                reason = "ambiguous bare None"
            elif not reason and similar(sig, known_shingles):
                reason = "near historical/duplicate stem"
            if reason:
                excluded[reason] += 1
                continue
            seen.add(w)
            known_shingles.append(sig)
            eligible.append(r)
        if len(eligible) < sum(SPLIT.values()):
            raise ValueError(f"Insufficient eligible items for {ds}")
        pos = 0
        for split,count in SPLIT.items():
            for r in eligible[pos:pos+count]:
                stem = norm(r["question"])
                item = dict(dataset=ds, qid=r["id"], group=f"{ds}:{sha(stem.encode())}", split=split,
                            evidence=r["question"], instruction=INSTRUCTION, question_id="answer",
                            candidates=[dict(id=c["label"],text=c["text"]) for c in r["choices"]])
                public.append(item)
                labels.append(dict(dataset=ds, qid=r["id"], gold=[r["answerKey"]]))
            pos += count
        datasets[ds] = dict(**info, prior_assessed_distinct_ids=used[ds], excluded=excluded,
                            eligible=len(eligible), selected=SPLIT)
    if len({r["group"] for r in public}) != len(public):
        raise ValueError("Duplicate selected group")
    out.mkdir(parents=True,exist_ok=True)
    manifest = dict(seed=SEED, assignment="hash rank of (seed,dataset,qualified_source_id); first 64 confirm, next 32 reserve",
                    eligibility="5 unique candidates and official key; exclude cross-option references, figure references, ambiguous bare None in AQuA, and duplicate or near-duplicate stems",
                    dedup="NFKC + casefold word tokens; exact or 4-word set Jaccard >= .85 vs historical inputs, all AQuA dev, and earlier accepted stems",
                    scope="project-level novelty; foundation-model pretraining exposure is unknown",
                    source_note="AQuA test:<n> is the 1-based line of the pinned original test.json. The rationale is excluded.",
                    aqua_revision=AQUA_COMMIT, previous_sources_sha256=past_hashes, datasets=datasets,
                    inputs_sha256=frozen_write(out/"inputs.jsonl",as_jsonl(public)),
                    labels_sha256=frozen_write(out/"labels.jsonl",as_jsonl(labels)),
                    code_sha256=sha(Path(__file__).read_bytes()))
    frozen_write(out/"data_manifest.json",(json.dumps(manifest,ensure_ascii=False,indent=2)+"\n").encode())
    print(json.dumps(datasets,ensure_ascii=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=DEST)
    freeze(parser.parse_args().out)
