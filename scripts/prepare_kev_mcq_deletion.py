"""Prepare fixed, labeled validation questions for the leave-one-distractor-out study."""

import argparse
import hashlib
import json
import re
import urllib.request
import zipfile
from collections import Counter
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SEED = "kev-mcq-deletion-v1"
SOURCES = {
    "ARC-Challenge": (
        "arc_validation.parquet",
        "https://huggingface.co/datasets/allenai/ai2_arc/resolve/"
        "210d026faf9955653af8916fad021475a3f00453/ARC-Challenge/validation-00000-of-00001.parquet",
        "395a5c88d1580d69855fbaee9450270578df1ad5af6259771cd0a42c20e99f05",
    ),
    "CommonsenseQA": (
        "commonsenseqa.jsonl",
        "https://s3.amazonaws.com/commensenseqa/dev_rand_split.jsonl",
        "3210497fdaae614ac085d9eb873dd7f4d49b6f965a93adadc803e1229fd8a02a",
    ),
    "OpenBookQA": (
        "openbookqa.zip",
        "https://ai2-website.s3.amazonaws.com/data/OpenBookQA-V1-Sep2018.zip",
        "82368cf05df2e3b309c17d162e10b888b4d768fad6e171e0a041954c8553be46",
    ),
}
CROSS_REFERENCE = re.compile(
    r"\b(?:all|none|both|either|any|two|three)\s+(?:of\s+)?(?:the\s+)?"
    r"(?:above|other (?:options|answers|choices)|these(?:\s+(?:answers|choices|options))?$)\b"
    r"|^\s*(?:both |either |answers? |options? |choices? )?[a-e]\s+(?:and|or)\s+[a-e]\b",
    re.I,
)
FIGURE_REFERENCE = re.compile(
    r"\b(?:diagram|graph|figure|illustration|picture|chart|map|table|image)"
    r"\s+(?:shown\s+)?(?:above|below|depicts?|illustrates?|shows?)\b"
    r"|\b(?:shown|depicted|illustrated)\s+(?:above|below|in the (?:figure|diagram|picture|image))\b"
    r"|\[\s*(?:image|figure|diagram)\s*\]",
    re.I,
)


def source_rows(dataset, path):
    if dataset == "ARC-Challenge":
        import pyarrow.parquet as pq

        for row in pq.read_table(path).to_pylist():
            choices = row["choices"]
            row["choices"] = [dict(label=k, text=v) for k, v in zip(choices["label"], choices["text"], strict=True)]
            yield row
        return

    if dataset == "OpenBookQA":
        with zipfile.ZipFile(path) as archive:
            raw = archive.read("OpenBookQA-V1-Sep2018/Data/Main/dev.jsonl")
    else:
        raw = path.read_bytes()
    for line in raw.splitlines():
        row = json.loads(line)
        yield dict(id=row["id"], question=row["question"]["stem"],
                   choices=row["question"]["choices"], answerKey=row["answerKey"])


def exclusion(row):
    choices = row["choices"]
    labels = [c["label"] for c in choices]
    texts = [" ".join(c["text"].split()).casefold() for c in choices]
    if not 3 <= len(choices) <= 5 or len(set(labels)) != len(labels) or row["answerKey"] not in labels:
        return "invalid option count, labels or key"
    if not all(texts) or len(set(texts)) != len(texts):
        return "duplicate or empty option"
    if any(CROSS_REFERENCE.search(t) for t in texts):
        return "explicit cross-option reference"
    if FIGURE_REFERENCE.search(row["question"]):
        return "explicit external visual reference"


def write_rows(path, rows):
    with path.open("w", encoding="utf-8", newline="\n") as out:
        for row in rows:
            out.write(json.dumps(row, ensure_ascii=False) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--per-dataset", type=int, default=100)
    args = parser.parse_args()
    output = ROOT / "data/processed/kev_mcq_deletion"
    cache = ROOT / ".cache/kev_mcq_sources"
    output.mkdir(parents=True, exist_ok=True)
    cache.mkdir(parents=True, exist_ok=True)
    all_rows, samples, sources = [], [], {}
    for dataset, (name, url, checksum) in SOURCES.items():
        path = cache / name
        if not path.exists():
            with urllib.request.urlopen(url, timeout=90) as response:
                path.write_bytes(response.read())
        if hashlib.sha256(path.read_bytes()).hexdigest() != checksum:
            raise ValueError(f"Source checksum changed for {dataset}")
        eligible, excluded = [], Counter()
        for row in source_rows(dataset, path):
            reason = exclusion(row)
            if reason:
                excluded[reason] += 1
                continue
            eligible.append(dict(dataset=dataset, **row))
        if len({r["id"] for r in eligible}) != len(eligible):
            raise ValueError(f"Duplicate IDs in {dataset}")
        eligible.sort(key=lambda r: hashlib.sha256(f"{SEED}|{dataset}|{r['id']}".encode()).digest())
        if not 1 <= args.per_dataset <= len(eligible):
            raise ValueError("Sample size outside eligible pool")
        samples.extend(eligible[:args.per_dataset])
        all_rows.extend(eligible)
        sources[dataset] = dict(url=url, sha256=checksum, eligible=len(eligible), excluded=excluded)
    write_rows(output / "validation_sample.jsonl", samples)
    write_rows(output / "validation_eligible.jsonl", all_rows)
    manifest = dict(split="validation", seed=SEED, per_dataset=args.per_dataset, sources=sources,
                    sample_sha256=hashlib.sha256((output / "validation_sample.jsonl").read_bytes()).hexdigest())
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
