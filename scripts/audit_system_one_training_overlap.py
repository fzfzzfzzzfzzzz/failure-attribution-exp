"""Compare the frozen native math panel to pinned, public author training/development artifacts."""
import hashlib
import json
import os
import re
import sys
import tarfile
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

import requests


ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / ".cache/system_one_math_sources/provenance"
CORE = ROOT / "data/processed/system_one_math_20261203/core.jsonl"
OUT = ROOT / "results/system_one_math_20261203/diagnostics/training_overlap.json"
KEV = ROOT / "vendor/kev/evals"
SUITE_REV = "cc4bac803e73112689ec327ffa481c519cbc7a05"
GIT_REV = "2074cc44256200bb37540103fa4572901faa10f3"
JEVK_REV = "ddcc2bc37d4edabbdce88c96f3c96af8e2210ed3"
SANSI_REV = "a8ad5e6f4059b21a9c23cb77b7ef428b679ad120"
JEVA_REV = "e2104e0720100f979f2cdd456a1cbbee96da0abd"
OURO_REV = "574fa66cb8bf5abdc979642d01cf2b79b16bfab1"
JEVK_BASE = f"https://huggingface.co/datasets/alibiserikbay/jevk5-archive/resolve/{JEVK_REV}/data/v03-mix-r20-open2"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def fetch(path, url, sha=None):
    if not path.exists():
        path.parent.mkdir(exist_ok=True, parents=True)
        with requests.get(url, stream=True, timeout=(15, 90)) as response:
            response.raise_for_status()
            temp = path.with_name(path.name + ".partial")
            with temp.open("wb") as f:
                for chunk in response.iter_content(512 * 1024):
                    f.write(chunk)
            if sha and digest(temp) != sha:
                raise ValueError(f"Downloaded hash mismatch for {url}")
            temp.replace(path)
    if sha and digest(path) != sha:
        raise ValueError(f"Hash mismatch for {path}")
    return path


def norm(s):
    return " ".join(unicodedata.normalize("NFC", s).split())


def text_leaves(value):
    if isinstance(value, dict):
        for v in value.values():
            yield from text_leaves(v)
    elif isinstance(value, list):
        for v in value:
            yield from text_leaves(v)
    elif isinstance(value, str):
        yield value
        if value.lstrip().startswith(("{", "[")):
            try:
                decoded = json.loads(value)
            except ValueError:
                return
            yield from text_leaves(decoded)


def criteria_options(q):
    cr = q.get("criteria")
    if isinstance(cr, list):
        return [v if isinstance(v, str) else str(i) for i, v in enumerate(cr)]
    if isinstance(cr, dict):
        return [v if isinstance(v, str) and v.strip() else k for k, v in cr.items()]
    return []


def decisions(row, layout):
    if layout in {"sansi", "illustration"}:
        options = row.get("options", [])
        if layout == "sansi":
            options = [re.sub(r"^[a-zA-Z]:\s+", "", t) for t in options]
        yield row["question"], options, row.get("fingerprint", row.get("fp")), row.get("dataset", layout)
        return
    if layout in {"jevk", "jeff"}:
        q = row["question"]
        yield q.get("instructions"), criteria_options(q), row["id"], row.get("source", row.get("family"))
        return
    for name, q in row["questions"].items():
        meta = row.get("_meta", {})
        yield q.get("instructions"), criteria_options(q), str(meta.get("id", "")) + "/" + name, meta.get("source", "unknown")


class Audit:
    def __init__(self):
        self.refs = defaultdict(list)
        for line in CORE.read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            if r["group"] == "native_math" and r["variant"] == "original":
                self.refs[norm(r["question"])].append(r)
        self.records = []
        assert sum(map(len, self.refs.values())) == 320

    def scan(self, name, role, url, rows, layout, checksum, **meta):
        hits = []
        sources = Counter()
        nr = nq = menus = 0
        for nr, row in enumerate(rows, 1):
            states = set(norm(s) for s in text_leaves(row.get("state")))
            for instructions, options, source_id, source in decisions(row, layout):
                nq += 1
                sources[source] += 1
                opts = list(map(norm, options))
                menus += bool(opts)
                stems = states | {norm(s) for s in text_leaves(instructions)}
                for s in self.refs.keys() & stems:
                    for r in self.refs[s]:
                        core_opts = list(map(norm, r["choices"]))
                        shared = sum((Counter(opts) & Counter(core_opts)).values())
                        mode = "ordered" if opts == core_opts else "reordered" if sorted(opts) == sorted(core_opts) else "stem_only"
                        hits.append(dict(core_id=r["item_id"], source_id=source_id, source=source, line=nr,
                                         match=mode, core_options=len(core_opts), source_options=len(opts), shared_options=shared))
        self.records.append(dict(name=name, role=role, url=url, sha256=checksum, records=nr, questions=nq,
                                 questions_with_explicit_menu=menus, source_question_counts=dict(sorted(sources.items())),
                                 unique_core_stem_hits=len({h["core_id"] for h in hits}),
                                 unique_core_full_hits=len({h["core_id"] for h in hits if h["match"] != "stem_only"}),
                                 hits=hits, **meta))


def lines(path):
    with path.open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def archive_member(tar, suffix):
    m = next(m for m in tar.getmembers() if m.isfile() and m.name.split("/", 1)[-1] == suffix)
    return tar.extractfile(m).read()


def kev_file(rel):
    manifest = json.loads((KEV / rel).with_name("manifest.json").read_text(encoding="utf-8"))
    expected = manifest["files"][Path(rel).name]["sha256"]
    path = KEV / rel
    if path.exists():
        url = f"https://github.com/jaredpalmer/kev/blob/{GIT_REV}/evals/{rel}"
        if digest(path) != expected:
            raise ValueError(f"Kev/vendor checksum mismatch: {rel}")
    else:
        url = f"https://huggingface.co/datasets/jaredpalmer/kev-suites/resolve/{SUITE_REV}/{rel}"
        path = fetch(CACHE / rel, url, expected)
    return path, url, expected


def sansi_train(audit):
    # Authors provide the train sampler, frozen input and expected decompressed file hashes.
    # Rebuild only the 12 independent Kev source files. Other blocks need unrelated corpora.
    from tokenizers import Tokenizer

    url = f"https://codeload.github.com/minnesotanlp/Sansi/tar.gz/{SANSI_REV}"
    arc = fetch(CACHE / "sansi.tgz", url)
    project = CACHE / "sansi_builder"
    with tarfile.open(arc) as t:
        for f in ("__init__.py", "build_main.py", "check_overlap.py", "real.py", "common.py"):
            dest = project / "data" / f
            dest.parent.mkdir(exist_ok=True, parents=True)
            dest.write_bytes(archive_member(t, "data/" + f))
        checks = json.loads(archive_member(t, "data/checksums.json"))["main"]["files"]
        raw_sources = json.loads(archive_member(t, "data/sources.json"))
    sys.path.insert(0, str(project))
    from data import build_main as builder

    source, _, _ = kev_file("v7/decision-v7/train.jsonl")
    raw = project / "raw"
    raw_path = raw / "jaredpalmer__kev/evals/v7/decision-v7/train.jsonl"
    raw_path.parent.mkdir(exist_ok=True, parents=True)
    if not raw_path.exists():
        import shutil
        shutil.copyfile(source, raw_path)
    if digest(raw_path) != digest(source):
        raise ValueError("SanSi builder raw input mismatch")
    reg = raw_sources["tokenizer"]
    tok_url = f"https://huggingface.co/ByteDance/Ouro-1.4B/resolve/{OURO_REV}/tokenizer.json"
    tok_path = fetch(CACHE / "ouro_tokenizer.json", tok_url, next(f["sha256"] for f in reg["files"] if f["path"] == "tokenizer.json"))
    tokenizer = Tokenizer.from_file(str(tok_path))
    groups = builder.kev_groups(str(raw))
    subsets = [(s, "A", 300) for s in ("agnews", "dbpedia14", "amazon", "yelp", "imdb", "sst5", "banking77", "trec")]
    subsets.extend([("compositional", "B", 1110), ("legacy_policy", "B", 690), ("mnli", "E", 800), ("boolq", "E", 800)])
    for src, layer, count in subsets:
        rows, _ = builder.kev_take(groups[src], count, set(), lambda it: True, src, "train")
        name = "kev_" + src
        rows = builder.tag(rows, layer, "train", name, builder.kev_group)
        prompts = []
        for r in rows:
            menu = " ".join(f"({chr(65+i)}) {v}" for i, v in enumerate(r["options"]))
            prompts.append(f"{r['state']}\n\nQuestion: {r['question']}\nOptions: {menu}\nAnswer:")
        encoded = tokenizer.encode_batch(prompts, add_special_tokens=False)
        for r, enc in zip(rows, encoded):
            r["meta"]["tokens"] = len(enc.ids)
        raw_bytes = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows).encode()
        expected = checks["train/" + name + ".jsonl.gz"]
        if len(rows) != expected["items"] or hashlib.sha256(raw_bytes).hexdigest() != expected["sha256"]:
            raise ValueError(f"SanSi author checksum mismatch: {name}")
        audit.scan("SanSi main/train/" + name, "train_rebuilt_verified", url, rows, "sansi", expected["sha256"])
    return {k: c["items"] for k, c in checks.items() if k.startswith("dev/") and "mmlu" in k}


def main():
    audit = Audit()
    specs = {
        "train": ["v7/decision-v7/train", "night2/dates_unknowable", "documents-v1/train", "hard-v1/train", "devtools-v1/train"],
        "development": ["v7/decision-v7/development", "documents-v1/development", "hard-v1/development",
                        "devtools-v1/development", "v4/transfer-v4/development", "v9/transfer-v9/development"],
        "calibration_pool": ["round3/transfer-r3/calibration"],
        "development_gate_9b_v2_despite_test_filename": ["round3/transfer-r3/test"],
        "locked_test_reported_separately": ["v4/transfer-v4/test"],
    }
    for role, paths in specs.items():
        for s in paths:
            p, url, expected = kev_file(s + ".jsonl")
            audit.scan("Kev " + s, role, url, lines(p), "kev", expected)
    sums = fetch(CACHE / "jevk-SHA256SUMS", JEVK_BASE + "/SHA256SUMS").read_text().splitlines()
    for entry in sums:
        sha, filename = entry.split()
        url = JEVK_BASE + "/" + filename
        p = fetch(CACHE / ("jevk-" + filename), url, sha)
        audit.scan("JevK5 v03-mix-r20-open2/" + filename, filename.split(".")[0], url, lines(p), "jevk", sha)
    jeff_url = "https://huggingface.co/datasets/jgeuter/OpenDecisions/resolve/ff0b640be2b72c7d06d9d656a34ad6eed79ec7fe/opendecisions.jsonl"
    jeff_sha = "78614972006c5e5efbbfc121ce31e15cf576ef6c0cdf24a229b33d34d2bfcda6"
    jeff_path = fetch(CACHE / "jeff-opendecisions.jsonl", jeff_url, jeff_sha)
    audit.scan("Jeff-1.1-Qwen-4B OpenDecisions", "development", jeff_url, lines(jeff_path), "jeff", jeff_sha)
    san_dev = sansi_train(audit)
    jeva_url = f"https://codeload.github.com/LiQiiiii/Jeva/tar.gz/{JEVA_REV}"
    with tarfile.open(fetch(CACHE / "jeva.tgz", jeva_url)) as t:
        demo = archive_member(t, "examples/finetune_data.jsonl")
    audit.scan("Jeva examples/finetune_data.jsonl", "format_illustration_only", jeva_url,
               [json.loads(l) for l in demo.splitlines()], "illustration", hashlib.sha256(demo).hexdigest())
    # A same-source reflexive control verifies that the comparator recovers all core identifiers.
    core = [r for group in audit.refs.values() for r in group]
    control = [dict(question=r["question"], options=r["choices"], fp=r["item_id"]) for r in core]
    audit.scan("self_control", "positive_control", "frozen core original", control, "illustration", digest(CORE))
    self_hits = audit.records[-1]["hits"]
    assert {h["core_id"] for h in self_hits if h["core_id"] == h["source_id"] and h["match"] == "ordered"} == {r["item_id"] for r in core}
    audit.records.pop()
    OUT.parent.mkdir(exist_ok=True, parents=True)
    result = dict(core_sha256=digest(CORE), core_items=len(core), self_control_ordered=320,
                  author_sansi_dev_mmlu_file_counts=san_dev, partitions=audit.records)
    OUT.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    # Explicit evidence grades for the common, model-independent denominator. The thresholds
    # separate expanded menus containing all original options from generic stem-only matches.
    exclusions = {}
    for label, roles, mode in (
        ("development_exact_menu", {"development_gate_9b_v2_despite_test_filename", "development", "calibration_pool"}, "full"),
        ("development_expanded_menu", {"development", "calibration_pool", "development_gate_9b_v2_despite_test_filename"}, "expanded"),
        ("author_locked_test_exact_menu", {"locked_test_reported_separately"}, "full"),
        ("generic_stem_zero_common_options_keep", {"development_gate_9b_v2_despite_test_filename"}, "generic"),
    ):
        ids = set()
        for s in audit.records:
            if s["role"] not in roles:
                continue
            for h in s["hits"]:
                full = h["match"] in {"ordered", "reordered"}
                expanded = h["shared_options"] == h["core_options"] < h["source_options"]
                generic = h["shared_options"] == 0 and h["match"] == "stem_only"
                if {"full": full, "expanded": expanded, "generic": generic}[mode]:
                    ids.add(h["core_id"])
        exclusions[label] = sorted(ids)
    exclusions["exclude_development_exact_or_expanded"] = sorted(set(exclusions["development_exact_menu"] + exclusions["development_expanded_menu"]))
    exclusions["exclude_development_plus_locked_test"] = sorted(set(exclusions["exclude_development_exact_or_expanded"] + exclusions["author_locked_test_exact_menu"]))
    frozen = ROOT / "configs/system_one_math_training_overlap_20261203.json"
    if json.loads(frozen.read_bytes()) != exclusions:
        raise ValueError(f"Observed overlap groups differ from the frozen leaderboard exclusions in {frozen}")
    OUT.with_name("training_overlap_item_ids.json").write_text(json.dumps(exclusions, indent=2) + "\n", encoding="utf-8")
    for s in audit.records:
        print(s["name"], s["records"], s["questions"], s["unique_core_stem_hits"], s["unique_core_full_hits"])


if __name__ == "__main__":
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    main()
