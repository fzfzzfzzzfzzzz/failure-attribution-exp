"""Create disjoint, answer-isolated CommonsenseQA dev and train panels for paired contests."""
from collections import Counter, defaultdict
import json
from pathlib import Path
import re
import subprocess
import tempfile
import urllib.request

from choice_response_data import INSTRUCTION, MENU_REFERENCE, ROOT, as_jsonl, frozen_write, norm, sha
from kev4b_invariance_data import validate_separation
from kev4b_invariance_replication_data import ANSWER_FRAGMENT
from kev4b_probability_data import option_key
from kev4b_signal_newdata import shingles, similar, words
from prepare_kev_mcq_deletion import CROSS_REFERENCE, FIGURE_REFERENCE


OUT = ROOT / "results/kev4b_csqa_duels_20261202"
DS = "CommonsenseQA"
SEED = "native-kev-csqa-complete-duels-fresh-dev-train-v1"
SOURCES = {
    "dev": ("commonsenseqa.jsonl", "3210497fdaae614ac085d9eb873dd7f4d49b6f965a93adadc803e1229fd8a02a", 1221),
    "train": ("commonsenseqa_official_train.jsonl", "58ffa3c8472410e24b8c43f423d89c8a003d8284698a6ed7874355dedd09a2fb", 9741),
}
ID = re.compile(rb"\b[0-9a-f]{32}(?:_1)?\b")
QUALIFIED = re.compile(r"^(?:option|choice|answer)\s+\(?[a-e]\)?[.:]?$", re.I)
SOURCE_POOL = "data/processed/kev_mcq_deletion/validation_eligible.jsonl"


def save(name, value):
    return frozen_write(OUT/name, (json.dumps(value, ensure_ascii=False, indent=2) + "\n").encode())


def sources():
    contents, keys, metadata = {}, {}, {}
    for split, (name, checksum, n) in SOURCES.items():
        url = f"https://s3.amazonaws.com/commensenseqa/{split}_rand_split.jsonl"
        path = ROOT/".cache/kev_mcq_sources"/name
        if not path.exists():
            with urllib.request.urlopen(url, timeout=45) as response:
                body = response.read()
            assert sha(body) == checksum
            frozen_write(path, body)
        body = path.read_bytes()
        assert sha(body) == checksum
        public, answers = {}, {}
        for line in body.splitlines():
            q = json.loads(line)
            k = q["id"]
            assert ID.fullmatch(k.encode()) and k not in public
            public[k] = q["question"]
            answers[k] = q["answerKey"]
        # Validate at source level before sampling. The eligibility function only receives the public question.
        assert len(public) == n and all(a in list("ABCDE") for a in answers.values())
        contents[split], keys[split] = public, answers
        metadata[split] = {"url": url, "source_sha256": checksum, "rows": n, "path": path.relative_to(ROOT).as_posix()}
    assert not (contents["dev"].keys() & contents["train"].keys())
    return contents, keys, metadata


def scan_history(contents):
    official = {k.encode() for items in contents.values() for k in items}
    names = ["results", "data", "build", "reports", "paper", "research"]
    # Locate known source IDs even in experiment exports lacking a dataset-name field.
    # Preserve a preceding '_1' row as a distinct identifier when matching its base.
    globs = ["*.json", "*.jsonl", "*.csv", "*.tsv"]
    excludes = ["!" + SOURCE_POOL, "!results/" + OUT.name + "/**"]
    common = ["rg", "--hidden", "--no-ignore", *[v for g in globs+excludes for v in ("-g", g)]]
    all_names = subprocess.check_output([*common, "--files", *names], cwd=ROOT).splitlines()
    with tempfile.TemporaryDirectory() as temp:
        patterns = Path(temp) / "source_ids.txt"
        patterns.write_bytes(b"\n".join(sorted(official)) + b"\n")
        found = subprocess.check_output([*common, "-l", "-F", "-f", str(patterns), *names], cwd=ROOT).splitlines()
    history, inventory, studies = set(), {}, defaultdict(set)
    for line in sorted(found):
        path = ROOT / line.decode()
        name = path.relative_to(ROOT).as_posix()
        body = path.read_bytes()
        seen = {b.decode() for b in set(ID.findall(body)) & official}
        if seen:
            history |= seen
            study = "/".join(path.relative_to(ROOT).parts[:2])
            studies[study] |= seen
            inventory[name] = {"sha256": sha(body), "official_ids": len(seen)}
    return history, {
        "search_roots": names, "searched_structured_file_count": len(all_names),
        "scope": "Every JSON, JSONL, CSV and TSV under these project-output roots, including ignored files. Exact official identifiers extracted independent of dataset-name fields. Raw official cache and the full unsampled eligible-source catalog are outside the experiment history.",
        "excluded_upstream_catalog": SOURCE_POOL, "matched_file_count": len(inventory),
        "studies": {s:{t:len(items.keys() & ids) for t,items in contents.items()} for s,ids in sorted(studies.items())},
        "files": inventory, "dev_ids": sorted(history & contents["dev"].keys()),
        "train_ids": sorted(history & contents["train"].keys()),
    }


def deletion_forms(seq):
    if len(seq) < 4:
        return set()
    return {seq[:i]+seq[i+1:] for i in range(len(seq))}


class LexicalIndex:
    def __init__(self):
        self.stems, self.deletions = set(), set()
        self.postings, self.grams = defaultdict(list), []

    def add(self, w):
        if w in self.stems:
            return
        self.stems.add(w)
        self.deletions.update(deletion_forms(w) if len(w) >= 6 else ())
        g = shingles(w)
        for item in g:
            self.postings[item].append(len(self.grams))
        self.grams.append(g)

    def reason(self, w):
        if w in self.stems:
            return "exact normalized stem"
        d = deletion_forms(w) if len(w) >= 6 else set()
        if len(w) >= 5 and (w in self.deletions or d & self.stems or d & self.deletions):
            return "one token insertion/deletion or shared one-token deletion (at least five tokens retained)"
        g = shingles(w)
        indices = {i for item in g for i in self.postings[item]}
        if similar(g, [self.grams[i] for i in indices]):
            return "four-word-set Jaccard at least 0.85"


def menu_issue(q):
    w, choices = words(q["stem"]), q["choices"]
    if not w or [c["label"] for c in choices] != list("ABCDE"):
        return "missing stem or five canonical labels"
    texts = [norm(c["text"]) for c in choices]
    if not all(texts) or len({option_key(t) for t in texts}) != 5:
        return "empty or equivalent options"
    if any(MENU_REFERENCE.search(t) or CROSS_REFERENCE.search(t) or QUALIFIED.fullmatch(t) for t in texts):
        return "explicit cross-option reference"
    if FIGURE_REFERENCE.search(q["stem"]) or ANSWER_FRAGMENT.search(q["stem"]):
        return "visual or answer-fragment reference"


def fixed_rank(source, k):
    return sha(json.dumps([SEED, DS, source, k], separators=(",", ":")).encode())


def shortlist(split, contents, hist, index):
    # Block all dev families during train selection as well, including unsampled development items.
    blocked = hist if split == "dev" else hist | set(contents["dev"])
    base_ids = {k[:32] for k in blocked}
    chosen, exclusions = [], Counter()
    for k in sorted(contents[split], key=lambda x: fixed_rank(split, x)):
        q = contents[split][k]
        w = words(q["stem"])
        if k in blocked:
            reason = "project historical ID or protected source ID"
        elif k[:32] in base_ids:
            reason = "official item-ID variant family (base and _1)"
        else:
            reason = menu_issue(q) or index.reason(w)
        if reason:
            exclusions[reason] += 1
            continue
        chosen.append(k)
        base_ids.add(k[:32])
        index.add(w)
        if split == "train" and len(chosen) == 1280:
            break
    assert chosen and (split != "train" or len(chosen) == 1280)
    return chosen, exclusions


def export(split, selected, contents, keys):
    public, labels, concepts = [], [], []
    for i, k in enumerate(selected):
        q = contents[split][k]
        public.append({"dataset": DS, "qid": k, "group": DS+":"+sha(norm(q["stem"]).encode()),
                       "split": "confirm" if i < (len(selected)+1)//2 else "reserve", "source_split": split,
                       "evidence": q["stem"], "instruction": INSTRUCTION, "question_id": "answer",
                       "candidates": [{"id": c["label"], "text": c["text"]} for c in q["choices"]]})
        concepts.append({"qid": k, "question_concept": q.get("question_concept") or "missing:"+k})
        labels.append({"dataset": DS, "qid": k, "gold": [keys[split][k]]})
    validate_separation(public, labels)
    assert all(str(row["question_concept"]).strip() for row in concepts)
    print(split, len(selected), dict(Counter(r["split"] for r in public)), flush=True)
    hashes = {name:frozen_write(OUT/f"{split}_{name}.jsonl", as_jsonl(records))
              for name, records in (("inputs",public),("labels",labels),("concepts",concepts))}
    return {"sha256": hashes, "wave_counts": dict(Counter(r["split"] for r in public)),
            "unique_concepts": len({row["question_concept"] for row in concepts}),
            "missing_concepts": sum(row["question_concept"].startswith("missing:") for row in concepts)}


def independent_pairs(left, right):
    # Independent exhaustive cross-check for exact stems and archive's four-gram ratio.
    lx, rx = [shingles(w) for w in left], [shingles(w) for w in right]
    close = sum(similar(g, rx) for g in lx)
    assert close == 0 and not (set(left) & set(right))
    return {"pairs_checked": len(left)*len(right), "exact_stem_collisions": 0, "fourgram_jaccard_ge_0_85_collisions": 0}


def main():
    OUT.mkdir(exist_ok=True, parents=True)
    contents, keys, info = sources()
    hist, inventory = scan_history(contents)
    save("history_audit.json", inventory)
    merged = contents["dev"] | contents["train"]
    previous = sorted({words(merged[k]["stem"]) for k in hist})
    index = LexicalIndex()
    for w in previous:
        index.add(w)
    selected, manifest = {}, {}
    for s in SOURCES:
        if s == "train":
            for q in contents["dev"].values():
                index.add(words(q["stem"]))
        selected[s], ex = shortlist(s, contents, hist, index)
        manifest[s] = info[s] | export(s, selected[s], contents, keys)
        manifest[s].update(selected=len(selected[s]), excluded_among_screened=dict(ex),
                           screened=len(selected[s])+sum(ex.values()))
    sets = {s:{k[:32] for k in x} for s,x in selected.items()}
    assert sets["dev"].isdisjoint(sets["train"]) and all(v.isdisjoint({k[:32] for k in hist}) for v in sets.values())
    ws = {s:[words(contents[s][k]["stem"]) for k in selected[s]] for s in SOURCES}
    checks = {"dev_vs_history": independent_pairs(ws["dev"], previous),
              "train_vs_history": independent_pairs(ws["train"], previous),
              "train_vs_all_official_dev": independent_pairs(ws["train"], [words(q["stem"]) for q in contents["dev"].values()]),
              "train_vs_selected_dev": independent_pairs(ws["train"], ws["dev"])}
    for s in SOURCES:
        g = [shingles(w) for w in ws[s]]
        assert len(set(ws[s])) == len(g) and all(not similar(z, g[:i]) for i,z in enumerate(g))
        checks[s+"_within"] = {"unordered_pairs_checked": len(g)*(len(g)-1)//2, "exact_or_fourgram_collisions": 0}
    save("dedup_audit.json", checks)
    save("data_manifest.json", {
        "selection_seed": SEED, "sources": manifest, "project_history": "history_audit.json",
        "history_sha256": sha((OUT/"history_audit.json").read_bytes()), "dedup": checks,
        "historical_unique_full_ids": len(hist), "historical_unique_normalized_stems": len(previous),
        "prior_by_source": {s:len(set(items) & hist) for s,items in contents.items()},
        "sampling": "Separate sources; lexicographically sort SHA256([seed,dataset,source_split,official_id]); dev takes all eligible, train takes first 1280 eligible; ceil(N/2) confirm then remainder reserve. Ordering and filtering use public fields only. All source keys checked valid before selection. No concept balancing.",
        "dedup_definition": "Block every prior exact/base/_1 variant ID, NFKC-casefold word sequences, four-token set Jaccard >=0.85 and pairs of natural stems sharing a sequence after deleting at most one token from each with at least five tokens retained. Block the entire official dev bank before sampling train. Update all indexes immediately after each selection.",
        "limit": "Novel in recorded project question-level experiments. Pretraining exposure and arbitrarily paraphrased duplicates are unknown.",
        "script_sha256": sha(Path(__file__).read_bytes())})


if __name__ == "__main__":
    main()
