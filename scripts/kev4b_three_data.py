"""Freeze two disjoint held-out panels for the native KEV three-intervention study."""
import argparse
from collections import Counter
import json
from pathlib import Path

from choice_response_data import INSTRUCTION, MENU_REFERENCE, ROOT, as_jsonl, exclusion, frozen_write, norm, rows, sha
from kev4b_signal_newdata import SPLIT, candidates, previous_inputs, shingles, similar, words


DEST = ROOT / "results/kev4b_three_20261201"
PRIOR = ROOT / "results/kev4b_signal_search_20261201"
TASKS = ("CommonsenseQA", "AQuA-RAT")
SEED = "native-kev-three-interventions-confirm-reserve-v1"


def rank(dataset, qid):
    return sha(json.dumps([SEED, dataset, qid], separators=(",", ":")).encode())


def freeze(out):
    ids, past, hashes, _ = previous_inputs()
    recent = PRIOR / "inputs.jsonl"
    manifest = json.loads((PRIOR / "data_manifest.json").read_text(encoding="utf8"))
    recent_sha = sha(recent.read_bytes())
    if recent_sha != manifest["inputs_sha256"]:
        raise ValueError("Previous fresh cohort differs from its frozen input checksum")
    hashes[recent.relative_to(ROOT).as_posix()] = recent_sha
    for item in rows(recent):
        ids[item["dataset"]].add(item["qid"])
        past[item["dataset"]].add(norm(item["evidence"]))
    known = {words(s) for ds in TASKS for s in past[ds]}
    signatures = [shingles(w) for w in known]
    public, labels, datasets = [], [], {}
    for ds in TASKS:
        src, info = candidates(ds)
        if len({r["id"] for r in src}) != len(src):
            raise ValueError(f"Repeated source ID in {ds}")
        excluded, eligible = Counter(), []
        for item in sorted(src, key=lambda r:rank(ds, r["id"])):
            stem = words(item["question"])
            sig = shingles(stem)
            options = [norm(c["text"]).strip(" .!?") for c in item["choices"]]
            reason = exclusion(item)
            if item["id"] in ids[ds] or stem in known:
                reason = "historical/duplicate ID or normalized stem"
            elif not stem:
                reason = "empty question"
            elif [c["label"] for c in item["choices"]] != list("ABCDE"):
                reason = "not five A-E choices"
            elif any(MENU_REFERENCE.search(t) for t in options):
                reason = "explicit cross-option reference"
            elif ds == "AQuA-RAT" and "none" in options:
                reason = "ambiguous bare None"
            elif not reason and similar(sig, signatures):
                reason = "near historical/duplicate stem"
            if reason:
                excluded[reason] += 1
                continue
            known.add(stem)
            signatures.append(sig)
            eligible.append(item)
        if len(eligible) < sum(SPLIT.values()):
            raise ValueError(f"{ds}: only {len(eligible)} eligible items for {SPLIT}")
        index = 0
        for split, n in SPLIT.items():
            for row in eligible[index:index+n]:
                public.append(dict(dataset=ds, qid=row["id"], group=f"{ds}:{sha(norm(row['question']).encode())}",
                                   split=split, evidence=row["question"], instruction=INSTRUCTION, question_id="answer",
                                   candidates=[dict(id=c["label"], text=c["text"]) for c in row["choices"]]))
                labels.append(dict(dataset=ds, qid=row["id"], gold=[row["answerKey"]]))
            index += n
        datasets[ds] = dict(**info, historical_distinct_ids=len(ids[ds]), excluded=dict(excluded),
                            eligible=len(eligible), selected=SPLIT)
    if len({r["group"] for r in public}) != len(public):
        raise ValueError("Source group reused across panels")
    out.mkdir(parents=True, exist_ok=True)
    metadata = dict(seed=SEED, selection="hash rank of qualified (dataset,qid); first 64 confirm, next 32 reserve",
                    eligibility="Five distinct A-E choices, official key, no cross-option or figure references or ambiguous bare None",
                    dedup="Prior project IDs, NFKC/casefold tokenized stems and 4-gram Jaccard >= .85 vs both tasks' historical stems, all official AQuA dev and previous eligible stems",
                    scope="Project-level novelty. Foundation-model pretraining exposure is unknown.",
                    previous_sources_sha256=hashes, datasets=datasets,
                    inputs_sha256=frozen_write(out/"inputs.jsonl",as_jsonl(public)),
                    labels_sha256=frozen_write(out/"labels.jsonl",as_jsonl(labels)),
                    code_sha256=sha(Path(__file__).read_bytes()))
    frozen_write(out/"data_manifest.json",(json.dumps(metadata,ensure_ascii=False,indent=2)+"\n").encode())
    print(json.dumps(datasets,ensure_ascii=False))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,default=DEST)
    freeze(parser.parse_args().out)
