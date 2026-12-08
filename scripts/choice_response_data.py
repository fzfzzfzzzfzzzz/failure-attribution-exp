"""Freeze public menus and separate evaluation keys for the perturbation study."""

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import sys
import unicodedata

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from kev_deletion_dev_sample import AQUA_COMMIT, MENU_REFERENCE, aqua_rows
from kev_mcq_deletion_run import INSTRUCTION
from prepare_kev_mcq_deletion import SOURCES as MCQ_SOURCES, exclusion, source_rows
from fa_exp.data.ingest import from_ww


DEFAULT_OUT = ROOT / "results/choice_response_20261201"
SEED = "choice-response-data-v1"
SPLITS = ("train", "validation", "test")


def sha(value):
    return hashlib.sha256(value).hexdigest()


def rows(path):
    with path.open(encoding="utf8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def norm(value):
    return " ".join(unicodedata.normalize("NFKC", value).casefold().split())


def rank(*parts):
    return sha(json.dumps([SEED, *parts], ensure_ascii=False).encode())


def frozen_write(path, data):
    if path.exists():
        if path.read_bytes() != data:
            raise ValueError(f"Different existing freeze at {path}. Use a new output directory.")
    else:
        with path.open("xb") as handle:
            handle.write(data)
    return sha(data)


def as_jsonl(items):
    return "".join(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n" for row in items).encode()


def history():
    """Read identities and stems only. Several earlier studies reused the same items."""
    sources = [
        "data/processed/kev_mcq_deletion/validation_sample.jsonl",
        "results/kev_deletion_pilot_v1/pilot_inputs.jsonl",
        "results/kev_menu_paired_20261201/inputs.jsonl",
        "results/kev_protected_menu_20261201/inputs.jsonl",
    ]
    ids, stems, hashes = defaultdict(set), defaultdict(set), {}
    for name in sources:
        path = ROOT / name
        hashes[name] = sha(path.read_bytes())
        for r in rows(path):
            dataset = r["dataset"]
            ids[dataset].add(r["id"])
            stems[dataset].add(norm(r.get("question", r.get("state", ""))))
    return ids, stems, hashes


def mcq_pool(dataset, past_ids, past_stems):
    csqa = dataset == "CommonsenseQA"
    if csqa:
        name, url, checksum = MCQ_SOURCES[dataset]
    else:
        name = "aqua_dev_26b64ed.jsonl"
        url = f"https://github.com/google-deepmind/AQuA/blob/{AQUA_COMMIT}/dev.json"
        checksum = "4a52301d8a49ae0b286f8e697f9c5da1b109b247b825b47b4c6de34312dceec5"
    path = ROOT / ".cache/kev_mcq_sources" / name
    if sha(path.read_bytes()) != checksum:
        raise ValueError(f"Dataset checksum differs at {path}")
    source = list(source_rows(dataset, path) if csqa else aqua_rows(path))
    seen = set(past_stems)
    excluded, pool = Counter(), []
    for r in sorted(source, key=lambda r: rank(dataset, r["id"])):
        stem = norm(r["question"])
        choices = [norm(c["text"]).strip(" .!?") for c in r["choices"]]
        reason = exclusion(r)
        if r["id"] in past_ids or stem in past_stems:
            reason = "historical item ID or stem"
        elif not stem or stem in seen:
            reason = "duplicate or empty stem"
        elif not reason and any(MENU_REFERENCE.search(c) for c in choices):
            reason = "explicit cross-option reference"
        elif not reason and not csqa and "none" in choices:
            reason = "ambiguous bare None"
        if reason:
            excluded[reason] += 1
            continue
        seen.add(stem)
        item = dict(dataset=dataset, qid=r["id"], group=f"{dataset}:{sha(stem.encode())}",
                    evidence=r["question"], instruction=INSTRUCTION, question_id="answer",
                    candidates=[dict(id=c["label"], text=c["text"]) for c in r["choices"]])
        key = dict(dataset=dataset, qid=r["id"], gold=[r["answerKey"]])
        pool.append((item, key))
    audit = dict(source=str(path.relative_to(ROOT)), url=url, sha256=checksum, source_rows=len(source),
                 historical_item_count=len(past_ids), excluded=dict(excluded), eligible=len(pool),
                 source_split="official dev", previously_probed=False)
    return pool, audit


def who_pool():
    folder = ROOT / "results/kev_original_8k_deletion"
    prior = json.loads((folder / "preparation.json").read_text(encoding="utf8"))
    archive = json.loads((ROOT / "data/splits/frozen_manifest.json").read_text(encoding="utf8"))
    vendor_hashes = {s["path"]: s["sha256"] for s in archive["ww_files"]}
    for role, name in (("inputs", "pilot_inputs"), ("sample", "sample")):
        if sha((folder / (name + ".jsonl")).read_bytes()) != prior[role + "_sha256"]:
            raise ValueError(f"Historical Who&When {role} checksum mismatch")
    sample = {r["id"]: r for r in rows(folder / "sample.jsonl")}
    pool, raw_hashes, query_groups = [], {}, defaultdict(set)
    for r in rows(folder / "pilot_inputs.jsonl"):
        qid = r["id"]
        s = sample[qid]
        subtype = s["subset"]
        dirname = {"algorithm_generated": "Algorithm-Generated", "handcrafted": "Hand-Crafted"}[subtype]
        name = f"vendor/who_when/Who&When/{dirname}/{int(qid.rsplit('-', 1)[1])}.json"
        data = (ROOT / name).read_bytes()
        raw_hashes[name] = sha(data)
        if raw_hashes[name] != vendor_hashes[name]:
            raise ValueError(f"Official source checksum differs at {name}")
        raw = json.loads(data)
        trace, mapping, labels = from_ww(raw, subtype, name)
        gold = labels["gold_step_ids"]
        candidate_agents = {m["canonical_step_id"]: m["agent_id"] for m in mapping if m["candidate"]}
        if (trace["trace_id"] != qid or set(candidate_agents) != set(r["criteria"])
                or not gold or not set(gold) <= set(candidate_agents) or not raw["question_ID"]):
            raise ValueError(f"Source identity or step mapping differs at {qid}")
        group = "ww_task:" + str(raw["question_ID"])
        query_groups[s["group_id"]].add(group)
        item = dict(dataset="Who&When", qid=qid, group=group, evidence=r["state"],
                    instruction=r["instructions"], question_id=r["question_id"],
                    candidates=[dict(id=k, text=v) for k, v in r["criteria"].items()],
                    source_subset=subtype, original_full_tokens=s["full_tokens"])
        key = dict(dataset="Who&When", qid=qid, gold=gold, gold_agents=labels["gold_agent_ids"],
                   candidate_agents=candidate_agents, official_mistake_step=raw["mistake_step"],
                   step_coordinate="sNNNN = one plus the official zero-based message index")
        pool.append((item, key))
    if len(pool) != 134 or any(len(v) != 1 for v in query_groups.values()):
        raise ValueError("Unexpected Who&When pool or source ID divides an identical query")
    # The original task ID can link two differently worded trajectories in this cohort.
    unique = {}
    for item, key in sorted(pool, key=lambda z: rank("group-representative", z[0]["qid"])):
        unique.setdefault(item["group"], (item, key))
    audit = dict(source_repository="mingyin1/Agents_Failure_Attribution",
                 revision="b2bae5c5b06d681d04ea5e9b63b7a30525c04925",
                 historical_inputs_sha256=prior["inputs_sha256"], historical_sample_sha256=prior["sample_sha256"],
                 raw_sha256=raw_hashes, source_rows=184, previously_probed=True,
                 excluded={"original full KEV tokens over 8192":184 - len(pool),
                           "another trajectory of same official task":len(pool) - len(unique)},
                 eligible=len(unique), source_split="previously evaluated original Who&When cohort, exploratory",
                 sampling="one hash-selected trajectory per upstream question_ID, proportional original-token strata <=2048, <=4096, >4096")
    return list(unique.values()), audit


def split_pool(pool, targets):
    """Apportion each split by remaining stratum sizes using largest remainders."""
    if sum(targets) > len(pool) or min(targets) < 0:
        raise ValueError(f"Cannot sample {targets} from {len(pool)} eligible groups")
    strata = defaultdict(list)
    for item, key in pool:
        n = item.get("original_full_tokens", 0)
        strata[int(n > 2048) + int(n > 4096)].append((item, key))
    picked = []
    for split, target in zip(SPLITS, targets):
        if not target:
            continue
        total = sum(map(len, strata.values()))
        counts = {g: target * len(v) // total for g, v in strata.items()}
        priority = sorted(strata, key=lambda g: (-(target * len(strata[g]) % total), g))
        for g in priority[:target - sum(counts.values())]:
            counts[g] += 1
        for g, group_rows in strata.items():
            group_rows.sort(key=lambda z: rank(z[0]["dataset"], split, z[0]["group"]))
            picked += [(dict(item, split=split), key) for item, key in group_rows[:counts[g]]]
            del group_rows[:counts[g]]
    return picked


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=DEFAULT_OUT)
    for name, default, who_default in zip(SPLITS, (48, 20, 48), (16, 8, 16)):
        p.add_argument("--" + name, type=int, default=default)
        p.add_argument("--who-" + name, type=int, default=who_default)
    args = p.parse_args()
    past_ids, past_stems, past_hashes = history()
    all_inputs, all_keys, audits = [], [], {}
    for dataset in ("CommonsenseQA", "AQuA-RAT", "Who&When"):
        if dataset == "Who&When":
            pool, audit = who_pool()
            targets = [getattr(args, "who_" + name) for name in SPLITS]
        else:
            pool, audit = mcq_pool(dataset, past_ids[dataset], past_stems[dataset])
            targets = [getattr(args, name) for name in SPLITS]
        selected = split_pool(pool, targets)
        for item, key in selected:
            all_inputs.append(item)
            all_keys.append(key)
        audit["selected"] = dict(zip(SPLITS, targets))
        audits[dataset] = audit
    if len({r["group"] for r in all_inputs}) != len(all_inputs):
        raise ValueError("Same task or question appeared more than once")
    args.out.mkdir(parents=True, exist_ok=True)
    summary = dict(seed=SEED, sources=audits, previous_manifests_sha256=past_hashes,
                   split_rule="Within each dataset draw disjoint groups by seeded hash of split and group; apportion token strata proportionally.",
                   inputs_sha256=frozen_write(args.out / "inputs.jsonl", as_jsonl(all_inputs)),
                   labels_sha256=frozen_write(args.out / "labels.jsonl", as_jsonl(all_keys)),
                   preparation_script_sha256=sha(Path(__file__).read_bytes()))
    frozen_write(args.out / "data_manifest.json", (json.dumps(summary, ensure_ascii=False, indent=2) + "\n").encode())
    print(json.dumps({ds: dict(eligible=z["eligible"], selected=z["selected"], excluded=z["excluded"])
                      for ds, z in audits.items()}, ensure_ascii=False))


if __name__ == "__main__":
    main()
