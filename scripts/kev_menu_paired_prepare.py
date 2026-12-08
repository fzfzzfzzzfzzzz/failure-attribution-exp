"""Freeze matched menu perturbations from the three existing, label-verified cohorts."""
import hashlib
import json
from collections import Counter
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/kev_menu_paired_20261201"
SEED = "kev-menu-paired-v1"
ARMS = ("original", "reverse", "drop_one", "drop_two", "drop_first", "drop_last")
DATASETS = ("Who&When", "CommonsenseQA", "AQuA-RAT")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_rows(path):
    return [json.loads(line) for line in path.read_text(encoding="utf8").splitlines()]


def freeze_rows(path, rows):
    data = "".join(json.dumps(r, ensure_ascii=False, separators=(",", ":")) + "\n" for r in rows).encode()
    if path.exists() and path.read_bytes() != data:
        raise ValueError(f"Existing freeze differs at {path}")
    if not path.exists():
        path.write_bytes(data)


def orders(item, gold):
    labels = list(item["criteria"])
    assert len(set(gold)) == len(gold) == 1 and set(gold) <= set(labels)
    wrong = [k for k in labels if k not in gold]
    assert len(wrong) >= 2
    def rank(k):
        return hashlib.sha256("|".join((SEED, item["dataset"], item["id"], k)).encode()).digest()
    ordered = sorted(wrong, key=rank)
    drops = dict(drop_one=ordered[:1], drop_two=ordered[:2], drop_first=wrong[:1], drop_last=wrong[-1:])
    variants = dict(original=labels, reverse=labels[::-1])
    for arm, deleted in drops.items():
        variants[arm] = [k for k in labels if k not in deleted]
        assert set(gold) <= set(variants[arm]) and len(labels) - len(variants[arm]) == len(deleted)
    assert list(variants) == list(ARMS) and set(variants["drop_two"]) < set(variants["drop_one"])
    return variants


def main():
    OUT.mkdir(exist_ok=True, parents=True)
    questions, keys, sources = [], [], {}
    for folder in ("kev_original_8k_deletion", "kev_deletion_pilot_v1"):
        source = ROOT / "results" / folder
        manifest = json.loads((source / "completed.json").read_text(encoding="utf8"))
        for name, field in (("pilot_inputs", "inputs_sha256"), ("pilot_labels", "labels_sha256")):
            path = source / (name + ".jsonl")
            assert sha(path) == manifest[field]
            sources[f"{folder}/{path.name}"] = sha(path)
        for item, key in zip(read_rows(source / "pilot_inputs.jsonl"), read_rows(source / "pilot_labels.jsonl"), strict=True):
            assert (item["dataset"], item["id"]) == (key["dataset"], key["id"])
            if item["dataset"] not in DATASETS:
                continue
            questions.append(dict(dataset=item["dataset"], id=item["id"], state=item["state"],
                                  instruction=item["instructions"], question_id=item["question_id"],
                                  menu=item["criteria"], variants=orders(item, key["gold_ids"])))
            keys.append(key)
    counts = Counter(q["dataset"] for q in questions)
    assert counts == dict(zip(DATASETS, (134, 100, 100)))
    assert len({(r["dataset"], r["id"]) for r in questions}) == len(questions)
    freeze_rows(OUT / "inputs.jsonl", questions)
    freeze_rows(OUT / "keys.jsonl", keys)
    frozen = dict(seed=SEED, cohorts=counts, sources=sources,
                  conditions=len(questions)*len(ARMS), inputs_sha256=sha(OUT/"inputs.jsonl"),
                  keys_sha256=sha(OUT/"keys.jsonl"),
                  unique_ordered_menus=sum(len(set(map(tuple, r["variants"].values()))) for r in questions))
    (OUT/"freeze.json").write_text(json.dumps(frozen, indent=2)+"\n", encoding="utf8")
    print(json.dumps(frozen))


if __name__ == "__main__":
    main()
