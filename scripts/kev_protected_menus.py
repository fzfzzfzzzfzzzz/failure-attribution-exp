"""Freeze questions and specify perturbations against each model's intact logits."""
import hashlib
import json
import math
from pathlib import Path

from kev_menu_paired_prepare import OUT as PRIOR, SEED, freeze_rows, read_rows, sha


OUT = PRIOR.parent/"kev_protected_menu_20261201"
ARMS = ("original","reverse","drop_one","drop_two","first_slot","last_slot","highest","lowest")
MODELS = ("native","tree","amit")


def menus(row, logits):
    labels = list(row["menu"])
    assert list(logits) == labels and all(map(math.isfinite, logits.values()))
    winner = max(labels, key=logits.get)
    assert sum(v == logits[winner] for v in logits.values()) == 1
    eligible = [k for k in labels if k != row["gold"] and k != winner]
    def rank(k):
        return hashlib.sha256("|".join((SEED,row["dataset"],row["id"],k)).encode()).digest()
    seeded = sorted(eligible,key=rank)
    drops = dict(drop_one=seeded[:1] if seeded else None, drop_two=seeded[:2] if len(seeded)>=2 else None,
                 first_slot=[labels[0]] if labels[0] in eligible else None,
                 last_slot=[labels[-1]] if labels[-1] in eligible else None,
                 highest=[max(eligible,key=logits.get)] if eligible else None,
                 lowest=[min(eligible,key=logits.get)] if eligible else None)
    result = dict(original=labels, reverse=labels[::-1])
    for arm, removed in drops.items():
        if removed is not None:
            result[arm] = [k for k in labels if k not in removed]
            assert winner in result[arm] and row["gold"] in result[arm]
    return result


def prepare():
    OUT.mkdir(exist_ok=True)
    manifest = json.loads((PRIOR/"freeze.json").read_text(encoding="utf8"))
    for name in ("inputs","keys"):
        assert sha(PRIOR/(name+".jsonl")) == manifest[name+"_sha256"]
    questions=[]
    for row,key in zip(read_rows(PRIOR/"inputs.jsonl"),read_rows(PRIOR/"keys.jsonl"),strict=True):
        assert (row["dataset"],row["id"])==(key["dataset"],key["id"]) and len(key["gold_ids"])==1
        row.pop("variants")
        questions.append(dict(**row, gold=key["gold_ids"][0], group_id=key["group_id"]))
    freeze_rows(OUT/"inputs.jsonl",questions)
    print(sha(OUT/"inputs.jsonl"))


if __name__=="__main__":
    prepare()
