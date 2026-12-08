"""Build the public oracle and corrupted-parent inputs and verify archived E5 calls."""
import hashlib
import json
import re
from collections import Counter
from pathlib import Path

from kev_menu_paired_prepare import read_rows, freeze_rows

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/system_one_recovery_20261202"


def verify_program(row):
    lines = row["evidence"].splitlines()
    start, digit = re.fullmatch(r"(\w) = (\d)\.", lines[1]).groups()
    values, depths = {start: int(digit)}, {start: 0}
    for line in lines[2:10]:
        dest, src, sign, step = re.fullmatch(r"(\w) = \((\w) ([-+]) (\d)\) mod 10\.", line).groups()
        assert dest not in values
        values[dest] = (values[src] + int(sign + step)) % 10
        depths[dest] = depths[src] + 1
    assert lines[10] == f"What is the value of {dest}?" and depths[dest] == row["depth"]
    assert values[dest] != values[src]
    return src, values[src], values[dest]


def build_clues():
    clues, audit = [], []
    for name in ("train", "panel"):
        keys = {(r["dataset"], r["qid"]): r["gold"] for r in read_rows(OUT/f"{name}_labels.jsonl")
                if r["dataset"] == "RegisterMod10"}
        for row in read_rows(OUT/f"{name}.jsonl"):
            if row["dataset"] != "RegisterMod10":
                continue
            src, parent, answer = verify_program(row)
            correct = [c["id"] for c in row["candidates"] if int(c["text"]) == answer]
            assert keys[row["dataset"], row["qid"]] == correct and len(correct) == 1
            if name == "train":
                continue
            false = (parent + 1) % 10
            for suffix, value in (("E5_parent", parent), ("E5_wrong", false)):
                clue = f"Intermediate calculation: the input register {src} holds {value}."
                clues.append(dict(row, qid=row["qid"]+"|"+suffix, evidence=row["evidence"]+"\n\n"+clue))
            audit.append(dict(qid=row["qid"], depth=row["depth"], register=src, verified_parent=parent,
                              control_parent=false, evaluation_gold=correct, final_numeric=answer))
    freeze_rows(OUT/"e5_inputs.jsonl", clues)
    freeze_rows(OUT/"e5_program_audit.jsonl", audit)


def archived():
    folder = ROOT / "results/kev4b_reasoning_ablation_20261202"
    for name, expected in json.loads((folder/"verification.json").read_bytes())["checked"].items():
        assert hashlib.sha256((folder/name).read_bytes()).hexdigest() == expected
    raw = {r["qid"]: r for r in read_rows(folder/"kev.jsonl")}
    decisions = read_rows(folder/"decisions.jsonl")
    native, evidence = "E", "F"
    assert len(raw) == len(decisions) == 64
    for q in decisions:
        for arm in (native, evidence, "F_value", "same_encoder_letter"):
            dist = (raw[q["qid"]]["E"]["same_encoding_letter_probs"] if arm == "same_encoder_letter"
                    else raw[q["qid"]][arm]["probabilities"])
            assert q[arm] == max(dist, key=dist.get)
    fields = ["E", "A", "B", "B_1536", "C", "D", "D_1536", "F", "F_value", "same_encoder_letter"]
    summaries = []
    for f in fields:
        counts = Counter()
        for q in decisions:
            k, b, m = (q[v] == q["gold"] for v in ("E", "B", f))
            counts.update(dict(correct=int(m), invalid=int(q[f] is None), fixed=int(m and not k),
                               harmed=int(k and not m), recovered=int(m and b and not k),
                               recoverable=int(b and not k), native_wrong=int(not k), native_correct=int(k)))
        summaries.append(dict(historical_arm=f, n=len(decisions), **counts))
    freeze_rows(OUT/"historical_64.jsonl", summaries)
    print(summaries)


if __name__ == "__main__":
    build_clues()
    archived()
