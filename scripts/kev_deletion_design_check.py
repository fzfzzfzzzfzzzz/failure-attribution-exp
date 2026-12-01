"""Build the pilot menus and verify candidate token positions without loading Kev weights."""

import argparse
from collections import Counter, defaultdict
from functools import lru_cache
import json
from pathlib import Path

from fa_exp.io import read_json
from fa_exp.prompts.build import Encoder, INSTRUCTIONS
from kev_deletion_dev_sample import select_pilot
from kev_mcq_deletion_run import INSTRUCTION


ROOT = Path(__file__).resolve().parents[1]
FILLERS = {"P_blank": ("blank", "X", "box"), "P_unused": ("unused", "Z", "dot")}


def make_variants(menu, drop, is_trace, span):
    """Keys are stable choice IDs. A mask is applied to scores after the forward pass."""
    reduced = {key: text for key, text in menu.items() if key != drop}
    moved = {**reduced, drop: menu[drop]}
    variants = {"D": reduced, "T_full": moved}
    prefix = ""
    if is_trace:
        actor, separator, _ = menu[drop].partition("; ")
        if not separator or not actor.startswith("Agent "):
            raise ValueError(f"Missing frozen actor/snippet boundary at {drop}")
        prefix = actor + separator
    original = span(drop, menu[drop])
    for family, words in FILLERS.items():
        for word in words:
            for count in range(1, len(original) + 2):
                text = prefix + " ".join([word] * count)
                replacement = span(drop, text)
                if len(replacement) == len(original) and replacement != original:
                    variants[family] = {**menu, drop: text}
                    break
            if family in variants:
                break
    return variants


def check(rows):
    cfg = read_json(ROOT / "data/splits/p3_formal_v1_freeze.json")["prompt_config"]
    encoder = Encoder(ROOT / cfg["tokenizer_json"])

    @lru_cache(maxsize=None)
    def span(key, text):
        # Kev tokenizes each option separately, enclosing it in two delimiter tokens.
        return tuple(encoder.ids(f"{key}: {text}" if text else key))

    output = defaultdict(Counter)
    for row in rows:
        ds, menu = row["dataset"], row["criteria"]
        is_trace = ds == "Who&When-Pro"
        instructions = INSTRUCTIONS["v3"] if is_trace else INSTRUCTION
        ids = list(menu)
        # Three fixed delimiters surround state, instructions and final pointer readout.
        fixed = 3 + len(encoder.ids(row["state"])) + len(encoder.ids(instructions))
        full = [(key, span(key, text)) for key, text in menu.items()]
        n_tokens = fixed + sum(2 + len(tokens) for _, tokens in full)
        if ids != row["candidate_ids"] or n_tokens > 8192:
            raise ValueError(f"Menu order or full-input budget mismatch at {ds}/{row['id']}")
        counts = output[ds]
        counts.update(questions=1, unique_forwards=1)
        counts["longest_input_tokens"] = max(counts["longest_input_tokens"], n_tokens)
        for drop in row["drop_ids"]:
            variants = make_variants(menu, drop, is_trace, span)
            layouts = {tag: [(k, span(k, v)) for k, v in m.items()] for tag, m in variants.items()}
            kept = [(k, tokens) for k, tokens in full if k != drop]
            i = ids.index(drop)
            # Identical state and instructions. T_deleted and D have the same spans,
            # order and decision index. T_full shares all their surviving prefix tokens.
            if layouts["D"] != kept or layouts["T_full"] != kept + [full[i]]:
                raise ValueError(f"Tail prefix differs at {ds}/{row['id']}/{drop}")
            counts.update(pairs=1, unique_forwards=1 + (drop != ids[-1]), originally_last=int(drop == ids[-1]))
            for tag in FILLERS:
                if tag not in layouts:
                    counts[tag + "_infeasible"] += 1
                    continue
                p = layouts[tag]
                if p[:i] != full[:i] or p[i+1:] != full[i+1:] or p[i][0] != drop or len(p[i][1]) != len(full[i][1]):
                    raise ValueError(f"Placeholder changed another slot or its position at {ds}/{row['id']}/{drop}")
                counts.update({tag + "_matched": 1, "unique_forwards": 1})
            if all(tag in layouts for tag in FILLERS) and layouts["P_blank"] == layouts["P_unused"]:
                raise ValueError("Two placeholder families produced the same tokens")
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    rows, _ = select_pilot()
    print(json.dumps(check(rows), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
