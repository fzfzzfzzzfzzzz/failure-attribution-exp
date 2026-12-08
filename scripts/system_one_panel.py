"""Freeze independent training, routing-development, and pilot evaluation groups."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import random
import sys

from kev_menu_paired_prepare import freeze_rows, read_rows

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from fa_exp.prompts.build import INSTRUCTIONS
from kev_recursive_full_run import complete_state
from kev_mcq_deletion_run import INSTRUCTION
from kev4b_csqa_duels_data import menu_issue

OUT = ROOT / "results/system_one_recovery_20261202"
SEED = "system-one-recovery-panel-v1"


def digest(value):
    return hashlib.sha256(value).hexdigest()


def rank(*fields):
    return digest("|".join((SEED, *map(str, fields))).encode())


def choice_row(dataset, qid, stem, choices, group, origin):
    return dict(dataset=dataset, qid=qid, group=group, source_split=origin, evidence=stem,
                instruction=INSTRUCTION, question_id="answer", candidates=choices)


def modular_task(depth, index):
    """Eight equations and five alternatives in every item. Last register is queried."""
    rng = random.Random(rank("mod10", depth, index))
    seed = rng.randrange(10)
    chain = sorted(rng.sample(range(1, 8), depth - 1)) + [8]
    parents = dict(zip(chain, [0, *chain[:-1]]))
    names = rng.sample(list("ABCDEFGHJKLMNPQRTUVW"), 9)
    values, lines = [seed], [f"{names[0]} = {seed}."]
    for node in range(1, 9):
        parent = parents[node] if node in parents else rng.randrange(node)
        step = rng.randint(1, 9)
        sign = rng.choice((-1, 1))
        values.append((values[parent] + sign * step) % 10)
        lines.append(f"{names[node]} = ({names[parent]} {'+' if sign == 1 else '-'} {step}) mod 10.")
    options = rng.sample([n for n in range(10) if n != values[-1]], 4) + [values[-1]]
    rng.shuffle(options)
    candidates = [dict(id=k, text=str(v)) for k, v in zip("ABCDE", options)]
    stem = ("Each register contains a digit from 0 to 9. Evaluate the following assignments.\n"
            + "\n".join(lines) + f"\nWhat is the value of {names[-1]}?")
    qid = f"mod10-{depth}-{index:03d}"
    row = choice_row("RegisterMod10", qid, stem, candidates, qid, "procedural")
    row["depth"] = depth
    assert len(chain) == depth and len(set(options)) == 5
    return row, [candidates[options.index(values[-1])]["id"]]


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    results = ROOT / "results"
    aqua = results / "kev4b_aqua_depth_20261202"
    cs = results / "kev4b_csqa_duels_20261202"
    who = results / "kev_unfinetuned_dev/public_inputs.jsonl"
    labels_who = ROOT / "data/private_labels/p3_formal_v1/dev_labels.jsonl"
    cs_source = ROOT / ".cache/kev_mcq_sources/commonsenseqa_official_train.jsonl"
    inputs, labels = [], {}
    files = [aqua/"train_inputs.jsonl", aqua/"train_labels.jsonl", cs_source, cs/"train_inputs.jsonl",
             who, labels_who, ROOT/"data/splits/p3_formal_v1_freeze.json"]
    frozen_dev = set(json.loads(files[-1].read_bytes())["splits"]["dev"])

    def take(rows, train_n, dev_n, eval_n):
        unique, groups = [], set()
        for q in sorted(rows, key=lambda r: rank(r["dataset"], r["qid"])):
            if q["group"] not in groups:
                unique.append(q)
                groups.add(q["group"])
        counts = ["train"] * train_n + ["dev"] * dev_n + ["evaluation"] * eval_n
        assert len(unique) >= len(counts)
        inputs.extend(dict(q, split=split) for q, split in zip(unique, counts))

    aqrows = read_rows(files[0])
    assert all(q["source_split"] == "train" and q["split"] == "fit" for q in aqrows)
    take(aqrows, 32, 8, 8)
    labels.update({(q["dataset"], q["qid"]): q["gold"] for q in read_rows(files[1])})

    # Exclude the archived evaluation panel from this official training source.
    blocked = {q["qid"][:32] for q in read_rows(cs/"train_inputs.jsonl")}
    csrows = []
    for raw in read_rows(cs_source):
        q, k = raw["question"], raw["id"]
        if k[:32] in blocked or menu_issue(q):
            continue
        candidates = [dict(id=c["label"], text=c["text"]) for c in q["choices"]]
        csrows.append(choice_row("CommonsenseQA", k, q["stem"], candidates, k[:32], "train"))
        labels["CommonsenseQA", k] = [raw["answerKey"]]
    take(csrows, 32, 8, 8)

    # Complete dev trajectories, all eligible candidates, no model-derived shortlist.
    whorows = []
    for case in read_rows(who):
        assert case["trace_id"] in frozen_dev
        state = complete_state(case)
        if not (3 <= len(case["criteria"]) <= 5 and len(state) <= 5500):
            continue
        row = choice_row("Who&When-Pro", case["trace_id"], state,
                         [dict(id=k, text=v) for k, v in case["criteria"].items()],
                         case["group_id"], "p3_formal_dev")
        whorows.append(dict(row, question_id="decisive_step", instruction=INSTRUCTIONS["v3"]))
    take(whorows, 0, 4, 4)
    labels.update({("Who&When-Pro", q["trace_id"]): q["gold_step_ids"] for q in read_rows(labels_who)})

    for depth in (1, 2, 4, 8):
        synth = []
        for i in range(12):
            row, gold = modular_task(depth, i)
            synth.append(row)
            labels[row["dataset"], row["qid"]] = gold
        take(synth, 8, 2, 2)
    assert len({(q["dataset"], q["qid"]) for q in inputs}) == len(inputs)
    assert len({(q["dataset"], q["group"]) for q in inputs}) == len(inputs)
    assert len({q["evidence"].casefold().strip() for q in inputs}) == len(inputs)
    for name, splits in (("panel", {"dev", "evaluation"}), ("train", {"train"})):
        selected = sorted((q for q in inputs if q["split"] in splits),
                          key=lambda q: rank("display", q["dataset"], q["qid"]))
        keys = []
        for q in selected:
            gold = labels[q["dataset"], q["qid"]]
            assert gold and set(gold) <= {c["id"] for c in q["candidates"]}
            keys.append(dict(dataset=q["dataset"], qid=q["qid"], gold=gold))
        freeze_rows(OUT / f"{name}.jsonl", selected)
        freeze_rows(OUT / f"{name}_labels.jsonl", keys)
    manifest = dict(seed=SEED, source_sha256={p.relative_to(ROOT).as_posix():digest(p.read_bytes()) for p in files},
                    counts=dict(Counter(q["split"]+" / "+q["dataset"] for q in inputs)),
                    files={name:digest((OUT/name).read_bytes()) for name in
                           ("panel.jsonl", "panel_labels.jsonl", "train.jsonl", "train_labels.jsonl")},
                    exclusions="Upstream test and locked Who&When omitted. Motivating case excluded. "
                    "AQuA uses historical fit items. Who&When-Pro uses short untruncated public dev "
                    "records, one per group. Evaluation is a within-source pilot holdout.")
    freeze_rows(OUT/"manifest.json", [manifest])
    print(json.dumps(manifest["counts"]))


if __name__ == "__main__":
    main()
