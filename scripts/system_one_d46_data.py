"""Freeze the D4/D6 fresh register panel and check each Oracle frontier by suffix replay."""
from collections import Counter
from dataclasses import dataclass
from hashlib import sha256
import json
import operator
from pathlib import Path
import random
import re

from tokenizers import Tokenizer

from system_one_d123_data import NAMES, OLD, OUT as D123, ROOT, checksum, execute, generate, render
from system_one_panel import choice_row
from system_one_parent_data import affine_reference, frozen, json_bytes, lines


OUT = ROOT / "results/system_one_d46_20261203"
SEED = "d46-independent-program-panel-v1-20261203"
SPLIT = "test_d46"
DEPTHS = {"chain": (1, 2, 4, 8), "dag": (2, 4)}
REMAINING = {1: (), 2: (1,), 4: (3, 2, 1), 8: (4, 2, 1)}
N_PER_CELL = 20
OPS = {"+": operator.add, "-": operator.sub, "*": operator.mul}


def key(*parts):
    return sha256("|".join(map(str, (SEED, *parts))).encode()).hexdigest()


@dataclass(frozen=True)
class Assignment:
    name: str
    parents: tuple
    op: str
    literal: int | None


def parse(program):
    names, nodes, levels = [], [], []
    for i, line in enumerate(program):
        if i == 0:
            name, value = re.fullmatch(r"([A-Z]) = (\d)\.", line).groups()
            node = Assignment(name, (), "", int(value))
        else:
            name, left, op, right = re.fullmatch(r"([A-Z]) = \(([A-Z]) ([+*-]) ([A-Z0-9])\) mod 10\.", line).groups()
            parents = (names.index(left),)
            if right.isdigit():
                node = Assignment(name, parents, op, int(right))
            else:
                node = Assignment(name, (*parents, names.index(right)), op, None)
        assert node.name not in names
        names.append(node.name)
        nodes.append(node)
        levels.append(1 + max((levels[p] for p in node.parents), default=-1))
    assert len(nodes) == 9
    return nodes, levels


def evaluate(nodes, levels, cut=-1, state=None):
    values = dict(state or {})
    for i, node in enumerate(nodes):
        if levels[i] <= cut:
            continue
        if not node.parents:
            values[i] = node.literal
        else:
            rhs = node.literal if node.literal is not None else values[node.parents[1]]
            values[i] = OPS[node.op](values[node.parents[0]], rhs) % 10
    return values


def signature(nodes):
    return tuple((n.parents, n.op) for n in nodes[1:])


def dag_program(depth, index, attempt, target, slot):
    rng = random.Random(key("dag", depth, index, attempt))
    names = rng.sample(NAMES, 9)
    # Two disjoint paths leave the same source and meet in the terminal binary operation.
    # Random source order interleaves those paths and the unused unary assignments.
    main = sorted(rng.sample(range(1, 8), 2 * (depth - 1)))
    left = sorted(rng.sample(main, depth - 1))
    right = sorted(set(main) - set(left))
    paths = dict(zip(left + right, [0, *left[:-1], 0, *right[:-1]], strict=True))
    values = [rng.randrange(10)]
    program = [f"{names[0]} = {values[0]}."]
    for i in range(1, 8):
        p = paths[i] if i in paths else rng.randrange(i)
        op = rng.choice("+-*")
        shift = rng.choice((3, 7, 9)) if op == "*" else rng.randint(1, 9)
        a = values[p]
        value = a + shift if op == "+" else a - shift if op == "-" else a * shift
        values.append(value % 10)
        program.append(f"{names[i]} = ({names[p]} {op} {shift}) mod 10.")
    op = rng.choice("+-")
    a, b = values[left[-1]], values[right[-1]]
    values.append((a + b if op == "+" else a - b) % 10)
    if values[-1] != target:
        return None
    program.append(f"{names[8]} = ({names[left[-1]]} {op} {names[right[-1]]}) mod 10.")
    options = rng.sample([v for v in range(10) if v != target], 4)
    options.insert(slot, target)
    candidates = [dict(id=c, text=str(v)) for c, v in zip("ABCDE", options, strict=True)]
    qid = "d46-" + key("dag", depth, index, attempt)[:16]
    q = choice_row("RegisterMod10-D46-DAG", qid, render(program), candidates, qid, "procedural")
    return dict(q, depth=depth, operation_lines=program), values


def old_programs():
    seen, ids, evidence, hashes = set(), set(), set(), {}
    for path in [OLD/"train.jsonl", OLD/"panel.jsonl", *(D123/f"{s}.jsonl" for s in ("train", "dev", "confirm", "ood"))]:
        hashes[path.relative_to(ROOT).as_posix()] = checksum(path)
        for q in lines(path):
            if not q["dataset"].startswith("RegisterMod10"):
                continue
            program = q.get("operation_lines") or q["evidence"].splitlines()[1:10]
            nodes, _ = parse(program)
            seen.add(signature(nodes))
            ids.add(q["qid"])
            evidence.add(q["evidence"])
    return seen, ids, evidence, hashes


def make_arms(q, nodes, levels, values, tok):
    depth, qid = q["depth"], q["qid"]
    yield dict(q, condition="none", cut=0, remaining_depth=depth, row_id=f"{qid}.0.none", frontier_size=0), None
    for remaining in REMAINING[depth]:
        cut = depth - remaining
        frontier = sorted({p for i, node in enumerate(nodes) if levels[i] > cut for p in node.parents if levels[p] <= cut})
        assert frontier and 8 not in frontier
        # Traverse the query's dependencies separately. Its boundary must be a subset of
        # the full program cut; each DAG arm contributes a live query ancestor.
        pending, query_frontier = [8], set()
        while pending:
            child = pending.pop()
            for p in nodes[child].parents:
                if levels[p] <= cut:
                    query_frontier.add(p)
                else:
                    pending.append(p)
        assert query_frontier.issubset(frontier)
        assert len(query_frontier) == (2 if q["task"] == "dag" else 1)
        truth = {i: values[i] for i in frontier}
        suffix = evaluate(nodes, levels, cut, truth)
        assert all(suffix[i] == values[i] for i in range(9) if levels[i] > cut)
        rng = random.Random(key("wrong", qid, cut))
        for _ in range(1000):
            wrong = {i: (v + rng.randrange(1, 10)) % 10 for i, v in truth.items()}
            wrong_final = evaluate(nodes, levels, cut, wrong)[8]
            if wrong_final != values[8]:
                break
        else:
            raise ValueError("Could not construct an outcome-changing false state")
        rng = random.Random(key("irrelevant", qid, cut))
        unused = sorted(set(NAMES) - {node.name for node in nodes})
        unrelated = list(zip(rng.sample(unused, len(frontier)), rng.choices(range(10), k=len(frontier)), strict=True))
        arms = {"oracle": [(nodes[i].name, v) for i, v in truth.items()],
                "wrong": [(nodes[i].name, v) for i, v in wrong.items()], "irrelevant": unrelated}
        widths = set()
        records = []
        for cond, fields in arms.items():
            hint = "\nIntermediate state:\n" + "\n".join(f"{name} = {digit}." for name, digit in fields)
            evidence = q["evidence"] + hint
            widths.add((len(evidence), len(tok.encode(evidence, add_special_tokens=False).ids)))
            records.append(dict(q, condition=cond, cut=cut, remaining_depth=remaining, evidence=evidence,
                                row_id=f"{qid}.{cut}.{cond}", frontier_size=len(frontier)))
        assert len(widths) == 1
        audit = dict(cut=cut, remaining_depth=remaining, frontier=frontier, query_frontier=sorted(query_frontier),
                     state_tokens_without_marker=next(iter(widths))[1], wrong_final=wrong_final)
        for r in records:
            yield r, audit if r["condition"] == "oracle" else None


def main():
    seen, ids, evidence, sources = old_programs()
    starting_signatures, starting_ids = len(seen), len(ids)
    tokpath = ROOT / ".cache/huggingface/hub/models--jaredpalmer--kev-4b/snapshots/6cfce5c2fa4b4bd64026336ab649c5ca78857d52/tokenizer.json"
    tok = Tokenizer.from_file(str(tokpath))
    public, labels = [], []
    per_cell, widths, arms = Counter(), Counter(), Counter()
    for task, depths in DEPTHS.items():
        for depth in depths:
            rng = random.Random(key("schedule", task, depth))
            answers, slots = [i % 10 for i in range(N_PER_CELL)], [i % 5 for i in range(N_PER_CELL)]
            rng.shuffle(answers)
            rng.shuffle(slots)
            for i, (answer, slot) in enumerate(zip(answers, slots, strict=True)):
                for attempt in range(10000):
                    if task == "chain":
                        q, label, _ = generate(SPLIT, depth, i, attempt, answer, slot)
                        witness = affine_reference(q["operation_lines"])
                        assert execute(q["operation_lines"])[0] == witness and label["final_value"] == answer
                    else:
                        draw = dag_program(depth, i, attempt, answer, slot)
                        if draw is None:
                            continue
                        q, witness = draw
                    nodes, levels = parse(q["operation_lines"])
                    if signature(nodes) not in seen and q["qid"] not in ids and q["evidence"] not in evidence:
                        break
                else:
                    raise ValueError(f"Could not generate a unique {task} program of depth {depth}")
                assert levels[8] == depth and q["evidence"] == render(q["operation_lines"])
                seen.add(signature(nodes))
                ids.add(q["qid"])
                evidence.add(q["evidence"])
                values = evaluate(nodes, levels)
                assert list(values.values()) == witness and values[8] == answer
                gold = [c["id"] for c in q["candidates"] if int(c["text"]) == answer]
                assert gold == ["ABCDE"[slot]]
                q.update(task=task, base_id=q["qid"], split=SPLIT, variant="original")
                audits = []
                for row, audit in make_arms(q, nodes, levels, values, tok):
                    public.append(row)
                    arms[task + "/" + str(depth) + "/" + row["condition"]] += 1
                    if audit:
                        audits.append(audit)
                        widths[task + "/" + str(len(audit["frontier"]))] += 1
                per_cell[task + "/" + str(depth)] += 1
                labels.append(dict(qid=q["qid"], gold=gold, task=task, depth=depth, final_value=answer,
                                   levels=levels, cuts=audits))
    assert len(seen) == starting_signatures + len(labels) and len(ids) == starting_ids + len(labels)
    assert len({r["row_id"] for r in public}) == len(public)
    public.sort(key=lambda r: key("presentation", r["row_id"]))
    labels.sort(key=lambda r: r["qid"])
    artifacts = {"public.jsonl": json_bytes(public), "labels.jsonl": json_bytes(labels)}
    manifest = dict(seed=SEED, split=SPLIT, n_questions=len(labels), n_inputs=len(public), counts=dict(per_cell),
                    row_counts=dict(arms), frontier_width_counts=dict(widths), remaining_depths=REMAINING,
                    excluded_historical_qids=starting_ids, excluded_historical_signatures=starting_signatures,
                    overlap_with_history={"base_id": 0, "evidence": 0, "ordered_parents_operators": 0},
                    design="Per task/depth 20 items: each terminal digit twice and each correct display slot four times. "
                    "Use deterministic independent shuffled schedules. No model responses used for sampling. "
                    "Chain reuses D123's generator. DAG has two equal-length disjoint unary branches from a common "
                    "source, joined by terminal addition or subtraction; unused assignments fill eight operations. "
                    "Depth is the longest dependency path to the queried value. Report the two families separately.",
                    intervention="Stage c is a cut in topological depth. Supply every value at depth <= c used by "
                    "any assignment at depth > c, including cross-layer edges and off-query future branches. Replay "
                    "of the entire remaining program from that frontier must reproduce every suffix value. No "
                    "terminal hint. For each treatment wrong changes every digit and its replay must alter the final "
                    "value. Irrelevant uses distinct absent registers with independently sampled digits. Equal character "
                    "and 4B tokenizer evidence lengths within each triplet. Baseline retains original instructions.",
                    source_hashes=sources, implementation={
                        p.name: checksum(p) for p in (Path(__file__), ROOT/"scripts/system_one_d123_data.py",
                        ROOT/"scripts/system_one_parent_data.py", ROOT/"scripts/system_one_panel.py")},
                    tokenizer_sha256=checksum(tokpath), files={k: sha256(v).hexdigest() for k,v in artifacts.items()})
    artifacts["manifest.json"] = (json.dumps(manifest, indent=2, sort_keys=True) + "\n").encode()
    for name, raw in artifacts.items():
        frozen(OUT/name, raw)
    print(json.dumps(dict(questions=len(labels), rows=len(public), frontiers=widths, hashes=manifest["files"])))


if __name__ == "__main__":
    main()
