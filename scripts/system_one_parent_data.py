"""Build public dependency positions, deterministic donor pairs, and separate training/analysis labels."""
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path

from system_one_d123_data import execute


ROOT = Path(__file__).resolve().parents[1]
ORIGINAL = ROOT / "results/system_one_d123_20261202"
OUT = ROOT / "results/system_one_parent_20261203/metadata"
SPLITS = ("train", "dev")
FIXED = [1, 4, 7]
SEED = "parent-state-same-depth-cycle-20261203-v1"


def lines(path):
    return [json.loads(line) for line in path.read_text(encoding="utf8").splitlines()]


def file_sha(path):
    return sha256(path.read_bytes()).hexdigest()


def json_bytes(rows):
    return ("".join(json.dumps(r, ensure_ascii=False, separators=(",", ":"), allow_nan=False) + "\n"
                    for r in rows)).encode()


def frozen(path, raw):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if path.read_bytes() != raw:
            raise ValueError(f"Existing artifact differs: {path}")
        return
    with path.open("xb") as target:
        target.write(raw)


def references(operation_lines):
    """Resolve public dependencies by register names only; no register values are evaluated here."""
    assert len(operation_lines) == 9
    names, parents = [], [None]
    for i, line in enumerate(operation_lines):
        lhs, rhs = line.split(" = ")
        assert len(lhs) == 1 and lhs.isupper() and lhs not in names
        if i:
            reg = rhs.removeprefix("(").split()[0]
            parents.append(names.index(reg))
        names.append(lhs)
    return parents


def affine_reference(operations):
    """Separate evaluator with whitespace tokenization and symbolic affine functions of the initial digit."""
    target, initial = operations[0].split(" = ")
    root_value = int(initial.removesuffix("."))
    transforms = {target: (1, 0)}
    statement_values = [root_value]
    for operation in operations[1:]:
        dest, eq, operand, sign, constant, mod, modulus = operation.split()
        assert eq == "=" and mod == "mod" and modulus == "10." and operand.startswith("(") and constant.endswith(")")
        a, b = transforms[operand[1:]]
        c = int(constant[:-1])
        if sign == "*":
            a, b = a*c, b*c
        elif sign == "+":
            b += c
        elif sign == "-":
            b -= c
        else:
            raise ValueError(f"Invalid operator: {sign}")
        transforms[dest] = a % 10, b % 10
        statement_values.append((a * root_value + b) % 10)
    return statement_values


def make_public(questions):
    buckets = defaultdict(list)
    rows = []
    for q in questions:
        assert q["variant"] == "original" and q["base_id"] == q["qid"] == q["group"]
        assert q["evidence"].splitlines()[1:10] == q["operation_lines"]
        parent = references(q["operation_lines"])[8]
        assert 0 <= parent < 8
        row = dict(dataset=q["dataset"], qid=q["qid"], split=q["split"], base_id=q["base_id"],
                   depth=q["depth"], parent_index=parent, fixed_indices=FIXED)
        rows.append(row)
        buckets[q["dataset"], q["split"], q["depth"]].append(row)
    for (_, split, depth), group in buckets.items():
        assert len(group) >= 2
        ranked = sorted(group, key=lambda q: (sha256(f"{SEED}|{split}|{depth}|{q['qid']}".encode()).digest(), q["qid"]))
        for q, donor in zip(ranked, ranked[1:] + ranked[:1], strict=True):
            assert donor["qid"] != q["qid"]
            q["donor_qid"] = donor["qid"]
        assert {r["donor_qid"] for r in group} == {r["qid"] for r in group}
    return rows


def make_labels(questions, public, original):
    labels, signatures = [], set()
    assert len(public) == len(questions) == len(original)
    for q, m in zip(questions, public, strict=True):
        assert m["qid"] == q["qid"] and m["split"] == q["split"]
        ref = original[q["qid"]]
        assert ref["dataset"] == q["dataset"] and ref["base_id"] == q["base_id"]
        trace, signature, path = execute(q["operation_lines"])
        independent = affine_reference(q["operation_lines"])
        assert independent == trace and len(trace) == 9
        assert signature[-1][0] == m["parent_index"] == (path[-2] if len(path) > 1 else 0)
        assert len(path) == q["depth"] and ref["path"] == path
        assert ref["state_op_indices"] == FIXED and ref["state_values"] == [trace[i] for i in FIXED]
        assert ref["final_value"] == trace[-1] and signature not in signatures
        signatures.add(signature)
        gold = [c["id"] for c in q["candidates"] if int(c["text"]) == trace[-1]]
        assert len(gold) == 1 and gold == ref["gold"]
        labels.append(dict(dataset=q["dataset"], qid=q["qid"], split=q["split"], depth=q["depth"],
                           fixed_values=[trace[i] for i in FIXED], parent_value=trace[m["parent_index"]],
                           final_digit=trace[-1], gold=gold, state_values=trace))
    return labels, signatures


def main():
    # Deliberately restricted to the two existing development-phase inputs.
    by_split, signatures, source_hashes = {}, {}, {}
    outputs, summary = {}, {}
    for split in SPLITS:
        p = ORIGINAL / f"{split}.jsonl"
        q = lines(p)
        assert all(x["split"] == split for x in q)
        # Freeze the complete input-side map before opening any label file.
        public = make_public(q)
        label_source = ORIGINAL / "labels" / f"{split}.jsonl"
        prior = {r["qid"]: r for r in lines(label_source)}
        labels, sig = make_labels(q, public, prior)
        by_split[split] = q
        signatures[split] = sig
        files = {f"{split}.jsonl": json_bytes(public), f"labels/{split}.jsonl": json_bytes(labels)}
        outputs.update(files)
        source_hashes[split] = {str(path.relative_to(ROOT)):file_sha(path) for path in (p,label_source)}
        groups = {}
        for depth in sorted({x["depth"] for x in public}):
            current = [r for r in public if r["depth"] == depth]
            counts = Counter(r["parent_index"] for r in current)
            groups[str(depth)] = dict(n=len(current), parent_index_counts=dict(sorted(counts.items())),
                    init=counts[0], overlap_fixed=sum(counts[i] for i in FIXED),
                    overlap_by_fixed_index={str(i):counts[i] for i in FIXED},
                    non_init_and_outside_fixed=sum(n for i,n in counts.items() if i!=0 and i not in FIXED))
        summary[split] = dict(n=len(q), by_depth=groups)
    overlap = {}
    for key in ("qid", "base_id", "evidence"):
        left, right = ({q[key] for q in by_split[s]} for s in SPLITS)
        assert len(left) == len(by_split["train"]) and len(right) == len(by_split["dev"])
        overlap[key] = len(left & right)
    overlap["ordered_parent_operator_signature_ignoring_register_names_and_literals"] = len(
        signatures["train"] & signatures["dev"])
    assert not any(overlap.values())
    manifest = dict(seed=SEED, scope=list(SPLITS), fixed_indices=FIXED, inputs=source_hashes,
           outputs={name:sha256(raw).hexdigest() for name,raw in outputs.items()}, split_overlap=overlap,
           rows=summary, direct_parent="Index of the register referenced by operation 8 in the public chronological "
           "assignment list; initialization has index 0. Values do not participate in this lookup.",
           donor="Within each (dataset,split,nominal depth), sort by SHA256(seed|split|depth|qid), "
           "then stable qid for ties. Assign the next row in the cycle. No outcome or state is used. "
           "The donor source for shuffling is its model-predicted parent state.",
           labels="Reference evaluator A executes public statements by register. Independent evaluator B composes "
           "affine transformations of the initialization digit modulo 10. Both traces must match at all 9 positions "
           "and reproduce archived fixed states, dependency path, final digit and stable gold.",
           source_sha256=file_sha(Path(__file__)),reference_sha256=file_sha(Path(__file__).with_name("system_one_d123_data.py")))
    outputs["manifest.json"] = (json.dumps(manifest, ensure_ascii=False, indent=2)+"\n").encode()
    for name,raw in outputs.items():
        frozen(OUT/name,raw)
    print(json.dumps({"counts":summary,"overlap":overlap,"output":str(OUT)},indent=2))


if __name__ == "__main__":
    main()
