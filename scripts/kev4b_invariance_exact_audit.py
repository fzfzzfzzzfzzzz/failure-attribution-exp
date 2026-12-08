"""Independently reconstruct ExactMath5 from printed questions and validate both equations."""
import argparse
import ast
from collections import Counter, defaultdict
from fractions import Fraction
import json
import operator
from pathlib import Path
import re

from choice_response_data import ROOT, as_jsonl, frozen_write, rows, sha


STUDY = ROOT / "results/kev4b_invariance_20261202"
OUT = STUDY / "exact_audit"
NUMBER = re.compile(r"\d+(?:\.\d+)?")
FORMATS = {
    "inventory": "A shop receives {n} cartons with {n} pens in each carton. It then receives {n} loose pens and sells {n} pens. Starting from zero stock, how many pens remain?",
    "invoice": "An appliance is listed at {n} dollars. A {n}% discount is applied first. Sales tax of {n}% is then charged on the discounted price. What is the final amount in dollars?",
    "mean_score": "In a class, {n} students had an average score of {n}, and the other {n} students had an average score of {n}. What was the average score of the entire class?",
    "tickets": "A theater sold {n} tickets, all at either the child price of {n} dollars or the adult price of {n} dollars. The total receipts were {n} dollars. How many adult tickets were sold?",
    "pumps": "One pump delivers {n} liters per minute for {n} minutes. A second pump delivering {n} liters per minute then joins it. Both work for another {n} minutes. How many liters have the pumps delivered in total?",
    "rectangle": "A rectangular garden has a perimeter of {n} meters. Its length exceeds its width by {n} meters. What is its width in meters?",
    "solution": "A technician starts with {n} kilograms of a solution that is {n}% salt by mass. Pure salt is added without removing any solution. How many kilograms of salt must be added to reach {n}% salt by mass?",
    "chase": "A bus travels at a constant {n} kilometers per hour. A car starts from the same place {n} hours later and follows the same route at {n} kilometers per hour. How many kilometers does the car travel before it catches the bus?",
}
TABLE_FIELDS = {
    "inventory": ("cartons", "pens per carton", "loose pens received", "pens sold"),
    "invoice": ("list price in dollars", "discount percent", "tax percent on discounted price"),
    "mean_score": ("students in first group", "first average", "students in second group", "second average"),
    "tickets": ("tickets sold", "child ticket price", "adult ticket price", "total receipts"),
    "pumps": ("first rate, liters/min", "minutes first pump alone", "second rate, liters/min", "minutes together"),
    "rectangle": ("perimeter in meters", "length minus width in meters"),
    "solution": ("starting mass in kg", "initial salt percent by mass", "required final salt percent by mass"),
    "chase": ("bus speed in km/h", "car speed in km/h", "bus head start in hours"),
}
OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv}


def literal_answer(family, v):
    """Use quantities in the order that they appear in the printed question, not in a generator."""
    if family == "inventory":
        cartons, unit, loose, sold = v
        return cartons * unit - sold + loose
    if family == "invoice":
        listed, sale, tax = v
        discounted = listed - listed * sale / 100
        return discounted + discounted * tax / 100
    if family == "mean_score":
        n1, a1, n2, a2 = v
        return a1 + n2 * (a2 - a1) / (n1+n2)
    if family == "tickets":
        tickets, child, adult, total = v
        return (total - child * tickets) / (adult - child)
    if family == "pumps":
        p1, alone, p2, both = v
        return p1 * (alone + both) + p2 * both
    if family == "rectangle":
        perimeter, diff = v
        return perimeter / 4 - diff / 2
    if family == "solution":
        mass, initial, final = v
        solvent = mass * (100 - initial) / 100
        final_mass = solvent * 100 / (100 - final)
        return final_mass - mass
    bus, delay, car = v
    assert family == "chase" and car > bus
    return car * (bus * delay / (car - bus))


def expr(node, x):
    if isinstance(node, ast.Constant) and type(node.value) is int:
        return Fraction(node.value)
    if isinstance(node, ast.Name) and node.id == "x":
        return x
    if isinstance(node, ast.BinOp) and type(node.op) in OPS:
        return OPS[type(node.op)](expr(node.left, x), expr(node.right, x))
    raise ValueError(f"Unexpected expression element: {ast.dump(node)}")


def parse_relation(text, prefix):
    assert text.startswith(prefix) and text.endswith(".")
    lhs, rhs = text[len(prefix):-1].split(" = ")
    return [ast.parse(side, mode="eval").body for side in (lhs, rhs)]


def audit():
    inputs = rows(STUDY / "exact_inputs.jsonl")
    facts = {q["qid"]:q for q in rows(STUDY / "exact_facts.jsonl")}
    notes = {q["qid"]:q for q in rows(STUDY / "exact_annotations.jsonl")}
    inferred = []
    matrix = defaultdict(Counter)
    literal_hits = []
    assert len(inputs) == len(notes) == len(facts) == len({r["qid"] for r in inputs}) == 400
    for r in inputs:
        qid, stem = r["qid"], r["evidence"]
        qfact, note = facts[qid], notes[qid]
        family, wave = qfact["family"], qfact["wave"]
        assert NUMBER.sub("{n}", stem) == FORMATS[family]
        v = list(map(Fraction, NUMBER.findall(stem)))
        result = literal_answer(family, v)
        stored_operands = [v[0],v[2],v[1]] if family == "chase" else v
        assert stored_operands == qfact["operands"]
        header, *table_rows = note["table"].splitlines()
        assert header == "Given quantities:"
        fields = [s.rsplit(": ", 1) for s in table_rows]
        assert tuple(k for k,_ in fields) == TABLE_FIELDS[family]
        assert [Fraction(val) for _,val in fields] == stored_operands
        raw_candidates = r["candidates"]
        assert [q["id"] for q in raw_candidates] == list("ABCDE")
        assert all(NUMBER.fullmatch(q["text"]) for q in raw_candidates)
        candidates = [Fraction(q["text"]) for q in raw_candidates]
        assert len(set(candidates)) == 5 and result in candidates
        letter = raw_candidates[candidates.index(result)]["id"]
        for field, prefix in (("relation", "Let x denote the requested number. An equivalent relation is "),
                              ("inverse", "Let x denote the requested number. It must satisfy ")):
            left, right = parse_relation(note[field], prefix)
            for answer in candidates:
                assert (expr(left, answer) == expr(right, answer)) == (answer == result)
        for field, printed in [("original",stem)] + [(k,note[k]) for k in ("table","relation","inverse")]:
            if result in map(Fraction, NUMBER.findall(printed)):
                literal_hits.append(dict(qid=qid, field=field, value=str(result)))
        numeric_rank = sorted(candidates).index(result) + 1
        matrix[family,wave][numeric_rank,letter] += 1
        inferred.append(dict(qid=qid, family=family, wave=wave, answer=letter, value=str(result), numeric_rank=numeric_rank))
    assert len(matrix) == 16
    for counts in matrix.values():
        assert all(counts[rank,key] == 1 for rank in range(1,6) for key in "ABCDE")
    frozen_write(OUT / "inferred.jsonl", as_jsonl(inferred))
    pre = dict(questions=len(inputs), candidate_rows=len(inputs)*5, equation_candidate_checks=len(inputs)*5*2,
               matching_stem_table_values=400, balanced_family_wave_groups=len(matrix),
               each_numeric_rank_by_letter_cell_per_family_wave=1, literal_solved_value_hits=literal_hits,
               inferred_sha256=sha((OUT/"inferred.jsonl").read_bytes()), audit_script_sha256=sha(Path(__file__).read_bytes()))
    frozen_write(OUT / "pre_key_audit.json", (json.dumps(pre, indent=2) + "\n").encode())
    print("Inferred all 400 keys; literal hits:", len(literal_hits))


def compare():
    pre = json.loads((OUT / "pre_key_audit.json").read_bytes())
    assert pre["inferred_sha256"] == sha((OUT / "inferred.jsonl").read_bytes())
    keys = {r["qid"]:r["gold"] for r in rows(STUDY / "exact_labels.jsonl")}
    inferred = rows(OUT / "inferred.jsonl")
    assert set(keys) == {r["qid"] for r in inferred}
    mismatches = [r["qid"] for r in inferred if [r["answer"]] != keys[r["qid"]]]
    result = dict(**pre, source_keys_sha256=sha((STUDY / "exact_labels.jsonl").read_bytes()), mismatches=mismatches)
    frozen_write(OUT / "summary.json", (json.dumps(result, indent=2) + "\n").encode())
    print(f"Match {len(keys)-len(mismatches)}/{len(keys)}")
    assert not mismatches


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("infer", "compare"))
    OUT.mkdir(exist_ok=True)
    (audit if parser.parse_args().action == "infer" else compare)()
