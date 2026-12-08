"""Create exact five-choice items with audited, answer-blind alternative representations."""
import argparse
from collections import Counter
from fractions import Fraction
from itertools import product
import hashlib
import json
from pathlib import Path
import random
import re

from kev4b_signal_design import dump, frozen, read, rowkey


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/kev4b_invariance_20261202"
SEED = "kev-fixed-five-exact-math-v1"
FAMILIES = ("inventory", "invoice", "mean_score", "tickets", "pumps", "rectangle", "solution", "chase")
IDS = "ABCDE"
INSTRUCTION = "Choose the correct answer to the question from the available choices."


def parameters(name, rng):
    ri = rng.randint
    if name == "inventory":
        return (ri(17, 83), ri(8, 27), ri(18, 90), ri(10, 85))
    if name == "invoice":
        return (100 * ri(4, 56), rng.choice([10, 15, 20, 25, 30, 35]),
                rng.choice([4, 5, 6, 8, 10, 12]))
    if name == "mean_score":
        return (ri(5, 26), ri(52, 78), ri(5, 26), ri(79, 99))
    if name == "tickets":
        adults, children = ri(13, 73), ri(10, 57)
        low, difference = ri(3, 12), ri(3, 13)
        return (adults + children, low, low + difference, adults * (low + difference) + children * low)
    if name == "pumps":
        return (ri(7, 23), ri(4, 13), ri(8, 31), ri(8, 56))
    if name == "rectangle":
        width, difference = ri(14, 59), ri(4, 26)
        return (4 * width + 2 * difference, difference)
    if name == "solution":
        old = rng.choice([5, 10, 15, 20, 25])
        new = rng.choice([30, 35, 40, 45, 50])
        return (ri(20, 225), old, new)
    slow, gap, lead = ri(15, 75), ri(4, 24), ri(2, 12)
    return (slow, slow + gap, lead)


def render(name, fields):
    """Use facts alone. No candidate, answer index, distractor, or solved value is an argument."""
    if name == "inventory":
        c, u, plus, minus = fields
        stem = f"A shop receives {c} cartons with {u} pens in each carton. It then receives {plus} loose pens and sells {minus} pens. Starting from zero stock, how many pens remain?"
        labels = ("cartons", "pens per carton", "loose pens received", "pens sold")
        direct = f"x = {c} * {u} + {plus} - {minus}."
        inverse = f"x + {minus} = {plus} + {u} * {c}."
    elif name == "invoice":
        price, disc, tax = fields
        stem = f"An appliance is listed at {price} dollars. A {disc}% discount is applied first. Sales tax of {tax}% is then charged on the discounted price. What is the final amount in dollars?"
        labels = ("list price in dollars", "discount percent", "tax percent on discounted price")
        direct = f"x = {price} * (1 - {disc}/100) * (1 + {tax}/100)."
        inverse = f"x / (1 + {tax}/100) = {price} - {price} * {disc}/100."
    elif name == "mean_score":
        a, high_a, b, high_b = fields
        stem = f"In a class, {a} students had an average score of {high_a}, and the other {b} students had an average score of {high_b}. What was the average score of the entire class?"
        labels = ("students in first group", "first average", "students in second group", "second average")
        direct = f"x = ({a} * {high_a} + {b} * {high_b}) / ({a} + {b})."
        inverse = f"{a} * (x - {high_a}) = {b} * ({high_b} - x)."
    elif name == "tickets":
        people, low, high, money = fields
        stem = f"A theater sold {people} tickets, all at either the child price of {low} dollars or the adult price of {high} dollars. The total receipts were {money} dollars. How many adult tickets were sold?"
        labels = ("tickets sold", "child ticket price", "adult ticket price", "total receipts")
        direct = f"x = ({money} - {people} * {low}) / ({high} - {low})."
        inverse = f"{high} * x + {low} * ({people} - x) = {money}."
    elif name == "pumps":
        r, delay, s, t = fields
        stem = f"One pump delivers {r} liters per minute for {delay} minutes. A second pump delivering {s} liters per minute then joins it. Both work for another {t} minutes. How many liters have the pumps delivered in total?"
        labels = ("first rate, liters/min", "minutes first pump alone", "second rate, liters/min", "minutes together")
        direct = f"x = {r} * {delay} + ({r} + {s}) * {t}."
        inverse = f"x - {s} * {t} = {r} * ({delay} + {t})."
    elif name == "rectangle":
        perim, diff = fields
        stem = f"A rectangular garden has a perimeter of {perim} meters. Its length exceeds its width by {diff} meters. What is its width in meters?"
        labels = ("perimeter in meters", "length minus width in meters")
        direct = f"x = ({perim}/2 - {diff})/2."
        inverse = f"2 * x + 2 * (x + {diff}) = {perim}."
    elif name == "solution":
        volume, old, new = fields
        stem = f"A technician starts with {volume} kilograms of a solution that is {old}% salt by mass. Pure salt is added without removing any solution. How many kilograms of salt must be added to reach {new}% salt by mass?"
        labels = ("starting mass in kg", "initial salt percent by mass", "required final salt percent by mass")
        direct = f"x = {volume} * ({new} - {old}) / (100 - {new})."
        inverse = f"({volume} * {old}/100 + x) / ({volume} + x) = {new}/100."
    else:
        slow, fast, lead = fields
        stem = f"A bus travels at a constant {slow} kilometers per hour. A car starts from the same place {lead} hours later and follows the same route at {fast} kilometers per hour. How many kilometers does the car travel before it catches the bus?"
        labels = ("bus speed in km/h", "car speed in km/h", "bus head start in hours")
        direct = f"x = {fast} * {slow} * {lead} / ({fast} - {slow})."
        inverse = f"x/{slow} - x/{fast} = {lead}."
    table = "Given quantities:\n" + "\n".join(f"{label}: {v}" for label, v in zip(labels, fields, strict=True))
    return stem, {"table": table, "relation": "Let x denote the requested number. An equivalent relation is " + direct,
                  "inverse": "Let x denote the requested number. It must satisfy " + inverse}


def target(name, p):
    if name == "inventory":
        c, u, a, b = p
        return Fraction(c*u + a - b)
    if name == "invoice":
        base, disc, tax = p
        return Fraction(base*(100-disc)*(100+tax), 10000)
    if name == "mean_score":
        a, m, b, n = p
        return Fraction(a*m + b*n, a+b)
    if name == "tickets":
        n, low, high, total = p
        return Fraction(total-n*low, high-low)
    if name == "pumps":
        r, delay, s, t = p
        return Fraction(r*delay + (r+s)*t)
    if name == "rectangle":
        perim, diff = p
        return Fraction(perim-2*diff, 4)
    if name == "solution":
        volume, old, new = p
        return Fraction(volume*(new-old), 100-new)
    slow, fast, lead = p
    return Fraction(fast*slow*lead, fast-slow)


def correct(name, p, x):
    """Independent conservation constraints for every potential answer."""
    if name == "inventory":
        c, u, a, b = p
        return x+b-a == sum(u for _ in range(c))
    if name == "invoice":
        base, disc, tax = p
        return Fraction(100*x, 100+tax) + Fraction(base*disc, 100) == base
    if name == "mean_score":
        a, m, b, n = p
        return a*(x-m) == b*(n-x)
    if name == "tickets":
        n, low, high, total = p
        return 0 <= x <= n and x*high + (n-x)*low == total
    if name == "pumps":
        r, delay, s, t = p
        return x-s*t == r*(t+delay)
    if name == "rectangle":
        perim, diff = p
        return 2*x+2*(x+diff) == perim
    if name == "solution":
        mass, old, new = p
        return mass*old + 100*x == (mass+x)*new
    slow, fast, lead = p
    return Fraction(x, slow) - Fraction(x, fast) == lead


def make():
    public, keys, supplements, facts = [], [], [], []
    for family in FAMILIES:
        rng = random.Random(f"{SEED}/{family}")
        seen = set()
        for wave in ("one", "two"):
            cells = list(product(range(5), repeat=2))
            rng.shuffle(cells)
            for serial, (letter, rank) in enumerate(cells):
                while True:
                    pars = parameters(family, rng)
                    result = target(family, pars)
                    stem, annotations = render(family, pars)
                    literals = re.findall(r"\d+", stem + " ".join(annotations.values()))
                    if result.denominator == 1 and result > 12 and str(int(result)) not in literals and pars not in seen:
                        break
                seen.add(pars)
                x = int(result)
                # An evenly spaced menu has no exceptional value that identifies the correct choice.
                step = rng.choice([s for s in (1, 2, 3, 4, 5, 7, 10, 15) if x - 4*s > 0])
                values = [x + (i-rank)*step for i in range(5) if i != rank]
                rng.shuffle(values)
                values.insert(letter, x)
                assert [i for i, c in enumerate(values) if correct(family, pars, c)] == [letter]
                qid = f"{family}-{wave}-{serial:02d}"
                head = dict(dataset="ExactMath5", qid=qid)
                public.append(dict(**head, group=f"ExactMath5:{qid}", split="external", source_split=f"{family}/{wave}",
                                   evidence=stem, instruction=INSTRUCTION, question_id="answer",
                                   candidates=[{"id": i, "text": str(c)} for i, c in zip(IDS, values)]))
                keys.append(dict(**head, gold=[IDS[letter]]))
                supplements.append(dict(**head, **annotations))
                facts.append(dict(**head, family=family, wave=wave, operands=pars))
    assert len(public) == len({r["evidence"] for r in public}) == 400
    for name, rows in (("exact_inputs", public), ("exact_labels", keys), ("exact_annotations", supplements), ("exact_facts", facts)):
        frozen(OUT / (name + ".jsonl"), dump(rows))
    print("ExactMath5 gold-independent input representations and exactly checked labels:", len(public))


def combine():
    paths = [OUT / f"{prefix}_{suffix}.jsonl" for prefix in ("natural","exact") for suffix in ("inputs","labels")]
    for suffix in ("inputs", "labels"):
        records = read(OUT / f"natural_{suffix}.jsonl") + read(OUT / f"exact_{suffix}.jsonl")
        assert len(records) == len({rowkey(r) for r in records}) == 1040
        frozen(OUT / f"new_{suffix}.jsonl", dump(records))
    paths.extend([OUT / f"new_{s}.jsonl" for s in ("inputs", "labels")])
    paths.extend([OUT / "exact_annotations.jsonl", OUT / "exact_facts.jsonl", Path(__file__)])
    manifest = {"family_size": 50, "families": FAMILIES, "external_n": 400,
                "balance": "Each family and wave covers each of 25 (correct letter, numeric rank) pairs once.",
                "n_by_dataset": dict(Counter(q["dataset"] for q in read(OUT / "new_inputs.jsonl"))),
                "sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}}
    frozen(OUT / "joint_data_manifest.json", (json.dumps(manifest, indent=2) + "\n").encode())
    print(manifest["n_by_dataset"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("generate", "combine"))
    OUT.mkdir(exist_ok=True, parents=True)
    {"generate": make, "combine": combine}[parser.parse_args().stage]()
