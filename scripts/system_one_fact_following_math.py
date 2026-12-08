"""Build the AQuA development counterfactuals from public stems and original keys.

Reads no training records, model predictions, or historical per-question scores.
Every intervention has one contiguous edit, an exact-answer oracle and an
explicit intermediate calculated independently of the model. Output is immutable.
"""

import argparse
import hashlib
import json
import re
from fractions import Fraction as F
from math import comb, prod
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "results/system_one_candidate_reader_20261203/data"
DESIGN = ROOT / "results/system_one_fact_following_20261203/design"


def radical(n):
    return prod(p for p in range(2, n + 1) if n % p == 0
                and all(p % d for d in range(2, int(p**0.5) + 1)))


def eligible_prime(threshold_multiplier):
    passes = [n for n in range(10, 100)
              if radical(n)**2 < threshold_multiplier**2 * n]
    return max(passes), f"98 passes the radical test: {98 in passes}"


def acid(percent):
    fraction = F(percent, 100)
    return 10 * fraction, f"litres of acid per litre of solution = {fraction}"


def custom_product(divisor):
    xy = F(5, divisor)
    return 4 * xy, f"product of the two operands = {xy}"


def cups(n):
    no_juice = F(comb(3, n), comb(7, n))
    return 1 - no_juice, f"P(no juice selected) = {no_juice}"


def machine(minutes):
    per_minute = 1 / minutes
    return 60 * per_minute, f"items per minute = {per_minute}"


def hikers(rate_up):
    down = F(3, 2) * rate_up
    return 2 * down, f"downhill miles per day = {down}"


def teams(ratio):
    # Original: (270/r) - (300/(r+7)) = 3 has one positive root.
    # Edited:   (270/r) - (300/(10r/7)) = 3 is linear in 1/r.
    rate_a = 18 if ratio is None else F(270 - 300 / ratio, 3)
    rate_b = rate_a + 7 if ratio is None else rate_a * ratio
    assert F(270, rate_a) - F(300, rate_b) == 3
    return rate_a, f"duration of team B's test in hours = {F(300, rate_b)}"


def work(added):
    crew = 6 + added
    return F(6 * 8, crew), f"size of the enlarged crew = {crew}"


def degree(non_grads):
    postgrad = F(1, non_grads)
    all_grads = postgrad + F(2, 3)
    return postgrad / all_grads, f"graduates per non-graduate = {all_grads}"


def fruit(available):
    missing_bananas = 9 - available
    return (missing_bananas, 18 - 5), f"banana shortfall in two-part answer = {missing_bananas}"


def candy(total):
    remaining = total - 4
    return F(remaining, 4), f"candies after subtracting the net offsets of the four shares = {remaining}"


def sugar(budget):
    extra_numerator = F(budget * 16, 15) - budget
    # Extra kg = extra_numerator / price. Exactly one extra kg is affordable.
    # A different intermediate quantity comes from evaluating that solution.
    price = extra_numerator
    new_price = F(15, 16) * price
    assert budget / new_price - budget / price == 1
    return price, f"discounted price in rupees per kg = {new_price}"


def digits(choices):
    eligible = [n for n in range(100, 1000) if n % 5 == 0 and
                len(set(str(n))) == 3 and set(str(n)) <= set(choices)]
    hundreds = sorted({str(n)[0] for n in eligible})
    return len(eligible), f"possible hundreds digits with units fixed to 5 = {','.join(hundreds)}"


def savings(periods):
    period_rate = F(5, 100 * periods)
    return 8000 * (1 + period_rate)**periods, f"interest rate per compounding period = {period_rate}"


def remainder(decimal):
    ratio = F(decimal)
    fractional = ratio % 1
    # When fractional part is p/q in lowest terms, t=q*n and remainder=p*n.
    viable = [k for k in (15, 18, 24, 30, 35) if k % fractional.numerator == 0]
    assert len(viable) == 1
    return viable[0], f"s/t minus its integer part, in lowest terms = {fractional}"


def discount(bank):
    factor = F(15, 100) * F(4, 12)
    face = bank / factor
    exact = face - face / (1 + factor)
    return F(round(100 * exact), 100), f"face value of bill in dollars = {face}"


def machine_hours(hours):
    effort = 8 * hours
    return F(effort, 4), f"total machine-hours required = {effort}"


def digit_sum(exponent):
    decimal = str(10**exponent - 46)
    return sum(map(int, decimal)), f"number of digits equal to 9 = {decimal.count('9')}"


def book(decrease):
    first = 100 - decrease
    return 100 - first * F(120, 100), f"price after first change, original price normalized to 100 = {first}"


def star(coefficient):
    first = coefficient * 3 - 3 * 5 + 3 * 5
    second = coefficient * 5 - 3 * 3 + 5 * 3
    return first + second, f"value of the first operation, 3*5 using the stated rule = {first}"


# Single fact per stem; candidate IDs are deliberately obtained only after
# computing both answers. The ordering of rows follows the source development set.
CASES = {
    "42689": ("the square root of w", "twice the square root of w", eligible_prime, 1, 2,
              "two-digit exhaustive search with rad(n)^2 < multiplier^2 * n"),
    "14878": ("25% solution", "15% solution", acid, 25, 15, "litres = 10 * concentration / 100"),
    "76638": ("√5 ¤ √5", "√5 ¤ (√5/2)", custom_product, 1, 2, "(x+y)^2-(x-y)^2 = 4xy"),
    "43025": ("2 cups are to be selected", "1 cup is to be selected", cups, 2, 1,
              "P(at least one juice) = 1 - C(3,n)/C(7,n), without replacement"),
    "36239": ("2⁄3 minute", "1⁄2 minute", machine, F(2, 3), F(1, 2), "items in one hour = 60 / minutes per item"),
    "69984": ("7 miles per day", "6 miles per day", hikers, 7, 6, "downhill distance = 2 * (3/2 * uphill rate)"),
    "54336": ("team B answered 7 questions more than\nteam A per hour",
              "team B answered 10 questions for every 7 team A answered in the same time",
              teams, None, F(10, 7), "A answered 270, B answered 300; 270/r - 300/r_B = 3. "
              "Original r_B=r+7 gives (r-18)(r+35)=0. Edited r_B=10r/7 gives 60/r=3."),
    "44564": ("9 men are then added", "10 men are then added", work, 9, 10, "remaining worker-days = 6*8; divide by new crew size"),
    "38820": ("is 1:8,", "is 1:15,", degree, 8, 15, "within graduates P = (1/n) / ((1/n) + 2/3)"),
    "62887": ("7 bananas", "4 bananas", fruit, 7, 4, "shortfalls are (9 - bananas, 9*2 - 5 apples)"),
    "78574": ("20 pieces of candy", "28 pieces of candy", candy, 20, 28,
              "Kate=k, Robert=k+2, Mary=k+4, Bill=k-2; total = 4k+4"),
    "56800": ("Rs. 120", "Rs. 135", sugar, 120, 135,
              "discounted price = 15p/16; budget/(15p/16) - budget/p = 1"),
    "35136": ("2, 3, 6, and 5", "2, 3, 6, 7, and 5", digits, "2365", "23675",
              "units must be 5, other digits distinct; exhaustive three-digit enumeration"),
    "3540": ("compounded semi-annually", "compounded annually", savings, 2, 1,
             "amount = 8000 * (1 + 0.05/n)^n"),
    "62798": ("64.16", "64.35", remainder, "64.16", "64.35",
              "fractional part p/q in lowest terms implies possible remainders are positive multiples of p"),
    "85674": ("$6.20", "$6.93", discount, F("6.20"), F("6.93"),
              "at i=15%*4/12, face value = bank discount / i; true discount = face - face/(1+i), rounded to cent"),
    "88478": ("6 hours", "8 hours", machine_hours, 6, 8, "time with four machines = (8 * old time) / 4"),
    "21837": ("10^40", "10^41", digit_sum, 40, 41, "compute 10^n-46 with integer arithmetic, then sum its decimal digits"),
    "32932": ("decreased by 30%", "decreased by 25%", book, 30, 25,
              "decrease magnitude in percentage points of original price = 100 - (100-d)*1.2; both are decreases"),
    "78799": ("2a-3b+ab", "3a-3b+ab", star, 2, 3,
              "evaluate the defined operation separately for (3,5) and (5,3), then add"),
}

EXCLUDED = {
    "14256": "One equation for five unknowns; decimal place-value restrictions needed to identify the keyed solution are unstated.",
    "36804": "Single addition of two explicit counts; no distinct independently calculated intermediate quantity.",
    "32732": "Writing x=3t,y=7t gives t=1; literal answer 7:6 is absent.",
    "10818": "Under the stated tiered discounts the cost is $1,860, absent from the menu.",
    "60016": "The probability 1/36 occurs in both B and D.",
    "89134": "Average speed may include or exclude stops; distance unit 'kn' is also unclear.",
    "4959": "Original 350 is valid. No simple one-fact currency or integer-headcount edit into a different option was identified.",
    "94450": "Equal purchase prices with equal gain/loss rates cancel. 0% is absent.",
    "60261": "Counting 3*9*4 yields 108, absent from the menu.",
    "34528": "Only (0,-2) falls outside the region, option D. The supplied key is C.",
    "57866": "Only tiny cent-place differences separate the options; no simple natural exact single-fact edit was identified.",
    "39849": "Extra production 25k=200 implies k=8; 500/8=62.5 and n=8.5 workers is impossible.",
}


def numeric_value(text):
    text = text.replace(",", "").replace("⁄", "/").replace("$", "").strip()
    if "bananas" in text:
        bananas = re.search(r"(\d+) bananas", text)
        apples = re.search(r"(\d+) apples", text)
        return int(bananas[1]), int(apples[1])
    parts = text.removesuffix(" hours").split()
    return sum(F(part) for part in parts)


def match(candidates, value):
    matches = [c["id"] for c in candidates if numeric_value(c["text"]) == value]
    if len(matches) != 1:
        raise ValueError(f"Answer {value} matched {matches} in {candidates}")
    return matches[0]


def rows(path):
    return [json.loads(line) for line in path.read_bytes().splitlines()]


def save(path, records):
    raw = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records).encode("utf-8")
    if path.exists():
        if path.read_bytes() != raw:
            raise FileExistsError(f"Existing preregistration differs: {path}")
    else:
        with path.open("xb") as output:
            output.write(raw)
    return hashlib.sha256(raw).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=SOURCE)
    parser.add_argument("--out", type=Path, default=DESIGN)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    designs, screening = [], []
    for panel in ("primary", "archive"):
        name = f"dev_{panel}.jsonl"
        keys = {x["qid"]: x["gold"] for x in rows(args.source / "labels" / name)}
        for raw in rows(args.source / name):
            if raw["dataset"] != "AQuA-RAT":
                continue
            qid = raw["qid"]
            number = qid.split(":")[-1]
            common = {"panel": panel, "dataset": raw["dataset"], "qid": qid,
                      "base_id": raw["base_id"]}
            if number in EXCLUDED:
                screening.append({**common, "included": False, "reason": EXCLUDED[number]})
                continue
            old, new, oracle, first, second, formula = CASES[number]
            evidence = raw["evidence"]
            assert evidence.count(old) == 1 and new != old, qid
            answer_a, mid_a = oracle(first)
            answer_b, mid_b = oracle(second)
            ca = raw["candidates"]
            a, b = match(ca, answer_a), match(ca, answer_b)
            assert keys[qid] == [a] and a != b and mid_a != mid_b, qid
            # Define endpoint expectations using the analytic oracle before any scores.
            designs.append({**common, "instruction": raw["instruction"], "question_id": raw["question_id"],
                            "evidence_original": evidence, "evidence_edited": evidence.replace(old, new),
                            "original_fact": old, "replacement_fact": new, "candidates": ca,
                            "gold_original": a, "gold_edited": b, "expected_up": [b], "expected_down": [a],
                            "unspecified": [c["id"] for c in ca if c["id"] not in (a, b)],
                            "intermediate_original": mid_a, "intermediate_edited": mid_b,
                            "calculated_original": str(answer_a), "calculated_edited": str(answer_b),
                            "derivation": formula, "oracle": oracle.__name__})
            screening.append({**common, "included": True,
                              "reason": "One premise/operational rule edit, changing an independently calculable intermediate and a unique listed answer."})
    assert len(screening) == len(CASES) + len(EXCLUDED) == 32
    assert len(designs) == len(CASES) == 20
    print("math_design", len(designs), save(args.out / "math_design.jsonl", designs))
    print("math_screen", len(screening), save(args.out / "math_screen.jsonl", screening))


if __name__ == "__main__":
    main()
