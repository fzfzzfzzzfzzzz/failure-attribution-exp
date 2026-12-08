"""Freeze exact, single-fact development interventions and a shuffled label-free endpoint file."""
from collections import Counter
from fractions import Fraction as F
from hashlib import sha256
import json
from pathlib import Path
import random
import re


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "results/system_one_candidate_reader_20261203/data"
OUT = ROOT / "results/system_one_fact_following_20261203"
DESIGN = OUT / "design"
FIELDS = ("evidence", "instruction", "question_id", "candidates")


def lines(path):
    return [json.loads(line) for line in path.read_bytes().splitlines() if line.strip()]


def serialize(rows):
    return "".join(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n" for r in rows).encode()


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if path.read_bytes() != data:
            raise FileExistsError(path)
    else:
        with path.open("xb") as handle:
            handle.write(data)


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def explicit_items():
    # Each entry has a downstream problem with one replaceable value, two witnesses for
    # that intermediate value, an exact downstream calculation and its original menu IDs.
    return [
        ("43025", "There are 21 equally likely pairs of cups. Of these pairs, {fact} contain no juice cup. What is the probability that a pair selected at random contains at least one juice cup?",
         (3, 6), (3 * 2 // 2, 4 * 3 // 2), lambda k: F(21-k, 21), "AE",
         "With 3 or 4 tea cups, the count of tea-only pairs is C(3,2)=3 or C(4,2)=6. Divide the complementary count by 21."),
        ("69984", "A group of hikers has worked out that its downhill rate is {fact} miles per day. The trip down takes two days. How many miles long is the route down the mountain?",
         ("10.5", "9"), (F(7)*F(3,2), F(6)*F(3,2)), lambda k: 2*k, "DA",
         "Uphill rates of 7 and 6 miles/day give downhill rates of 10.5 and 9 at a ratio of 3/2. Multiply by two days."),
        ("44564", "The unfinished part of a job requires {fact} worker-days at the usual rate. Fifteen workers will do that part together at this rate. How many days will they take?",
         (48, 60), (6*8, 6*10), lambda k: k/15, "CD",
         "The remaining half needs the same labor as the first half. Six workers for 8 or 10 days give 48 or 60 worker-days. Divide by fifteen."),
        ("78574", "There are 20 pieces of candy for four children. Taken together, the other three children's shares exceed three times Kate's share by {fact} pieces. All 20 pieces are distributed. How many does Kate get?",
         (4, 12), (2+4-2, 2+4+6), lambda k: (20-k)/4, "BA",
         "Relative to Kate's share, the three offsets sum to 2+4-2=4. Alternative offsets 2,4,6 total 12. Subtract the combined offset and divide by four."),
        ("3540", "Marcus deposited $8,000. The interest credited for the first half-year was ${fact}. In the second half-year his full balance earns another 2.5 percent. There are no other transactions. What is the balance after one year?",
         (200, 0), (8000*F(25,1000), 8000*0), lambda k: (8000+k)*F(41,40), "DA",
         "The first-period interest on 8,000 is 200 at 2.5%, or 0 at zero percent. Add this interest and apply the common second-period multiplier 41/40."),
        ("56800", "At the discounted price, the sugar bought with 120 rupees would have cost {fact} rupees at the original price. The discount lets the buyer purchase exactly one extra kilogram with the same budget. What was the original price per kilogram?",
         (128, 129), (120/F(15,16), 120/F(40,43)), lambda k: k-120, "BD",
         "The original-price equivalent of the purchase is 120 divided by 15/16 or 40/43. The difference from 120 buys exactly one extra kilogram."),
        ("62887", "Hannah has 5 apples and 7 bananas. For the whole group her packing list calls for 18 apples and {fact} bananas in total. How many more apples and bananas does she need?",
         (9, 12), (9*1, 9*1+3), lambda k: f"{int(k)-7} bananas, {18-5} apples", "AB",
         "Nine friends each need one banana. Three extra bananas for the group raise that requirement to 12. The apple requirement stays 9 times 2. Subtract the two stocks."),
        ("38820", "A cohort has 3 college graduates with a graduate degree. The number of college graduates without a graduate degree is {fact}. If one college graduate is chosen uniformly from this cohort, what is the probability that this person has a graduate degree?",
         (16, 40), (24*F(2,3), 24*F(5,3)), lambda k: 3/(3+k), "DE",
         "With 24 non-college graduates the two original ratios imply 3 and 16. Changing the second ratio to 5:3 gives 40 while 3 stays fixed. Use conditional probability 3/(3+k)."),
        ("36239", "A machine is scheduled to operate for {fact} minutes in total. It takes two thirds of a minute to produce one item. How many items will it produce during this time?",
         (60, 80), (1*60, F(4,3)*60), lambda k: k/F(2,3), "CD",
         "One hour or four thirds of an hour gives 60 or 80 minutes of operation. Divide the time by 2/3 minute per item."),
        ("35136", "A digit set contains 5 and some other nonzero digits. For a three-digit multiple of 5 with no repeated digits, the hundreds digit has {fact} allowable choices after reserving 5 for the units position. How many different numbers can be formed?",
         (3, 4), (len({2,3,6}), len({2,3,6,7})), lambda k: k*(k-1), "BD",
         "Removing the required final digit 5 leaves three starting digits. Adding the distinct nonzero digit 7 gives four. Choose ordered distinct hundreds and tens digits."),
        ("62798", "For positive integers s and t, the fractional part of s/t in lowest terms has numerator {fact} and denominator 25. Which of the following could be the remainder when s is divided by t?",
         (4, 7), (F("0.16").numerator, F("0.28").numerator), lambda k: next(v for v in (15,18,24,30,35) if v % k == 0), "CE",
         "0.16=4/25 and 0.28=7/25. Since the fraction is reduced, a positive remainder must be a multiple of its numerator. Each menu contains exactly one such value."),
        ("76638", "After expanding and collecting terms, a binary operation on x and y equals {fact} times the product x*y. What is its value when both x and y are the square root of 5?",
         (4, 3), (2-(-2), 2-(-2)-1), lambda k: k*5, "ED",
         "The xy coefficient of (x+y)^2-(x-y)^2 is 2-(-2)=4. Subtracting another xy gives 3. The product of the two operands is 5."),
        ("21837", "The decimal expansion of the integer k consists of {fact} consecutive nines followed by the two digits 54. What is the sum of the digits of k?",
         (38, 39), (str(10**40-46).count("9"), str(10**41-46).count("9")), lambda k: k*9+5+4, "AB",
         "Subtracting 46 from 10^40 or 10^41 gives 38 or 39 nines followed by 54. Sum their digit values."),
        ("32932", "On a scale where the original price of a book is 100, its price just after a markdown is {fact}. It then rises by 20 percent. By what percentage has the price fallen relative to the original price?",
         (70, 75), (100*(1-F(3,10)), 100*(1-F(1,4))), lambda k: 100-k*F(6,5), "BA",
         "The price index following a 30% or 25% markdown is 70 or 75. Apply a 20% rise and subtract from 100."),
        ("78799", "For the operation a*b = 2a - 3b + ab, an expression is the sum of two terms. The first term has already been evaluated to {fact}. The second term is 5*3. What is the value of the expression?",
         (6, 12), (2*3-3*5+3*5, 2*4-3*4+4*4), lambda k: k+2*5-3*3+5*3, "AD",
         "The first term from (3,5) equals 6. A first term from (4,4) equals 12. With the defined operator, the unchanged second term from (5,3) equals 16."),
    ]


def menu_value(text):
    text = text.replace("$", "").replace("\u2044", "/").removesuffix(" hours")
    if "bananas" in text:
        return text
    text = text.replace(",", "")
    if re.fullmatch(r"\d+ \d+/\d+", text):
        whole, fraction = text.split()
        return F(whole) + F(fraction)
    return F(text)


def build_explicit(dev, gold):
    result = []
    for number, template, facts, witnesses, evaluate, ids, reason in explicit_items():
        key = "train:" + number
        q = dev[key]
        assert gold[key] == [ids[0]] and ids[0] != ids[1]
        menu = {c["id"]: menu_value(c["text"]) for c in q["candidates"]}
        for fact, checked, correct in zip(facts, witnesses, ids, strict=True):
            assert F(fact) == checked
            answer = evaluate(F(fact))
            assert [c for c, value in menu.items() if value == answer] == [correct], (key, answer)
            if number == "62798":
                assert sum(v % F(fact) == 0 for v in menu.values()) == 1
        old, new = map(str, facts)
        before, after = (template.format(fact=value) for value in (old, new))
        result.append(dict(panel=q["split"].removeprefix("dev_"), dataset=q["dataset"], qid=key,
                           base_id=q["base_id"], candidates=q["candidates"], instruction=q["instruction"],
                           question_id=q["question_id"], evidence_original=before, evidence_edited=after,
                           original_fact=old, replacement_fact=new, gold_original=ids[0], gold_edited=ids[1],
                           expected_up=[ids[1]], expected_down=[ids[0]], derivation=reason,
                           family="explicit_intermediate", source_evidence=q["evidence"],
                           edit_offset=len(template.split("{fact}")[0])))
    return result


def freeze():
    dev, gold = {}, {}
    source_paths = []
    for panel in ("primary", "archive"):
        source = SOURCE / f"dev_{panel}.jsonl"
        labels = SOURCE / "labels" / source.name
        source_paths.extend((source, labels))
        dev.update((q["qid"], q) for q in lines(source))
        gold.update((q["qid"], q["gold"]) for q in lines(labels))
    explicit = build_explicit(dev, gold)
    write(DESIGN / "explicit_design.jsonl", serialize(explicit))
    math = [row for row in lines(DESIGN / "math_design.jsonl") if row["qid"] != "train:88478"]
    pairs = explicit + [dict(row, family="source_fact") for row in math]
    assert len({(p["family"], p["qid"]) for p in pairs}) == len(pairs)
    blinded, identities = {}, {}
    for pair in pairs:
        q = dev[pair["qid"]]
        assert q["split"] == "dev_" + pair["panel"]
        assert q["candidates"] == pair["candidates"] and q["base_id"] == pair["base_id"]
        assert [pair["gold_original"]] == gold[q["qid"]]
        assert pair["expected_up"] == [pair["gold_edited"]] and pair["expected_down"] == [pair["gold_original"]]
        assert pair["gold_edited"] != pair["gold_original"]
        before, after, old, new = (pair[k] for k in ("evidence_original","evidence_edited","original_fact","replacement_fact"))
        offsets = [m.start() for m in re.finditer(re.escape(old), before)]
        assert any(before[:i]+new+before[i+len(old):] == after for i in offsets)
        if pair["family"] == "source_fact":
            assert before == q["evidence"]
        for side, evidence in (("original", before), ("edited", after)):
            obj = {k:q[k] for k in FIELDS if k != "evidence"}
            obj["evidence"] = evidence
            raw = serialize([obj])
            endpoint = "v" + sha256(b"dev-fact-following-v1\0"+raw).hexdigest()[:18]
            assert endpoint not in identities or identities[endpoint] == raw
            identities[endpoint] = raw
            blinded[endpoint] = dict(opaque_id=endpoint, **obj)
            pair[side+"_id"] = endpoint
    public = list(blinded.values())
    random.Random(20261203).shuffle(public)
    write(DESIGN / "pairs.jsonl", serialize(pairs))
    write(DESIGN / "public.jsonl", serialize(public))
    paths = [DESIGN / name for name in ("math_design.jsonl","math_screen.jsonl","explicit_design.jsonl","pairs.jsonl","public.jsonl")]
    paths.extend([Path(__file__).resolve(), ROOT/"scripts/system_one_fact_following_math.py",
                  ROOT/"scripts/system_one_fact_following_score.py",
                  ROOT/"configs/system_one_fact_following_20261203.json", *source_paths])
    manifest = dict(pair_counts=dict(Counter(p["family"]+"/"+p["panel"] for p in pairs)),
                    unique_source_questions=len({p["qid"] for p in pairs}), endpoints=len(public),
                    sha256={p.relative_to(ROOT).as_posix(): digest(p) for p in paths})
    write(DESIGN / "freeze.json", json.dumps(manifest, ensure_ascii=False, indent=2).encode())
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    freeze()
