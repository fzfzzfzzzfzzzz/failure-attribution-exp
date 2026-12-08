"""Freeze text-only native, converted, procedural and non-math evaluation panels."""

import hashlib
import json
import operator
import random
import re
import urllib.request
import zipfile
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from fractions import Fraction
from pathlib import Path

import pyarrow.parquet as pq

from prepare_kev_mcq_deletion import CROSS_REFERENCE, FIGURE_REFERENCE


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data/processed/system_one_math_20261203"
CACHE = ROOT / ".cache/system_one_math_sources"
SOURCE_LOCK = ROOT / "configs/system_one_math_sources_20261203.json"
SEED = "system-one-math-20261203-v1"
LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
VISUAL = re.compile(
    r"https?://|<img\b|!\[|\\includegraphics|\[(?:asy|image|diagram)\]|"
    r"\b(?:in|on|using|from) (?:the|this) (?:accompanying )?"
    r"(?:diagram|figure|picture|graph)\b|"
    r"\b(?:diagram|figure|picture|graph)\s+(?:at (?:the )?(?:right|left)|below|above|shows?|is shown)\b",
    re.I,
)
NUM = re.compile(r"[+-]?\d+(?:,\d{3})*(?:\.\d+)?\Z")
OP = {"+": operator.add, "-": operator.sub, "*": operator.mul, "/": operator.truediv}


def checksum(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def rank(*parts):
    return hashlib.sha256("|".join(map(str, (SEED, *parts))).encode()).hexdigest()


def read_rows(path):
    return [json.loads(s) for s in path.read_text(encoding="utf8").splitlines() if s.strip()]


def freeze(path, data, *, ascii_only=False):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.suffix == ".jsonl":
        body = "".join(json.dumps(r, ensure_ascii=ascii_only) + "\n" for r in data)
    else:
        body = json.dumps(data, indent=2, ensure_ascii=False) + "\n"
    tmp = path.with_suffix(".tmp")
    tmp.write_bytes(body.encode("utf-8"))
    tmp.replace(path)


def sources():
    lock = json.loads(SOURCE_LOCK.read_text(encoding="utf8"))
    CACHE.mkdir(exist_ok=True, parents=True)
    def load(item):
        name, spec = item
        path = CACHE / name
        fallback = ROOT / ".cache/kev_mcq_sources" / name
        if not path.exists() and fallback.exists():
            path = fallback
        if not path.exists():
            with urllib.request.urlopen(spec["url"], timeout=90) as resp:
                payload = resp.read()
            if hashlib.sha256(payload).hexdigest() != spec["sha256"]:
                raise ValueError(f"Download checksum mismatch: {name}")
            path.write_bytes(payload)
        if checksum(path) != spec["sha256"]:
            raise ValueError(f"Cached checksum mismatch: {path}")
        return name, path
    with ThreadPoolExecutor(8) as pool:
        paths = dict(pool.map(load, lock["remote"].items()))
    for name, digest in lock["project"].items():
        if checksum(ROOT / name) != digest:
            raise ValueError(f"Project fixture checksum mismatch: {name}")
    return paths


def row(bench, qid, question, choices, gold, group="native_math", split="test", **meta):
    base = f"{bench}/{qid}"
    return dict(item_id=base+"/original", base_id=base, benchmark=bench,
                group=group, split=split, variant="original", question=question.strip(),
                choices=[v.strip() for v in choices], gold=gold,
                option_ids=list(LETTERS[:len(choices)]), **meta)


def labeled_choices(options):
    texts = []
    for letter, text in zip(LETTERS, options):
        parsed = re.fullmatch(r"\s*\(?\s*"+letter+r"\s*[).]\s*(.*)", text, re.S)
        if not parsed:
            return None
        texts.append(parsed[1])
    return texts


def converted_gsm(paths):
    for i, source in enumerate(pq.read_table(paths["gsm8k.parquet"]).to_pylist()):
        answer = source["answer"]
        raw = answer.rsplit("####", 1)[-1].strip().replace(",", "")
        if not re.fullmatch(r"\d+", raw):
            continue
        gold = int(raw)
        calcs = re.findall(r"<<([^=<>]+)=([+-]?[\d,]+(?:\.\d+)?)>>", answer)
        if not calcs or Fraction(calcs[-1][1].replace(",", "")) != gold:
            continue
        # Ground the distractors in the worked solution, keeping the solution off the prompt.
        error = {}
        for _, val in reversed(calcs[:-1]):
            value = Fraction(val.replace(",", ""))
            if value.denominator == 1 and value >= 0:
                error.setdefault(int(value), "stopped_at_intermediate")
        expr = calcs[-1][0].replace(",", "").strip()
        pair = re.fullmatch(r"(\d+(?:\.\d+)?)\s*([-+*/])\s*(\d+(?:\.\d+)?)", expr)
        if pair:
            a, b = Fraction(pair[1]), Fraction(pair[3])
            for symbol, fn in OP.items():
                if symbol != pair[2] and (symbol != "/" or b):
                    value = fn(a, b)
                    if value.denominator == 1 and value >= 0:
                        error.setdefault(int(value), "wrong_final_operator")
            for value in (a,b):
                if value.denominator == 1:
                    error.setdefault(int(value), "returned_final_operand")
        error.pop(gold, None)
        if len(error) < 3:
            continue
        candidates = [gold, *list(error)[:3]]
        random.Random(rank("gsm", i)).shuffle(candidates)
        yield row("GSM8K-MC", i, source["question"], list(map(str, candidates)), candidates.index(gold),
                  group="converted_math", category="word problem",
                  distractor_origin=[error.get(n, "gold") for n in candidates])


def public_rows(paths, excluded):
    with zipfile.ZipFile(paths["mathqa.zip"]) as f:
        for i, r in enumerate(json.loads(f.read("test.json"))):
            options = re.split(r"(?:^|,\s*)([a-e])\s*\)\s*", r["options"], flags=re.I)
            if options[1::2] != list("abcde") or r["correct"] not in "abcde":
                excluded["MathQA"]["unparsed option labels"] += 1
                continue
            yield row("MathQA", i, r["Problem"], options[2::2], "abcde".index(r["correct"]), category=r["category"])
    for i, r in enumerate(read_rows(paths["aqua_test_26b64ed.jsonl"]), 1):
        opts = labeled_choices(r["options"])
        if opts is None:
            excluded["AQuA-RAT"]["unparsed option labels"] += 1
            continue
        yield row("AQuA-RAT", i, r["question"], opts, LETTERS.index(r["correct"]), category="word problem")
    for subject in ("abstract_algebra","college_mathematics","high_school_mathematics","elementary_mathematics",
                    "high_school_statistics","formal_logic"):
        for i, r in enumerate(pq.read_table(paths[subject+".parquet"]).to_pylist()):
            yield row("MMLU-"+subject, i, r["question"], r["choices"], r["answer"],
                      group="control" if subject == "formal_logic" else "native_math", category=subject)
    for r in pq.read_table(paths["mmlupro.parquet"]).to_pylist():
        if r["category"] == "math":
            assert LETTERS.index(r["answer"]) == r["answer_index"]
            yield row("MMLU-Pro-Math", r["question_id"], r["question"], r["options"], r["answer_index"],
                      category="math", source_subject=r["src"])
    for i, r in enumerate(read_rows(paths["sat.jsonl"])):
        opts = labeled_choices(r["options"] or [])
        if not opts or r["label"] not in LETTERS[:len(opts)]:
            excluded["SAT-Math"]["missing labeled menu"] += 1
            continue
        q = "\n\n".join(s for s in [r["passage"],r["question"]] if s)
        yield row("SAT-Math", i, q, opts, LETTERS.index(r["label"]), category="SAT math")
    for r in read_rows(paths["tal.jsonl"]):
        options = [o[0] for o in r["answer_option_list"] if len(o) == 1]
        ids = [o["aoVal"] for o in options]
        if r["qtype"] != "single_choice" or ids != list(LETTERS[:len(r["answer_option_list"])]) or r["answer_value"] not in ids:
            excluded["TAL-SCQ5K-EN"]["invalid labeled menu"] += 1
            continue
        yield row("TAL-SCQ5K-EN", r["queId"], r["problem"], [o["content"] for o in options],
                  ids.index(r["answer_value"]), category="competition", difficulty=r.get("difficulty"),
                  knowledge_routes=r.get("knowledge_point_routes"))
    yield from converted_gsm(paths)
    for r in read_rows(paths["commonsenseqa.jsonl"]):
        q = r["question"]; opts=q["choices"]; ids=[c["label"] for c in opts]
        assert ids == list(LETTERS[:len(opts)])
        yield row("CommonsenseQA", r["id"], q["stem"], [c["text"] for c in opts], ids.index(r["answerKey"]),
                  group="control", split="validation", category="commonsense")
    folder = ROOT / "results/system_one_d123_20261202"
    labels = {r["qid"]: r["gold"] for r in read_rows(folder/"labels/who_regression.jsonl")}
    for q in read_rows(folder/"who_regression.jsonl"):
        gold = labels[q["qid"]]
        if len(gold) != 1:
            excluded["Who&When-Pro"]["multiple accepted labels"] += 1
            continue
        ids=[c["id"] for c in q["candidates"]]
        question = q["instruction"] + "\n\n" + q["evidence"]
        r = row("Who&When-Pro", q["qid"], question, [c["text"] for c in q["candidates"]], ids.index(gold[0]),
                group="control", split=q["source_split"], category="failure attribution")
        yield dict(r, option_ids=ids)


def numeric(text):
    text = text.strip().replace("−","-")
    if NUM.fullmatch(text):
        return Fraction(text.replace(",", ""))
    if re.fullmatch(r"[+-]?\d+\s*/\s*\d+", text):
        num, den=text.split("/")
        if int(den):
            return Fraction(int(num), int(den))
    return None


def eligible(r):
    if not r["question"] or not 2 <= len(r["choices"]) <= 26 or not 0 <= r["gold"] < len(r["choices"]):
        return "invalid question or gold"
    normalized = [" ".join(x.casefold().split()) for x in r["choices"]]
    if not all(normalized) or len(set(normalized)) != len(normalized):
        return "empty or duplicate option"
    nums = [n for x in r["choices"] if (n := numeric(x)) is not None]
    if len(nums) != len(set(nums)):
        return "numerically equivalent options"
    if r["benchmark"] != "Who&When-Pro":
        text = " ".join([r["question"], *r["choices"]])
        if FIGURE_REFERENCE.search(text) or VISUAL.search(text):
            return "explicit visual or external link"
    return None


def program_trace(lines):
    values, parents = {}, {}
    for line in lines:
        if m := re.fullmatch(r"([A-Z]) = (\d)\.", line):
            name = m[1]; values[name]=int(m[2]); parents[name]=[]
        else:
            m=re.fullmatch(r"([A-Z]) = \(([A-Z]) ([-+*]) ([A-Z0-9])\) mod 10\.", line)
            if not m:
                raise ValueError(f"Unexpected register instruction {line}")
            name, left, op, right=m.groups()
            rhs=int(right) if right.isdigit() else values[right]
            values[name]=OP[op](values[left],rhs) % 10
            parents[name]=[left] if right.isdigit() else [left,right]
    pending,ancestors=list(parents[name]),set()
    while pending:
        v=pending.pop()
        if v not in ancestors:
            ancestors.add(v);pending.extend(parents[v])
    # Only actual computations on the final dependency path count as intermediate states.
    return values[name], sorted({values[v] for v in ancestors if parents[v]})


def registers():
    d123 = ROOT/"results/system_one_d123_20261202"
    d46 = ROOT/"results/system_one_d46_20261203"
    for bench, public, labels in [("D123", d123/"confirm.jsonl", d123/"labels/confirm.jsonl"),
                                  ("D46", d46/"public.jsonl", d46/"labels.jsonl")]:
        keys={r["qid"]: r for r in read_rows(labels)}
        for q in read_rows(public):
            lab=keys[q["qid"]];ids=[c["id"] for c in q["candidates"]]
            condition=q.get("condition","none")
            variant="original" if condition == "none" else condition
            cut=q.get("cut",0)
            base=bench+"/"+q["qid"]
            entry=row("RegisterMod10-"+bench, q["qid"], q["evidence"], [c["text"] for c in q["candidates"]],
                      ids.index(lab["gold"][0]), group="controlled", split=q["split"], category="register arithmetic",
                      shape=q.get("task","chain"),depth=q["depth"],remaining_steps=q.get("remaining_depth",q["depth"]))
            final, intermediates=program_trace(q["operation_lines"])
            assert final==int(entry["choices"][entry["gold"]])==lab["final_value"]
            item = base+"/"+variant+(f"-cut{cut}" if cut else "")
            yield dict(entry, base_id=base,item_id=item,option_ids=ids,variant=variant,cut=cut,
                       intermediate_values=intermediates)


def menus(r):
    choices, ids, gold = r["choices"], r["option_ids"], r["gold"]
    rng = random.Random(rank("menu", r["base_id"]))
    order = list(range(len(ids)))
    shuffled = list(order)
    while shuffled in (order, order[::-1]):
        rng.shuffle(shuffled)
    wrong = [j for j in order if j != gold]
    rng.shuffle(wrong)
    for variant, positions in [("reverse", order[::-1]), ("shuffle", shuffled),
                               ("drop_one", [j for j in order if j not in wrong[:1]]),
                               ("drop_multiple",[j for j in order if j not in wrong[:2]])]:
        yield dict(r,item_id=r["base_id"]+"/"+variant,variant=variant,gold=positions.index(gold),
                   choices=[choices[j] for j in positions],option_ids=[ids[j] for j in positions])
    # A missing ancestor value is an exact plausible procedural distractor. When all ancestor
    # values are already present, use the closest absent mod-10 digit (an off-by-one-type slip).
    vals=list(map(int,choices));truth=vals[gold]
    unseen=set(range(10))-set(vals)
    added=min(unseen, key=lambda k:(k not in r["intermediate_values"], min((k-truth)%10,(truth-k)%10), rank(k,r["base_id"])))
    at=rng.randrange(len(vals)+1)
    yield dict(r,item_id=r["base_id"]+"/add_distractor",variant="add_distractor",
               choices=[*choices[:at],str(added),*choices[at:]],option_ids=[*ids[:at],"extra",*ids[at:]],
               gold=gold+(at<=gold))


def main():
    paths=sources()
    excluded=defaultdict(Counter)
    eligible_by=defaultdict(list)
    seen_stems=set()
    for r in public_rows(paths,excluded):
        reason=eligible(r)
        # MathQA descends from AQuA, and MMLU-Pro reuses MMLU. Remove punctuation/spacing
        # duplicates across native benchmarks and track the remaining lineage in the report.
        key=re.sub(r"[\W_]+","",r["question"].casefold())
        if not reason and key in seen_stems:
            reason="normalized duplicate question across evaluation sources"
        if reason:
            excluded[r["benchmark"]][reason]+=1
            continue
        seen_stems.add(key)
        eligible_by[r["benchmark"]].append(r)
    reg=list(registers())
    cells=defaultdict(list); arms=defaultdict(list)
    for r in reg:
        if r["variant"]=="original":
            cells[r["benchmark"],r["shape"],r["depth"]].append(r)
        else:
            arms[r["base_id"]].append(r)
    for rows in [*cells.values(),*eligible_by.values()]:
        rows.sort(key=lambda r:rank("sample",r["base_id"]))
    def panel(n, nreg, nvariant, cap, who):
        rows=[]
        for bench, pool in eligible_by.items():
            candidates=[r for r in pool if len(r["choices"])<=cap and (bench!="Who&When-Pro" or who)]
            rows.extend(candidates[:n])
        for (bench,_,_), pool in cells.items():
            for i,r in enumerate(pool[:nreg]):
                rows.append(r)
                if i<nvariant and bench=="RegisterMod10-D46":
                    rows.extend(arms[r["base_id"]]);rows.extend(menus(r))
        return sorted(rows,key=lambda r:rank("display",r["item_id"]))
    panels={"core":panel(32,12,4,10,True), "compact":panel(4,2,1,10,True),
            "extended":panel(256,64,20,10,True)}
    # Smoke inputs are explicitly keyed independently of the formal sampling rank.
    smoke=[]
    for shape,depth in [("chain",1),("chain",8),("dag",2),("dag",4)]:
        r=min(cells["RegisterMod10-D46",shape,depth],key=lambda r:r["base_id"])
        smoke.append({k:v for k,v in r.items() if k not in ("cut","intermediate_values")})
    # Preserve the original four-line smoke contract, including its field ordering.
    smoke_order="item_id base_id benchmark group category split question choices option_ids gold variant shape depth remaining_steps".split()
    panels["smoke"]=[{k:r[k] for k in smoke_order} for r in smoke]
    names=list(panels)
    for name in names:
        rows=panels[name]
        assert len(rows)==len({r["item_id"] for r in rows})
        for r in rows:
            assert 0<=r["gold"]<len(r["choices"])==len(r["option_ids"])==len(set(r["option_ids"]))
        freeze(OUT/(name+".jsonl"),rows)
    assert {r["item_id"] for r in panels["compact"]}<={r["item_id"] for r in panels["core"]}
    assert {r["item_id"] for r in panels["core"]}<={r["item_id"] for r in panels["extended"]}
    summary={n:dict(n=len(rows),bases=len({r["base_id"] for r in rows}),sha256=checksum(OUT/(n+".jsonl")),
                    by_benchmark=Counter(r["benchmark"] for r in rows),
                    original=Counter(r["benchmark"] for r in rows if r["variant"]=="original"),
                    variants=Counter(r["variant"] for r in rows)) for n,rows in panels.items()}
    freeze(OUT/"manifest.json",dict(seed=SEED,lock_sha256=checksum(SOURCE_LOCK),sets=summary,
                                    eligible={k:len(v) for k,v in eligible_by.items()},excluded=excluded))
    # Disjoint execution shards of the same frozen core, preserving its order and labels.
    for name,keep_native in [("native320",True),("core_non_native",False)]:
        freeze(OUT/(name+".jsonl"),[r for r in panels["core"] if (r["group"]=="native_math")==keep_native],
               ascii_only=keep_native)
    print({k:(v["n"],v["bases"]) for k,v in summary.items()})


if __name__=="__main__":
    main()
