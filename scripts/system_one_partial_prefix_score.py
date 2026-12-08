"""Score the frozen prefix reading experiment after blind predictions are complete."""
import csv
import hashlib
import io
import json
import math
import re
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
OUT = RESULTS / "system_one_partial_prefix_20261203"
ARMS = ("none", "own", "donor", "filler")
PROTOCOL = ROOT / "configs/system_one_partial_prefix_20261203.json"


def rows(path):
    return [json.loads(line) for line in path.read_bytes().splitlines()]


def key(q):
    return q["dataset"], q["qid"]


def frozen(path, data):
    if path.exists():
        if path.read_bytes() != data:
            raise FileExistsError(path)
        return
    with path.open("xb") as f:
        f.write(data)


def json_bytes(obj):
    return (json.dumps(obj, ensure_ascii=False, allow_nan=False) + "\n").encode()


def csv_bytes(data):
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=list(data[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(data)
    return stream.getvalue().encode("utf-8")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def normalized(text):
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def mentions(text, options):
    text = normalized(text)
    result = []
    for opt in options:
        needle = normalized(opt["text"])
        if needle and re.search(r"(?<!\w)" + re.escape(needle) + r"(?!\w)", text):
            result.append(opt["id"])
    return result


def ci(data, numbers):
    if not data:
        return None, None
    sets = np.array([x["dataset"] for x in data])
    numbers = np.asarray(numbers, dtype=float)
    draw = np.zeros(10000)
    rng = np.random.default_rng(20261203)
    for name in sorted(set(sets)):
        block = numbers[sets == name]
        draw += rng.choice(block, size=(len(draw), len(block))).sum(axis=1)
    return np.quantile(draw/len(data), [.025,.975]).tolist()


def collect(panel):
    public_file = OUT / panel / "strict/panel.jsonl"
    prefix_file = OUT / panel / "strict/interventions.jsonl"
    raw_file = OUT / f"run_{panel}_strict" / "predictions.jsonl"
    label_file = (RESULTS / "system_one_recovery_20261202/panel_labels.jsonl" if panel == "archived"
                  else RESULTS / "system_one_d123_20261202/labels/real_train.jsonl")
    public = {key(x): x for x in rows(public_file)}
    prefixes = {(*key(x), x["budget"]): x for x in rows(prefix_file)}
    labels = {key(x): x["gold"] for x in rows(label_file) if key(x) in public}
    assert len(public) == (28 if panel == "archived" else 48) and public.keys() == labels.keys()
    assert len(prefixes) == len(public)*2
    paired = defaultdict(dict)
    for raw in rows(raw_file):
        k = (*key(raw), raw["budget"])
        arm = raw["condition"]
        assert arm in ARMS and arm not in paired[k]
        paired[k][arm] = raw
    assert prefixes.keys() == paired.keys()
    out = []
    for (dataset, qid, budget), arms in sorted(paired.items()):
        assert set(arms) == set(ARMS) and budget in (32, 96)
        k = dataset,qid
        p = prefixes[dataset,qid,budget]
        n = len(p["own_ids"])
        donor = p["donor_qid"]
        assert n == len(p["donor_ids"]) and n <= budget and donor != qid and (dataset,donor) in public
        gold = labels[k]
        choices = public[k]["candidates"]
        order = [c["id"] for c in choices]
        assert set(gold).issubset(order) and len({x["candidate_keys_sha256"] for x in arms.values()}) == 1
        overlap = {arm: mentions(p[arm+"_text"], choices) for arm in ("own","donor")}
        scored = {}
        for arm, raw in arms.items():
            assert raw["order"] == order and raw["matched_tokens"] == n and raw["donor_qid"] == donor
            assert raw["realized_tokens"] == (0 if arm == "none" else n)
            prob = raw["probabilities"]
            z = raw["logits"]
            pred = max(order,key=z.__getitem__)
            assert pred == raw["prediction"] and abs(sum(prob.values())-1)<1e-4
            zvec=np.array([z[c] for c in order]); mx=max(zvec)
            gl=np.array([z[c] for c in gold]); gm=max(gl)
            logp=float(gm+np.log(np.exp(gl-gm).sum())-mx-np.log(np.exp(zvec-mx).sum()))
            scored[arm] = dict(prediction=pred,correct=pred in gold,logp_gold=logp,
                               prob_gold=sum(prob[c] for c in gold),seconds=raw["seconds"])
        if n == 0:
            assert all(arms[a]["logits"] == arms["none"]["logits"] for a in ARMS)
        out.append(dict(panel=panel,dataset=dataset,qid=qid,budget=budget,matched_tokens=n,donor_qid=donor,
                        gold=gold,own_verbatim_candidate=overlap["own"],donor_verbatim_candidate=overlap["donor"],
                        receiver_gold_verbatim_in_either=any(set(gold)&set(x) for x in overlap.values()),arms=scored))
    for dataset,qid in public:
        # Independent zero-length reference evaluations may differ in wall time only.
        assert paired[dataset,qid,32]["none"]["logits"] == paired[dataset,qid,96]["none"]["logits"]
    return out, {str(f.relative_to(ROOT)):sha(f) for f in (public_file,prefix_file,raw_file,label_file)}


def summary(data, panel, budget, subset, comparator):
    def arm(d,a): return d["arms"][a]
    corr = [int(arm(d,"own")["correct"])-int(arm(d,comparator)["correct"]) for d in data]
    logps = [arm(d,"own")["logp_gold"]-arm(d,comparator)["logp_gold"] for d in data]
    other = [arm(d,comparator)["correct"] for d in data]
    dd = [d["matched_tokens"] for d in data]
    lo, hi = ci(data,corr)
    lpl, lph = ci(data,logps)
    n = len(data)
    return dict(panel=panel,budget=budget,subset=subset,comparator=comparator,n=n,
                correct_own=sum(arm(d,"own")["correct"] for d in data),correct_comparator=sum(other),
                accuracy_delta=(sum(corr)/n if n else None),ci_low=lo,ci_high=hi,
                repaired=corr.count(1),initially_wrong=n-sum(other),harmed=corr.count(-1),initially_correct=sum(other),
                total_top1_change=sum(arm(d,"own")["prediction"] != arm(d,comparator)["prediction"] for d in data),
                mean_logp_delta=(float(np.mean(logps)) if n else None),logp_ci_low=lpl,logp_ci_high=lph,
                zero_length=dd.count(0),median_tokens=(float(np.median(dd)) if n else None),
                full_budget=dd.count(budget),gold_overlap=sum(d["receiver_gold_verbatim_in_either"] for d in data))


def main():
    output = OUT / "analysis"
    output.mkdir(exist_ok=True)
    all_rows, table, hashes = [], [], {}
    for panel in ("archived","blind"):
        data, h = collect(panel)
        hashes.update(h)
        all_rows.extend(data)
        for budget in (32,96):
            sample = [d for d in data if d["budget"] == budget]
            real = [d for d in sample if d["dataset"] != "RegisterMod10"]
            scopes = {"real":real, "real_no_verbatim_gold_in_either":[d for d in real if not d["receiver_gold_verbatim_in_either"]],
                      "real_nonempty":[d for d in real if d["matched_tokens"]]}
            for task in sorted({d["dataset"] for d in sample}):
                scopes[task] = [d for d in sample if d["dataset"] == task]
            for name, selected in scopes.items():
                for comparator in ("none","donor","filler"):
                    table.append(summary(selected,panel,budget,name,comparator))
    primary = [r for r in table if r["subset"] == "real" and r["budget"] == 96 and r["comparator"] in ("none","donor")]
    assert len(primary) == 4
    passed = all(r["accuracy_delta"] >= .05 if r["panel"]=="blind" else r["accuracy_delta"]>0 for r in primary)
    assert not ({(r["dataset"],r["qid"]) for r in all_rows if r["panel"]=="blind"} &
                {(r["dataset"],r["qid"]) for r in all_rows if r["panel"]=="archived"})
    frozen(output/"scored.jsonl",b"".join(json_bytes(d) for d in all_rows))
    frozen(output/"paired.csv",csv_bytes(table))
    frozen(output/"decision.json",json_bytes(dict(pass_to_self_generation=passed,primary=primary,
          n_question_budgets=len(all_rows),n_conditions=len(all_rows)*4,protocol_sha256=sha(PROTOCOL),
          score_sha256=sha(Path(__file__)),inputs=hashes)))
    print("Pass to self generation:",passed)
    for r in primary:
        print(r["panel"],r["comparator"],r["correct_own"],r["correct_comparator"],r["n"])


if __name__ == "__main__":
    main()
