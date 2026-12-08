"""Apply the four-option duel rules blind, then score the two locked test panels."""

import argparse
import json
from collections import Counter
from itertools import combinations, permutations
from pathlib import Path

import numpy as np
from scipy.special import softmax

from kev4b_signal_design import dump, frozen, read, rowkey
from kev4b_three_design import sha


ROOT = Path(__file__).resolve().parents[1]
STUDY = ROOT / "results/kev4b_cross_benchmark_20261202"
OUT = STUDY / "scoring"
PLAN_FILE = ROOT / "configs/kev4b_cross_benchmark_duels_20261202.json"
PLAN = json.loads(PLAN_FILE.read_bytes())
IDS = "ABCD"
PARTS = ("arc", "race")
CONTRASTS = PLAN["contrasts"]


def save(path, data):
    frozen(path, (json.dumps(data, ensure_ascii=False, allow_nan=False, indent=2) + "\n").encode())


def lock():
    OUT.mkdir(parents=True, exist_ok=True)
    save(OUT / "plan.json", {"protocol_sha256": sha(PLAN_FILE), "scorer_sha256": sha(Path(__file__))})


def logits(view):
    order = view["order"]
    assert order == view["display"] and len(set(order)) == len(order) == len(view["logits"])
    assert np.isfinite(view["logits"]).all()
    return dict(zip(order, view["logits"], strict=True))


def pick(row):
    z = logits(row["original"])
    assert list(z) == row["pool"] == list(IDS)
    pairs = {tuple(v["order"]): logits(v) for v in row["pairs"]}
    assert len(row["pairs"]) == 12 and set(pairs) == set(permutations(IDS, 2))
    wins = dict.fromkeys(IDS, 0)
    u = dict.fromkeys(IDS, 0.)
    flips = ties = 0
    for a, b in combinations(IDS, 2):
        ab, ba = pairs[a,b], pairs[b,a]
        first, second = ab[a] - ab[b], ba[a] - ba[b]
        wins[a] += int(min(first, second) > 0)
        wins[b] += int(max(first, second) < 0)
        flips += int(first * second < 0)
        ties += int(first == 0 or second == 0)
        utility_term = (first + second) / (2 * len(z))
        u[a] += utility_term
        u[b] -= utility_term
    assert sum(wins.values()) + flips + ties == 6
    original = max(IDS, key=z.get)
    leader = max(IDS, key=lambda i: (wins[i], z[i]))
    near_max = [i for i in IDS if max(u.values()) - u[i] <= 1e-12]
    margin = max(near_max, key=z.get)
    p = float(softmax(list(z.values())).max())
    return {**{k:row[k] for k in ("dataset","qid","group","split","source_split")},
            "original_logits":z, "top_probability":p, "win_counts":wins, "utilities":u,
            "split_order_pairs":flips, "tie_pairs":ties,
            "choices":{"original":original, "wins":leader, "margin":margin,
                       "wins_low80":leader if p < .8 else original}}


def predict(part):
    lock()
    bundle = STUDY / f"{part}_bundles.jsonl"
    public = STUDY / f"{part}_inputs.jsonl"
    rows, inputs = read(bundle), read(public)
    assert [rowkey(q) for q in rows] == [rowkey(q) for q in inputs]
    assert len(set(map(rowkey, rows))) == len(rows) == 600
    for row, source in zip(rows, inputs, strict=True):
        assert all(row[k] == source[k] for k in ("group","split","source_split"))
    outpath = OUT / f"{part}_blind.jsonl"
    frozen(outpath, dump([pick(q) for q in rows]))
    save(OUT / f"{part}_manifest.json", {"n":len(rows), "predictions":sha(outpath),
         "bundle":sha(bundle), "inputs":sha(public), "lock":sha(OUT/"plan.json")})


def sign_p(net):
    # Equal-probability sign flips of independent question/passage contributions.
    magnitudes = Counter(abs(int(x)) for x in net if x)
    dist = {0:1}
    for mag, repeat in magnitudes.items():
        for _ in range(repeat):
            nxt = Counter()
            for score, count in dist.items():
                nxt[score - mag] += count
                nxt[score + mag] += count
            dist = nxt
    cutoff = abs(sum(net))
    return sum(v for k,v in dist.items() if abs(k) >= cutoff) / sum(dist.values())


def score_panel(rows, key_rows, part):
    gold = {rowkey(q): q["gold"][0] for q in key_rows}
    assert all(len(q["gold"]) == 1 and q["gold"][0] in list(IDS) for q in key_rows)
    assert len(rows) == len(gold) == len(key_rows) and set(map(rowkey, rows)) == set(gold)
    y = np.asarray([gold[rowkey(q)] for q in rows])
    methods = list(rows[0]["choices"])
    answers = {m:np.asarray([q["choices"][m] for q in rows]) for m in methods}
    hits = {m:(answers[m] == y).astype(int) for m in methods}
    deltas = np.column_stack([hits[a] - hits[b] for a,b in CONTRASTS])
    group = np.asarray([q["qid"] if part == "arc" else q["group"] for q in rows])
    wave = np.asarray([q["split"] for q in rows])
    for name in np.unique(group):
        assert len(set(wave[group == name])) == 1
    rng = np.random.default_rng(PLAN["bootstrap_seed"] + PARTS.index(part))
    bootstrap = np.zeros((10000,len(CONTRASTS)), dtype=int)
    denominator = np.zeros(10000, dtype=int)
    group_nets = []
    wave_scores = {}
    for tag in np.unique(wave):
        take = wave == tag
        names, gid = np.unique(group[take], return_inverse=True)
        grouped = np.zeros((len(names),len(CONTRASTS)),dtype=int)
        np.add.at(grouped, gid, deltas[take])
        group_nets.extend(grouped)
        sizes = np.bincount(gid)
        mult = rng.multinomial(len(names), np.full(len(names),1/len(names)), size=10000)
        bootstrap += mult @ grouped
        denominator += mult @ sizes
        wave_scores[str(tag)] = {"n":int(sum(take)), "groups":len(names),
                                 "correct":{k:int(v[take].sum()) for k,v in hits.items()}}
    ci = np.quantile(bootstrap / denominator[:,None], [.025,.975], axis=0).T
    group_nets = np.array(group_nets)
    tests = {}
    for j,(a,b) in enumerate(CONTRASTS):
        rescue, harm = int(sum(deltas[:,j]>0)), int(sum(deltas[:,j]<0))
        changed = int(sum(answers[a] != answers[b]))
        tests[f"{a} vs {b}"] = {"rescue":rescue, "harm":harm, "changed":changed,
                                "changed_still_wrong":changed-rescue-harm,
                                "delta":float(deltas[:,j].mean()), "ci95":ci[j].tolist(),
                                "p_exact":sign_p(group_nets[:,j])}
    low = np.array([q["top_probability"] < .8 for q in rows])
    return {"n":len(rows), "groups":len(set(group)), "correct":{k:int(v.sum()) for k,v in hits.items()},
            "eligible_low80":int(low.sum()), "low80_correct":{k:int(v[low].sum()) for k,v in hits.items()},
            "split_order_pairs":sum(q["split_order_pairs"] for q in rows), "tie_pairs":sum(q["tie_pairs"] for q in rows),
            "waves":wave_scores, "contrasts":tests}


def score():
    lock()
    for part in PARTS:
        manifest = json.loads((OUT / f"{part}_manifest.json").read_bytes())
        assert manifest["predictions"] == sha(OUT / f"{part}_blind.jsonl")
        assert manifest["bundle"] == sha(STUDY / f"{part}_bundles.jsonl")
        assert manifest["inputs"] == sha(STUDY / f"{part}_inputs.jsonl")
        assert manifest["lock"] == sha(OUT/"plan.json")
    metrics = {part:score_panel(read(OUT / f"{part}_blind.jsonl"),
                                read(STUDY / f"{part}_labels.jsonl"),part) for part in PARTS}
    tests = [v for panel in metrics.values() for v in panel["contrasts"].values()]
    bound = 0.
    for i,test in enumerate(sorted(tests,key=lambda t:t["p_exact"])):
        bound = max(bound, min(1.,(len(tests)-i)*test["p_exact"]))
        test["p_holm"] = bound
    save(OUT / "metrics.json", metrics)
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("lock","predict","score"))
    parser.add_argument("dataset", nargs="?", choices=PARTS)
    args = parser.parse_args()
    if args.action == "predict":
        if args.dataset is None:
            parser.error("predict requires a dataset")
        predict(args.dataset)
    elif args.action == "lock":
        lock()
    else:
        score()
