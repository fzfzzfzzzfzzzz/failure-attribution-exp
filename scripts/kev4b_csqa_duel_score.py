"""Freeze three label-free CommonsenseQA rules, then compare them on the same questions."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.special import softmax
from scipy.stats import binomtest

from kev4b_duel_replication_diagnostics import predict as duel_scores
from kev4b_signal_design import dump, frozen, read, rowkey
from kev4b_three_design import sha


ROOT = Path(__file__).resolve().parents[1]
STUDY = ROOT / "results/kev4b_csqa_duels_20261202"
OUT = STUDY / "scoring"
PLAN = ROOT / "configs/kev4b_csqa_duels_20261202.json"
PARTS = ("dev", "train")
IDS = list("ABCDE")
PRIMARY = (("wins", "original"), ("margin", "original"), ("margin", "wins"))
SECONDARY = (("four_override", "original"), ("wins_low80", "original"), ("margin_low80", "original"))
N_BOOT = 10000


def save(path, value):
    frozen(path, (json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False)+"\n").encode())


def lock():
    OUT.mkdir(exist_ok=True, parents=True)
    save(OUT / "plan.json", {"plan": sha(PLAN), "implementation": sha(Path(__file__)),
         "graph_implementation": sha(Path(__file__).with_name("kev4b_duel_replication_diagnostics.py")),
         "seed": 822601, "primary": PRIMARY, "secondary": SECONDARY})


def select(q):
    original = q["original"]
    assert original["order"] == original["display"] == IDS
    r, _, u = duel_scores(q)
    z = np.asarray(original["logits"], dtype=float)
    top = r["original"]
    p = float(softmax(z)[top])
    w, m = r["dense_wins"], r["dense_utils"]
    choices = dict(original=top, wins=w, margin=m, four_override=r["four_override"],
                   wins_low80=w if p < .8 else top, margin_low80=m if p < .8 else top)
    count = r["counts"]
    return {**{k:q[k] for k in ("dataset","qid","group","split","source_split","pool")},
            "choices": {k: IDS[v] for k,v in choices.items()}, "original_logits": z.tolist(),
            "utilities": u.tolist(), "win_counts": count, "top_probability": p,
            "tied_for_most_wins": count.count(max(count)), "split_order_pairs": r["order_flip_edges"],
            "ties_in_pair": r["tied_edges"]}


def predict(part):
    source = STUDY / f"{part}_bundles.jsonl"
    public = STUDY / f"{part}_inputs.jsonl"
    bundles, inputs = read(source), read(public)
    assert list(map(rowkey, bundles)) == list(map(rowkey, inputs))
    assert len({rowkey(r) for r in bundles}) == len(bundles) == len({r["group"] for r in inputs})
    assert {q["source_split"] for q in inputs} == {part}
    rows = [select(q) for q in bundles]
    dest = OUT / f"{part}_blind.jsonl"
    frozen(dest, dump(rows))
    save(OUT / f"{part}_manifest.json", {"n": len(rows), "bundle": sha(source),
         "public": sha(public), "predictions": sha(dest), "plan": sha(OUT / "plan.json")})


def paired(y, selected, alternate, take):
    a, b = selected[take], alternate[take]
    g = y[take]
    rescue = int(np.sum((a==g) & (b!=g)))
    harm = int(np.sum((b==g) & (a!=g)))
    changed = int(np.sum(a!=b))
    return {"n": len(g), "chosen_correct": int(sum(a==g)), "reference_correct": int(sum(b==g)),
            "rescue": rescue, "harm": harm, "changed": changed, "still_wrong": changed-rescue-harm,
            "delta": (rescue-harm)/len(g) if len(g) else None}


def panel(qs, keys, concepts, seed):
    n = len(qs)
    y = np.array([keys[rowkey(q)] for q in qs])
    selections = {k:np.array([q["choices"][k] for q in qs]) for k in qs[0]["choices"]}
    ix = np.arange(n)
    hits = np.stack([selections[a]==y for a in selections], axis=1).astype(int)
    cols = list(selections)
    metrics = {a: {"correct": int(hits[:,i].sum()), "accuracy":float(hits[:,i].mean())}
               for i,a in enumerate(cols)}
    waves = np.array([q["split"] for q in qs])
    contrasts = [*PRIMARY, *SECONDARY]
    diffs = np.stack([hits[:,cols.index(a)]-hits[:,cols.index(b)] for a,b in contrasts], axis=1)
    rng = np.random.default_rng(seed)
    boot = np.zeros((N_BOOT,len(contrasts)))
    for wave in np.unique(waves):
        indices = np.flatnonzero(waves==wave)
        mult = rng.multinomial(len(indices),np.full(len(indices),1/len(indices)),size=N_BOOT)
        boot += mult @ diffs[indices]
    lo,hi = np.quantile(boot/n,[.025,.975],axis=0)
    result = {}
    for j,(a,b) in enumerate(contrasts):
        v = paired(y,selections[a],selections[b],ix)
        disc = v["rescue"]+v["harm"]
        v["p_exact"] = float(binomtest(v["rescue"],disc,.5).pvalue) if disc else 1.
        v["ci95"] = [float(lo[j]),float(hi[j])]
        result[f"{a} vs {b}"] = v
    top_p = np.array([q["top_probability"] for q in qs])
    bands = {}
    for tag,low,high in (("under_50",0,.5),("50_80",.5,.8),("80_95",.8,.95),("95_plus",.95,1.01)):
        take = np.flatnonzero((top_p>=low) & (top_p<high))
        bands[tag] = {f"{a} vs {b}":paired(y,selections[a],selections[b],take) for a,b in PRIMARY}
    counts = np.asarray([q["win_counts"] for q in qs])
    orig_z = np.asarray([q["original_logits"] for q in qs])
    balanced = np.argsort(-orig_z, axis=1, kind="stable")
    ranks = np.argsort(balanced,axis=1)+1
    truth = np.asarray(IDS)[None,:] == y[:,None]
    gradient = {}
    for name,mask in (("all",ranks>0),("original_runner",ranks==2)):
        gradient[name] = [{"wins":v,"correct":int(np.sum(truth & mask & (counts==v))),
                           "candidates":int(np.sum(mask & (counts==v)))} for v in range(5)]
    tie_break = np.array([q["tied_for_most_wins"] for q in qs])
    reason = {}
    for name,keep in (("unique_win_leader",tie_break==1),("tied_win_leaders",tie_break>1)):
        reason[name] = paired(y,selections["margin"],selections["wins"],np.flatnonzero(keep))
    out = {"n":n, "methods":metrics, "contrasts":result,"by_original_confidence":bands,"win_gradient":gradient,
           "margin_vs_wins_by_tie":reason,
           "matchups":{"total":10*n,"split_order":sum(q["split_order_pairs"] for q in qs),
                       "with_tie":sum(q["ties_in_pair"] for q in qs)}}
    if concepts:
        groups = [concepts[q["qid"]] for q in qs]
        names, gid = np.unique(groups, return_inverse=True)
        totals = np.zeros((len(names),len(contrasts)))
        np.add.at(totals,gid,diffs)
        sizes = np.bincount(gid)
        weights = rng.multinomial(len(names),np.full(len(names),1/len(names)),size=N_BOOT)
        qlo,qhi = np.quantile((weights@totals)/(weights@sizes)[:,None],[.025,.975],axis=0)
        out["concept_clusters"] = {"count":len(names),"largest":int(sizes.max()),"ci95":{
            f"{a} vs {b}":[float(qlo[j]), float(qhi[j])] for j,(a,b) in enumerate(contrasts)}}
    return out


def score():
    for part in PARTS:
        p = OUT / f"{part}_blind.jsonl"
        mark = json.loads((OUT / f"{part}_manifest.json").read_bytes())
        assert mark["predictions"]==sha(p) and mark["plan"]==sha(OUT / "plan.json")
    outputs = {}
    tests = {}
    for j,part in enumerate(PARTS):
        rows = read(OUT / f"{part}_blind.jsonl")
        key_rows = read(STUDY / f"{part}_labels.jsonl")
        gold = {rowkey(q):q["gold"][0] for q in key_rows}
        assert len(rows)==len(gold)==len(key_rows) and {rowkey(r) for r in rows}==set(gold)
        concepts = read(STUDY / f"{part}_concepts.jsonl")
        mapping = {r["qid"]:r["question_concept"] for r in concepts}
        assert set(mapping)=={q["qid"] for q in rows} and all(mapping.values())
        summary = {"all":panel(rows,gold,mapping,822601+j)}
        for i,wave in enumerate(("confirm","reserve")):
            summary[wave] = panel([q for q in rows if q["split"]==wave],gold,None,822610+2*j+i)
        for a,b in PRIMARY:
            name = f"{a} vs {b}"
            tests[(part,name)] = summary["all"]["contrasts"][name]["p_exact"]
        outputs[part] = summary
    bound = 0.
    for i,(ref,p) in enumerate(sorted(tests.items(),key=lambda s:s[1])):
        bound = max(bound,min(1.,(len(tests)-i)*p))
        part,name = ref
        outputs[part]["all"]["contrasts"][name]["holm_p_six_tests"] = bound
    for part,summary in outputs.items():
        save(OUT / f"{part}_summary.json",summary)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=("freeze","predict","score","select"))
    parser.add_argument("--part",choices=PARTS)
    parser.add_argument("--input",type=Path)
    args = parser.parse_args()
    if args.action=="select":
        if not args.input:
            parser.error("select requires --input with unlabeled five-way and duel scores")
        for q in read(args.input):
            r = select(q)
            print(json.dumps({k:r[k] for k in ("qid","choices","win_counts","utilities")},ensure_ascii=True))
    else:
        lock()
        if args.action=="predict":
            if not args.part:
                parser.error("predict requires --part")
            predict(args.part)
        if args.action=="score":
            score()
