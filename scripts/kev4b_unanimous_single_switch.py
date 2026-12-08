"""Switch only to a challenger winning every single deletion that keeps it and the original."""
import argparse
import json
from pathlib import Path

from scipy.stats import beta

from kev4b_signal_design import dump, frozen, read, rowkey
from kev4b_three_design import sha


ROOT = Path(__file__).resolve().parents[1]/"results"
DEPTH = ROOT/"kev4b_aqua_depth_20261202"
OUT = ROOT/"kev4b_safe_switch_20261202"/"single"
IDS = list("ABCDE")


def winner(view):
    scores = dict(zip(view["order"],view["logits"],strict=True))
    assert view["order"]==view["display"]
    top = max(scores,key=scores.get)
    return top if sum(v==scores[top] for v in scores.values())==1 else None


def predict():
    OUT.mkdir(exist_ok=True,parents=True)
    path = DEPTH/"test_bundles.jsonl"
    result = []
    for r in read(path):
        original = winner(r["original"])
        assert original and list(r["original"]["order"])==IDS
        wins = {(set(IDS)-set(v["order"])).pop():winner(v) for v in r["single"]}
        assert len(wins)==len(r["single"])==5 and set(wins)==set(IDS)
        candidates = [b for b in IDS if b!=original and
                      all(wins[j]==b for j in IDS if j not in (original,b))]
        assert len(candidates)<=1
        result.append({**{k:r[k] for k in ("dataset","qid","split")},"original":original,
                       "pick":candidates[0] if candidates else original})
    frozen(OUT/"blind.jsonl",dump(result))
    frozen(OUT/"manifest.json",dump([{"inputs":sha(path),"code":sha(Path(__file__)),
        "predictions":sha(OUT/"blind.jsonl"),"n":len(result),
        "rule":"All three four-way menus that retain both original and challenger must choose the challenger uniquely."}]))


def score():
    manifest = read(OUT/"manifest.json")[0]
    assert manifest["predictions"]==sha(OUT/"blind.jsonl") and manifest["code"]==sha(Path(__file__))
    rows=read(OUT/"blind.jsonl")
    labels={rowkey(r):r["gold"][0] for r in read(DEPTH/"test_labels.jsonl")}
    results={}
    for group in ["all",*sorted({r["split"] for r in rows})]:
        qs = rows if group=="all" else [r for r in rows if r["split"]==group]
        old_hits=sum(r["original"]==labels[rowkey(r)] for r in qs)
        changed=[r for r in qs if r["pick"]!=r["original"]]
        rescued=sum(r["pick"]==labels[rowkey(r)] for r in changed)
        harmed=sum(r["original"]==labels[rowkey(r)] for r in changed)
        results[group]={"n":len(qs),"original_correct":old_hits,"changed":len(changed),"rescued":rescued,
                        "harmed":harmed,"changed_wrong_to_wrong":len(changed)-rescued-harmed,
                        "net":rescued-harmed,"harm_rate_if_original_correct":harmed/old_hits,
                        "upper_one_sided_95":float(beta.ppf(.95,harmed+1,old_hits-harmed)) if harmed<old_hits else 1.}
    frozen(OUT/"metrics.json",(json.dumps(results,indent=2)+"\n").encode())
    print(results)


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("action",choices=("predict","score"))
    (predict if ap.parse_args().action=="predict" else score)()
