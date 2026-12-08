"""Retrospective gate: switch only to a unanimous non-original top of four fitted perturbation readouts."""
import argparse
from collections import Counter
import json
from pathlib import Path

from scipy.stats import beta, binomtest

from kev4b_signal_design import dump, frozen, read, rowkey
from kev4b_three_design import sha


ROOT = Path(__file__).resolve().parents[1]
STUDY = ROOT/"results/kev4b_aqua_depth_20261202"
DEST = ROOT/"results/kev4b_safe_switch_20261202/consensus"
PROB = STUDY/"scoring/test_blind.jsonl"
BLIND = DEST/"blind.jsonl"
LOCK = DEST/"manifest.json"
ARMS = ("R","D1","D2","D3")
IDS = "ABCDE"


def save(path, value):
    frozen(path,(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+"\n").encode())


def freeze():
    DEST.mkdir(parents=True,exist_ok=True)
    assert json.loads((STUDY/"scoring/test_manifest.json").read_bytes())["predictions"]==sha(PROB)
    predictions = []
    for q in read(PROB):
        raw = q["original_top"]
        picks = {arm:max(IDS,key=lambda c:q["log_prob"][arm][IDS.index(c)]) for arm in ARMS}
        new = picks["R"] if len(set(picks.values()))==1 else raw
        predictions.append({**{k:q[k] for k in ("dataset","qid","split")},"raw":raw,"arms":picks,"chosen":new})
    assert len(predictions)==len(set(map(rowkey,predictions)))==1600
    frozen(BLIND,dump(predictions))
    save(LOCK,{"rule":"Unanimous R/D1/D2/D3 top option, else original raw. All four pre-existing probe packages required.",
        "study":"Retrospective rule on previously scored cohort. No gate fitting, thresholds, or test labels used for decisions.",
        "script_sha256":sha(Path(__file__)),"original_predictions":sha(PROB),"blind":sha(BLIND)})


def summarize(rows, gold):
    n = Counter()
    for q in rows:
        y = gold[rowkey(q)]
        a,b = q["raw"], q["chosen"]
        n["n"]+=1
        n["original_correct"]+=a==y
        n["original_wrong"]+=a!=y
        n["chosen_correct"]+=b==y
        n["switches"]+=a!=b
        n["rescue"]+=(a!=y and b==y)
        n["harm"]+=(a==y and b!=y)
        n["wrong_to_wrong"]+=(a!=y and b!=y and a!=b)
    r,h,k = n["rescue"],n["harm"],n["original_correct"]
    assert n["switches"]==r+h+n["wrong_to_wrong"] and n["chosen_correct"]-k==r-h
    return {**n,"net":r-h,"accuracy_gain":(r-h)/n["n"],
            "p_mcnemar_two_sided":float(binomtest(r,r+h).pvalue) if r+h else 1.,
            "harm_per_original_correct":h/k,
            "harm_one_sided_exact_upper95":float(beta.ppf(.95,h+1,k-h)) if h<k else 1.}


def score():
    f=json.loads(LOCK.read_bytes())
    assert f["blind"]==sha(BLIND) and f["script_sha256"]==sha(Path(__file__))
    rows=read(BLIND)
    source=STUDY/"test_labels.jsonl"
    gold={rowkey(q):q["gold"][0] for q in read(source)}
    assert set(gold)==set(map(rowkey,rows))
    result={"all":summarize(rows,gold),"waves":{w:summarize([q for q in rows if q["split"]==w],gold)
            for w in sorted({q["split"] for q in rows})},"manifest_sha256":sha(LOCK),"key_sha256":sha(source)}
    save(DEST/"summary.json",result)
    print(json.dumps(result))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=("freeze","score"))
    (freeze if p.parse_args().action=="freeze" else score)()
