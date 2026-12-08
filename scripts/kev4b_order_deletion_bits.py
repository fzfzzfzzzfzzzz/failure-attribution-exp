"""Score four calibrated readouts of archived native KEV menus in bits per question."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.special import log_softmax, logsumexp
from scipy.stats import rankdata

import kev4b_fourway_pair_data as pair
import kev4b_fourway_single_data as single
from kev4b_probability_model import fit_listwise, gap
from kev4b_signal_design import dump, frozen, read, rowkey
from kev4b_three_design import sha


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/kev4b_order_deletion_bits_20261202"
PLAN = ROOT / "configs/kev4b_order_deletion_bits_20261202.json"
SPEC = json.loads(PLAN.read_bytes())
IDS = "ABCDE"
ARMS = {"P":[0,1,2], "PR":[0,1,2,3,4,5], "PD":[0,1,2,6,7,8], "PRD":list(range(9))}
TERMS = ["risk", "alternative", "total"]
SOURCES = {"single":(single.load_panels, single.LABELS["old"], single.LABELS["new"]),
           "pair":(pair.load_panels, pair.TRAIN_LABELS, pair.EVAL_LABELS)}
LN2 = np.log(2)


def save(name, value):
    frozen(OUT / name, (json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2)+"\n").encode())


def block(original, menus):
    # Candidate statistics relative to exactly the same surviving alternatives.
    accumulated = np.zeros((5,3))
    appearances = np.zeros(5,dtype=int)
    for v in menus:
        ix = np.array([IDS.index(c) for c in v["order"]])
        new, old = np.asarray(v["logits"]), original[ix]
        residual = (new - new.mean()) - (old - old.mean())
        # Average ranks implement half credit on ties. Higher score has higher rank.
        win_shift = (rankdata(new) - rankdata(old)) / (len(ix)-1)
        accumulated[ix] += np.column_stack((residual, np.abs(residual), win_shift))
        appearances[ix] += 1
    assert np.all(appearances == appearances[0]) and appearances[0] > 0
    return accumulated / appearances[:,None]


def matrix(row):
    z = np.asarray(row["original"]["logits"])
    assert row["pool"] == row["original"]["order"] == list(IDS)
    x = np.column_stack((log_softmax(z), -rankdata(-z), gap(z),
                         block(z,row["orders"]), block(z,row["deletions"])))
    assert np.isfinite(x).all()
    return x - x.mean(axis=0)


def labels(path):
    rows = read(path)
    ys = {rowkey(r):IDS.index(r["gold"][0]) for r in rows if len(r["gold"])==1 and r["gold"][0] in list(IDS)}
    return ys


def predict():
    OUT.mkdir(parents=True, exist_ok=True)
    primary_code = Path(__file__)
    archive_paths = [single.SOURCE/f"{k}_bundles.jsonl" for k in ("old","new")] + pair.BUNDLE_PATHS
    hashes = {p.relative_to(ROOT).as_posix():sha(p) for p in [
        PLAN,primary_code,Path(single.__file__),Path(pair.__file__),Path(fit_listwise.__code__.co_filename),*archive_paths]}
    save("plan_lock.json", hashes)
    groups = {}
    for design,(load_panels,learn_labels,_) in SOURCES.items():
        train, test = load_panels()
        assert len(set(map(rowkey,test)))==len(test)==len({r["group"] for r in test})
        train_keys = labels(learn_labels)
        matrices = {rowkey(r):matrix(r) for r in train+test}
        groups[design] = {k:set(map(rowkey,rows)) for k,rows in (("train",train),("test",test))}
        models = {}
        predictions = []
        for dataset in sorted({r["dataset"] for r in train}):
            fitting = [r for r in train if r["dataset"]==dataset]
            x = np.stack([matrices[rowkey(r)] for r in fitting])
            y = np.array([train_keys[rowkey(r)] for r in fitting])
            params = {name:fit_listwise(x[:,:,columns], y) for name,columns in ARMS.items()}
            models[dataset] = {"train_n":len(fitting),"arms":params}
            for r in test:
                if r["dataset"] != dataset:
                    continue
                xi = matrices[rowkey(r)]
                prob = {}
                for name,columns in ARMS.items():
                    fit = params[name]
                    prob[name] = log_softmax((xi[:,columns]/fit["scale"]) @ fit["w"]).tolist()
                predictions.append({**{k:r[k] for k in ("dataset","qid","group","split")},
                    "original_top":IDS[np.argmax(r["original"]["logits"])], "log_prob":prob})
        save(f"{design}_fits.json",models)
        frozen(OUT/f"{design}_blind.jsonl",dump(predictions))
        save(f"{design}_manifest.json",{"n":len(predictions), "train_label_sha":sha(learn_labels),
            "blind_sha":sha(OUT/f"{design}_blind.jsonl"),"fit_sha":sha(OUT/f"{design}_fits.json"),
            "plan_lock":sha(OUT/"plan_lock.json")})
    overlap = {f"single_{a}_pair_{b}":len(s & groups["pair"][b])
               for a,s in groups["single"].items() for b in ("train","test")}
    save("cohort_overlap.json",overlap)


def vectors(rows, gold):
    y = np.array([gold[rowkey(r)] for r in rows])
    a = np.array([IDS.index(r["original_top"]) for r in rows])
    ix = np.arange(len(y))
    wrong = y != a
    scores = {}
    metrics = {}
    for arm in ARMS:
        lp = np.array([r["log_prob"][arm] for r in rows])
        assert np.isfinite(lp).all() and np.allclose(logsumexp(lp,axis=1),0,atol=1e-12)
        rest = lp.copy()
        rest[ix,a] = -np.inf
        log_rest = logsumexp(rest,axis=1)
        log_event = np.where(wrong,log_rest,lp[ix,a])
        log_other = np.where(wrong,lp[ix,y] - log_rest,0.)
        scores[arm] = np.column_stack((log_event,log_other,lp[ix,y]))/LN2
        assert np.allclose(scores[arm][:,0] + scores[arm][:,1], scores[arm][:,2],rtol=0,atol=1e-12)
        metrics[arm] = {"mean_bits":float(-scores[arm][:,2].mean()),"correct":int(sum(lp.argmax(axis=1)==y))}
    return scores,metrics,wrong


def evaluate(rows, gold, seed):
    scores,metrics,wrong = vectors(rows,gold)
    differences = {c:scores[a]-scores[b] for c,(a,b) in SPEC["contrasts"].items()}
    differences["nonadditivity"] = differences["RD/P"] - differences["R/P"] - differences["D/P"]
    deltas = np.stack(list(differences.values()),axis=1)
    n = len(rows)
    rng = np.random.default_rng(seed)
    draws = np.zeros((10000,len(differences),3))
    waves = np.array([q["split"] for q in rows])
    for w in sorted(set(waves)):
        take = waves == w
        k = int(take.sum())
        counts = rng.multinomial(k,np.full(k,1/k),size=len(draws))
        draws += (counts @ deltas[take].reshape(k,-1)).reshape(draws.shape)
    ci = np.quantile(draws/n,[.025,.975],axis=0)
    stats = {}
    for j,(name,vals) in enumerate(differences.items()):
        stats[name] = {t:{"mean":float(vals[:,i].mean()), "ci95":ci[:,j,i].tolist()} for i,t in enumerate(TERMS)}
        stats[name]["alternative_per_original_error"] = float(vals[wrong,1].mean()) if wrong.any() else None
    return {"n":n,"original_wrong":int(wrong.sum()),"waves":{str(w):int((waves==w).sum()) for w in set(waves)},
            "arms":metrics,"contrasts":stats}


def score():
    for design in SOURCES:
        man = json.loads((OUT/f"{design}_manifest.json").read_bytes())
        assert man["blind_sha"] == sha(OUT/f"{design}_blind.jsonl") and man["plan_lock"] == sha(OUT/"plan_lock.json")
    result = {}
    for di,(design,(_,_,keyfile)) in enumerate(SOURCES.items()):
        rows = read(OUT/f"{design}_blind.jsonl")
        keys = labels(keyfile)
        result[design] = {}
        for j,dataset in enumerate(sorted({r["dataset"] for r in rows})):
            questions = [r for r in rows if r["dataset"]==dataset]
            for external in (False,True):
                selection = [r for r in questions if (r["split"]=="external")==external]
                if selection:
                    panel = dataset + (":external" if external else "")
                    result[design][panel] = evaluate(selection,keys,SPEC["seed"]+10*di+2*j+int(external))
    save("metrics.json",result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=("predict","score"))
    args = parser.parse_args()
    if args.action == "predict":
        predict()
    else:
        score()
