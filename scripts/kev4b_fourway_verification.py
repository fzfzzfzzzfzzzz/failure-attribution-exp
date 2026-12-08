"""Independently reconstruct four frozen readouts and split held-out gains in bits."""
import argparse
from collections import defaultdict
import hashlib
import itertools
import json
from pathlib import Path

import numpy as np
from scipy.special import log_softmax, logsumexp, softmax


ROOT = Path(__file__).resolve().parents[1] / "results"
OUT = ROOT / "kev4b_order_deletion_bits_20261202"
ORIGINS = {"single": "kev4b_signal_search_20261201", "pair": "kev4b_complement_20261202"}
OLD_GOLD = {"single":"choice_response_20261201/labels.jsonl","pair":"kev4b_probability_20261202/old_labels.jsonl"}
NEW_GOLD = {"single":"kev4b_signal_search_20261201/labels.jsonl","pair":"kev4b_probability_20261202/labels.jsonl"}
IDS = "ABCDE"
ARM_COLUMNS = {"P":(0,1,2), "PR":(0,1,2,3,4,5), "PD":(0,1,2,6,7,8), "PRD":tuple(range(9))}
COMPARE = {"R/P":("PR","P"),"D/P":("PD","P"),"RD/P":("PRD","P"),
           "D_after_R":("PRD","PR"),"R_after_D":("PRD","PD")}
TOL_PROB = 1e-4


def get_rows(path):
    return [json.loads(line) for line in path.read_bytes().splitlines() if line]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def question(q):
    return q["dataset"], q["qid"]


def margins(values):
    z = np.asarray(values)
    return z[:,None] - z[None,:]


def centered(x):
    return x - x.mean(axis=0, keepdims=True)


def scheduled(q, design):
    if design == "single":
        full = q["full"]
        orders = [IDS[::-1], *(IDS[i:]+IDS[:i] for i in range(1,5))]
        subsets = [IDS.replace(a,"") for a in IDS]
        records = full + q["cross"]
    else:
        full = q["permutations"]
        orders = ["".join(v["order"]) for v in full if "".join(v["order"])!=IDS]
        subsets = ["".join(s) for s in itertools.combinations(IDS,2)]
        records = full + q["pairs_a"] + q["pairs_b"]
    scores = {}
    for view in records:
        identity = "".join(view["order"])
        assert "".join(view.get("display",view["order"]))==identity
        assert len(identity)==len(view["logits"])
        scores[identity] = np.asarray(view["logits"])
    assert len(set(orders)) == len(set(subsets)) == (5 if design=="single" else 10)
    return scores, orders, subsets


def projected(scores, menus):
    base = scores[IDS]
    by_id = defaultdict(list)
    for menu in menus:
        native = margins(scores[menu])
        reference = margins(base[[IDS.index(c) for c in menu]])
        mean_change = (native-reference).mean(axis=1)
        win_fraction_change = (np.sign(native)-np.sign(reference)).sum(axis=1)/(2*(len(menu)-1))
        for i,c in enumerate(menu):
            by_id[c].append([mean_change[i],abs(mean_change[i]),win_fraction_change[i]])
    return np.stack([np.mean(by_id[c],axis=0) for c in IDS])


def representation(q, design):
    scores, orders, subsets = scheduled(q,design)
    z = scores[IDS]
    diff = margins(z)
    higher = (diff < 0).sum(axis=1)
    tied_others = (diff == 0).sum(axis=1) - 1
    rank = -(1 + higher + .5*tied_others)
    gap = [z[i]-max(np.delete(z,i)) for i in range(5)]
    original = np.column_stack([z,rank,gap])
    x = centered(np.column_stack([original,projected(scores,orders),projected(scores,subsets)]))
    return x, IDS[z.argmax()]


def independent_fit(x,y):
    # Native ridge objective is convex. Solve directly via its gradient and covariance Hessian.
    scale = np.sqrt(np.mean(x**2,axis=(0,1)))
    scale[scale<1e-8] = 1.
    x = x/scale
    w = np.zeros(x.shape[2])
    n = len(y)
    for _ in range(40):
        prob = softmax(x@w,axis=1)
        mean = np.einsum("ij,ijk->ik",prob,x)
        gradient = (mean-x[np.arange(n),y]).mean(axis=0) + .1*w
        if abs(gradient).max()<1e-12:
            return w/scale
        dx = x-mean[:,None,:]
        hessian = np.einsum("ij,ijk,ijl->kl",prob,dx,dx)/n+.1*np.eye(len(w))
        w -= np.linalg.solve(hessian,gradient)
    raise RuntimeError("Independent ridge fit did not converge")


def reproduce(design, public):
    train,test = [get_rows(ROOT/ORIGINS[design]/f"{part}_bundles.jsonl") for part in ("old","new")]
    assert len(set(map(question,train+test))) == len(train)+len(test)
    assert {q["group"] for q in train}.isdisjoint(q["group"] for q in test)
    train_ids = set(map(question,train))
    keys = {question(q):IDS.index(q["gold"][0]) for q in get_rows(ROOT/OLD_GOLD[design]) if question(q) in train_ids}
    base = {question(q):q for q in public}
    assert len(base)==len(public) and set(map(question,test)) == set(base)
    train_x = {question(q):representation(q,design)[0] for q in train}
    test_x = {question(q):representation(q,design) for q in test}
    top_ties,errors,mismatches = [],[],0
    for ds in sorted({q["dataset"] for q in test}):
        ids = [question(q) for q in train if q["dataset"]==ds]
        eval_ids = [question(q) for q in test if q["dataset"]==ds]
        x = np.stack([train_x[k] for k in ids])
        xx = np.stack([test_x[k][0] for k in eval_ids])
        y = [keys[k] for k in ids]
        assert [base[k]["original_top"] for k in eval_ids]==[test_x[k][1] for k in eval_ids]
        for arm,cols in ARM_COLUMNS.items():
            w = independent_fit(x[:,:,cols],y)
            actual = softmax(xx[:,:,cols]@w,axis=1)
            target = np.exp([base[k]["log_prob"][arm] for k in eval_ids])
            assert np.allclose(target.sum(axis=1),1.,atol=1e-13)
            errors.append(float(abs(actual-target).max()))
            mismatches += int((actual.argmax(axis=1)!=target.argmax(axis=1)).sum())
            ts = np.sort(target,axis=1)
            top_ties.extend((ts[:,-1]-ts[:,-2]).tolist())
    assert max(errors)<TOL_PROB and mismatches==0, (errors,mismatches)
    return {"train":len(train),"test":len(test),"max_absolute_probability_difference":max(errors),
            "different_argmax":mismatches, "matched_decisions":4*len(test),"smallest_top_probability_gap":min(top_ties)}


def components(rows, gold, expected, seed):
    collected = defaultdict(list)
    for r in rows:
        y = gold[question(r)]
        top = IDS.index(r["original_top"])
        lp = {m:np.asarray(r["log_prob"][m]) for m in ARM_COLUMNS}
        for name,(a,b) in COMPARE.items():
            d = (lp[a][y]-lp[b][y])/np.log(2.)
            if top==y:
                risk,alt = d,0.
            else:
                remaining = [i for i in range(len(IDS)) if i!=top]
                ze = {arm:logsumexp(lp[arm][remaining]) for arm in (a,b)}
                risk = (ze[a]-ze[b])/np.log(2.)
                alt = ((lp[a][y]-ze[a])-(lp[b][y]-ze[b]))/np.log(2.)
            assert abs(risk+alt-d)<5e-13
            collected[name].append((d,risk,alt))
    values = {name:np.array(v) for name,v in collected.items()}
    for first,last in (("R/P","D_after_R"),("D/P","R_after_D")):
        assert np.max(abs(values[first]+values[last]-values["RD/P"]))<5e-13
    values["nonadditivity"] = values["RD/P"] - values["R/P"] - values["D/P"]
    names = list(values)
    terms = ("total","risk","alternative")
    mat = np.column_stack(list(values.values()))
    wv = np.array([r["split"] for r in rows])
    rng = np.random.default_rng(seed)
    sampled = np.zeros((10000,mat.shape[1]))
    for wave in sorted(set(wv)):
        sub = mat[wv==wave]
        n = len(sub)
        sample = rng.multinomial(n,np.full(n,1/n),size=len(sampled))
        sampled += sample@sub
    lo,hi = np.quantile(sampled/len(rows),[.025,.975],axis=0)
    mean = mat.mean(axis=0)
    err = []
    for i,name in enumerate(names):
        for j,term in enumerate(terms):
            v = expected["contrasts"][name][term]
            h = 3*i+j
            err.extend(np.abs([v["mean"]-mean[h],v["ci95"][0]-lo[h],v["ci95"][1]-hi[h]]))
    assert max(err) < 5e-13
    return {"max_error_in_published_means_and_intervals":float(max(err)),"matched_scalar_values":len(err),
            "means":{name:dict(zip(terms,values[name].mean(axis=0).tolist(),strict=True)) for name in names}}


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--write",action="store_true")
    args=ap.parse_args()
    paths={d:OUT/f"{d}_blind.jsonl" for d in ORIGINS}
    assert all(p.is_file() for p in paths.values())
    public = {d:get_rows(p) for d,p in paths.items()}
    result = {"verification_script_sha256":sha(Path(__file__)),"panels":{},
              "implementation":"Independent raw-menu extraction, pairwise signed logit/rank differences, Newton ridge fit, and direct conditional scores."}
    published=json.loads((OUT/"metrics.json").read_bytes())
    result["metrics_sha256"]=sha(OUT/"metrics.json")
    for di,design in enumerate(ORIGINS):
        qa = reproduce(design,public[design])
        qa["blind_sha256"]=sha(paths[design])
        keys = {question(r):IDS.index(r["gold"][0]) for r in get_rows(ROOT/NEW_GOLD[design])}
        panels = defaultdict(list)
        for r in public[design]:
            panels[r["dataset"]+(":external" if r["split"]=="external" else "")].append(r)
        ordered_ds=sorted({r["dataset"] for r in public[design]})
        qa["chain_decomposition"]={}
        for p,rows in panels.items():
            index=ordered_ds.index(rows[0]["dataset"])
            seed=8220301+10*di+2*index+int(rows[0]["split"]=="external")
            qa["chain_decomposition"][p]=components(rows,keys,published[design][p],seed)
        result["panels"][design]=qa
    if args.write:
        (OUT/"verification.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    print(json.dumps(result,indent=2))


if __name__ == "__main__":
    main()
