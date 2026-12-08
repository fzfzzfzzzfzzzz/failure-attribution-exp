"""Evaluate frozen equal-budget AQuA depth probes on paired questions and original errors."""
import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np
from scipy.special import log_softmax, logsumexp
from scipy.stats import binomtest

from kev4b_signal_design import dump, frozen, read, rowkey
from kev4b_three_design import sha


ROOT = Path(__file__).resolve().parents[1]
STUDY = ROOT / "results/kev4b_aqua_depth_20261202"
SCORING = STUDY / "scoring"
OUT = STUDY / "stats"
PLAN = ROOT / "configs/kev4b_aqua_depth_stats_20261202.json"
SPEC = json.loads(PLAN.read_bytes())
ARMS = SPEC["models"]
VIEWS = {"R":"reorder", "D1":"single", "D2":"double", "D3":"pair"}
COMPARISONS = [tuple(v) for v in SPEC["contrasts"]]
RAW_COMPARISONS = [(a,"raw") for a in ARMS]
TERMS = ("risk","alternative","total")
IDS = "ABCDE"
LN2 = np.log(2)


def save(name, obj):
    OUT.mkdir(parents=True, exist_ok=True)
    frozen(OUT / name,(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False)+"\n").encode())


def rank_wins(z, i, j):
    return float(z[i] > z[j]) + 0.5*float(z[i] == z[j])


def independent_block(q, field, z):
    # Recover centered-logit differences from all semantic pairs, in each measured menu.
    sums = np.zeros((5,3))
    seen = np.zeros(5,dtype=int)
    for m in q[field]:
        ids = [IDS.index(c) for c in m["order"]]
        observed = dict(zip(ids,m["logits"],strict=True))
        for i in ids:
            rivals = [j for j in ids if j != i]
            residual = sum((observed[i]-observed[j])-(z[i]-z[j]) for j in rivals)/len(ids)
            beat = sum(rank_wins(observed,i,j)-rank_wins(z,i,j) for j in rivals)/len(rivals)
            sums[i] += [residual,abs(residual),beat]
            seen[i] += 1
    assert (seen > 0).all() and len(set(seen))==1
    return sums/seen[:,None]


def verify_frozen():
    mark = json.loads((SCORING/"test_manifest.json").read_bytes())
    blind_path, fit_path = SCORING/"test_blind.jsonl", SCORING/"fits.json"
    assert mark["predictions"] == sha(blind_path) and mark["fit"] == sha(fit_path)
    params = json.loads(fit_path.read_bytes())
    cfg = params["models"]
    rows = read(blind_path)
    archive = STUDY/"test_bundles.jsonl"
    raw = {rowkey(q):q for q in read(archive)}
    assert len(rows) == len(raw) == len(set(map(rowkey,rows)))
    assert set(map(rowkey,rows))==raw.keys()
    differences = {a:0. for a in ARMS}
    for r in rows:
        native = raw[rowkey(r)]
        assert r["split"] == native["split"] and r["group"] == native["group"]
        assert native["original"]["order"] == list(IDS) and set(r["log_prob"])==set(ARMS)
        z = np.array(native["original"]["logits"])
        assert r["original_top"] == IDS[z.argmax()]
        base = []
        for i in range(5):
            rivals = [j for j in range(5) if i!=j]
            negative_rank = -1. - sum(rank_wins(z,j,i) for j in rivals)
            base.append([z[i],negative_rank,z[i]-max(z[j] for j in rivals)])
        base = np.asarray(base)
        for arm in ARMS:
            mat = base if arm == "P" else np.column_stack([base, independent_block(native,VIEWS[arm],z)])
            normalized = (mat-mat.mean(axis=0))/np.array(cfg[arm]["scale"])
            fitted = log_softmax(normalized @ np.array(cfg[arm]["w"]))
            lp = np.array(r["log_prob"][arm])
            assert lp.shape == (5,) and np.isfinite(lp).all() and abs(logsumexp(lp))<1e-12
            d = float(np.abs(fitted-lp).max())
            differences[arm] = max(d,differences[arm])
            assert d < 1e-8 and np.argmax(fitted) == np.argmax(lp)
    save("blind_verification.json", {"plan":sha(PLAN),"script":sha(Path(__file__)),
        "predictions":sha(blind_path),"fits":sha(fit_path),"test_bundles":sha(archive),"questions":len(rows),
        "matching_argmaxes":len(rows)*len(ARMS),"maximum_absolute_log_probability_error":differences})
    return rows


def observations(rows, y):
    ix = np.arange(len(y))
    raw = np.array([IDS.index(r["original_top"]) for r in rows])
    wrong = raw!=y
    picks = {"raw":raw}
    values = {"wrong":wrong.astype(float),"raw/hit":(~wrong).astype(float)}
    for arm in ARMS:
        lp = np.array([r["log_prob"][arm] for r in rows])
        lp_alt = lp.copy()
        lp_alt[ix,raw] = -np.inf
        miss = logsumexp(lp_alt,axis=1)
        risk = np.where(wrong,miss,lp[ix,raw])
        alternative = np.where(wrong,lp[ix,y]-miss,0.)
        assert np.allclose(risk+alternative,lp[ix,y],atol=1e-12,rtol=0)
        p = lp.argmax(axis=1)
        for name,vec in zip(TERMS,(risk,alternative,lp[ix,y]),strict=True):
            values[f"{arm}/{name}"] = vec/LN2
        values[f"{arm}/hit"] = (p==y).astype(float)
        picks[arm] = p
    for a,b in RAW_COMPARISONS + COMPARISONS:
        pa,pb = picks[a],picks[b]
        for name,vec in (("rescued",(pa==y)&(pb!=y)), ("harmed",(pa!=y)&(pb==y)),
                         ("changed_still_wrong",(pa!=pb)&(pa!=y)&(pb!=y))):
            values[f"{a}-{b}/{name}"] = vec.astype(float)
        assert np.array_equal(values[f"{a}-{b}/rescued"] - values[f"{a}-{b}/harmed"],values[f"{a}/hit"]-values[f"{b}/hit"])
    return values, picks


def group_array(v, groups):
    names, indices = np.unique(groups,return_inverse=True)
    totals = np.zeros((len(names),v.shape[1]))
    np.add.at(totals,indices,v)
    return totals,np.bincount(indices)


def resample(v,group,rng):
    totals,sizes = group_array(v,group)
    n = len(sizes)
    # Bound memory when sampling 800 singleton questions with dozens of endpoints.
    reps = np.empty((SPEC["bootstrap_draws"],v.shape[1]))
    p = np.full(n,1/n)
    for start in range(0,len(reps),500):
        end = min(start+500,len(reps))
        weights = rng.multinomial(n,p,size=end-start)
        reps[start:end] = (weights @ totals) / (weights @ sizes)[:,None]
    return reps


def paired_bits_p(deltas, groups, rng):
    totals,_ = group_array(deltas[:,None],groups)
    atoms = totals[:,0]
    atoms = atoms[atoms!=0]
    t = abs(atoms.sum())
    tol = 1e-12*max(1.,np.abs(atoms).sum())
    if len(atoms)<=16:
        distribution = np.array([0.])
        for a in atoms:
            distribution = np.concatenate([distribution+a,distribution-a])
        return float(np.mean(np.abs(distribution)>=t-tol)),"exact signed-sum"
    extreme = 0
    trials = SPEC["signflip_draws"]
    for start in range(0,trials,512):
        k = min(512,trials-start)
        signs = rng.integers(0,2,size=(k,len(atoms)),dtype=np.int8)*2-1
        ref = np.einsum("ij,j->i",signs,atoms)
        extreme += int(np.count_nonzero(np.abs(ref)>=t-tol))
    return (1+extreme)/(1+trials),"Monte Carlo signed-sum"


def paired_accuracy_p(deltas, groups):
    if len(set(groups))==len(deltas):
        n = int(np.count_nonzero(deltas))
        return (float(binomtest(int((deltas>0).sum()),n,.5).pvalue) if n else 1.),"exact McNemar"
    totals,_ = group_array(deltas[:,None],groups)
    dist = Counter({0:1})
    for x in totals[:,0]:
        if x:
            nxt = Counter()
            for v,n in dist.items():
                nxt[v+int(x)]+=n
                nxt[v-int(x)]+=n
            dist = nxt
    target = abs(deltas.sum())
    return sum(v for k,v in dist.items() if abs(k)>=target)/sum(dist.values()),"exact cluster signed-sum"


def interval(point, reps):
    good = reps[np.isfinite(reps)]
    if not len(good):
        return {"mean":None,"ci95":[None,None],"valid_bootstrap":0}
    return {"mean":float(point),"ci95":np.quantile(good,[.025,.975]).tolist(),"valid_bootstrap":len(good)}


def summarize(point, samples, n, names):
    # First row is the observed point estimate and the remainder are paired bootstrap draws.
    data = {k:np.r_[point[i],samples[:,i]] for i,k in enumerate(names)}
    def metric(vec):
        return interval(vec[0],vec[1:])
    def count(vec):
        out = metric(n*vec)
        out["count"] = int(round(out.pop("mean")))
        return out
    def among_wrong(vec):
        return np.divide(vec,data["wrong"],out=np.full_like(vec,np.nan),where=data["wrong"]>0)
    result = {"n":n,"original_errors":int(round(n*data["wrong"][0])),"arms":{},"contrasts":{}}
    for arm in ["raw",*ARMS]:
        out = {"accuracy":metric(data[f"{arm}/hit"]),"correct":int(round(n*data[f"{arm}/hit"][0]))}
        if arm!="raw":
            out["mean_code_bits"] = metric(-data[f"{arm}/total"])
        result["arms"][arm] = out
    for a,b in RAW_COMPARISONS+COMPARISONS:
        name = f"{a}-{b}"
        out = {}
        for k in ("rescued","harmed","changed_still_wrong"):
            out[k] = count(data[f"{name}/{k}"])
        net = data[f"{a}/hit"]-data[f"{b}/hit"]
        out["net_correct"] = count(net)
        out["accuracy_gain"] = metric(net)
        if b!="raw":
            for k in TERMS:
                v = data[f"{a}/{k}"]-data[f"{b}/{k}"]
                out[f"{k}_bits"] = metric(v)
                if k=="alternative":
                    out["alternative_bits_per_original_error"] = metric(among_wrong(v))
            out["raw_rescue_delta"] = count(data[f"{a}-raw/rescued"]-data[f"{b}-raw/rescued"])
            out["raw_harm_delta"] = count(data[f"{a}-raw/harmed"]-data[f"{b}-raw/harmed"])
        result["contrasts"][name] = out
    return result


def primary_tests(values,group,boot,names):
    rng = np.random.default_rng(SPEC["signflip_seed"])
    tests,draw_columns = {},[]
    for new,old in (("D2","D1"),("D3","D2")):
        for term in ("alternative","hit"):
            a,b = f"{new}/{term}",f"{old}/{term}"
            diff = values[a]-values[b]
            p,method = paired_accuracy_p(diff,group) if term=="hit" else paired_bits_p(diff,group,rng)
            label = f"{new}-{old}_{term}"
            tests[label] = {"mean":float(diff.mean()),"p_unadjusted":p,"test":method}
            draw_columns.append(boot[:,names.index(a)]-boot[:,names.index(b)])
    order = sorted(tests,key=lambda k:tests[k]["p_unadjusted"])
    bound = 0.
    for i,label in enumerate(order):
        bound = max(bound,min(1.,(len(order)-i)*tests[label]["p_unadjusted"]))
        tests[label]["p_holm"] = bound
    return {"tests":tests, "covariance_order":list(tests),
            "paired_bootstrap_covariance":np.cov(draw_columns).tolist(),
            "positive_and_holm_below_05_for_all_four":all(v["mean"]>0 and v["p_holm"]<.05 for v in tests.values())}


def score():
    rows = verify_frozen()
    key_path = STUDY/"test_labels.jsonl"
    key_rows = read(key_path)
    assert all(len(q["gold"])==1 and q["gold"][0] in list(IDS) for q in key_rows)
    keys = {rowkey(q):IDS.index(q["gold"][0]) for q in key_rows}
    assert len(keys)==len(key_rows)==len(rows) and keys.keys()==set(map(rowkey,rows))
    y = np.array([keys[rowkey(q)] for q in rows])
    values,selected = observations(rows,y)
    names = list(values)
    matrix = np.column_stack([values[k] for k in names])
    waves = np.asarray([q["split"] for q in rows])
    group = np.asarray([q["group"] for q in rows])
    assert all(len(set(waves[group==g]))==1 for g in set(group))
    rng = np.random.default_rng(SPEC["bootstrap_seed"])
    reps = np.zeros((SPEC["bootstrap_draws"],matrix.shape[1]))
    panels = {}
    for wave in sorted(set(waves)):
        mask = waves==wave
        w_draws = resample(matrix[mask],group[mask],rng)
        panels[str(wave)] = summarize(matrix[mask].mean(axis=0),w_draws,int(mask.sum()),names)
        panels[str(wave)]["independent_groups"] = len(set(group[mask]))
        reps += w_draws*mask.mean()
    overall = summarize(matrix.mean(axis=0),reps,len(rows),names)
    overall["independent_groups"] = len(set(group))
    primary = primary_tests(values,group,reps,names)
    audit_rows = [{**{k:r[k] for k in ("dataset","qid","group","split")}, "gold":IDS[y[i]],
                   "selected":{a:IDS[col[i]] for a,col in selected.items()}}
                  for i,r in enumerate(rows)]
    frozen(OUT/"by_question.jsonl",dump(audit_rows))
    save("summary.json",{"plan":sha(PLAN),"verification":sha(OUT/"blind_verification.json"),
        "test_key":sha(key_path),"audit":sha(OUT/"by_question.jsonl"),
        "all":overall,"waves":panels,"primary":primary})
    print(json.dumps({"n":len(rows),"raw_errors":overall["original_errors"],"correct":{k:v["correct"] for k,v in overall["arms"].items()},
                      "primary":primary["tests"]}))


if __name__=="__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("action",choices=("lock","score"))
    if ap.parse_args().action=="lock":
        save("plan_lock.json",{"plan":sha(PLAN),"script":sha(Path(__file__))})
    else:
        lock = json.loads((OUT/"plan_lock.json").read_bytes())
        assert lock=={"plan":sha(PLAN),"script":sha(Path(__file__))}
        score()
