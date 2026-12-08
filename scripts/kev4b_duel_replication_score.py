"""Apply untouched historical duel models and quantify new-opponent replication."""
import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np
from scipy.stats import rankdata

import kev4b_complement_model as history
from kev4b_signal_challenge import json_bytes
from kev4b_signal_design import dump, frozen, read, rowkey
from kev4b_three_design import sha


BASE=Path(__file__).resolve().parents[1]
OUT=BASE/"results/kev4b_duel_replication_20261202"
SCORING=OUT/"scoring"
SOURCE=BASE/"results/kev4b_invariance_replication_20261202"
OLD=BASE/"results/kev4b_complement_20261202/model/fitted.json"
IDS=list("ABCDE")
PARTS=("natural","matched")
SPECIAL=("maxwins_A","maxwins_B","maxwins_AB","perfect_A","perfect_B","both_perfect")
PRIMARY=("transfer_wins_B","transfer_expected_B")
CONTRASTS=list(dict.fromkeys([PRIMARY,*history.CONTRASTS,
    ("transfer_wins_B","original"),("transfer_wins_B","base"),("transfer_continuous_B","transfer_expected_B"),
    ("transfer_wins_B","transfer_continuous_B"),("wins_AB","continuous_AB"),
    ("direct_AB","original"),("direct_AB","direct_A"),("direct_AB","direct_B"),
    *((m,"original") for m in SPECIAL),("maxwins_AB","maxwins_A"),("maxwins_AB","maxwins_B"),
    ("maxwins_B","maxwins_A")]))


def lock_implementation():
    plan=json.loads((SCORING/"plan.json").read_bytes())
    assert plan["model_sha256"]==sha(OLD) and plan["historical_model_code_sha256"]==sha(Path(history.__file__))
    assert plan["population_inputs"]=={p:sha(SOURCE/f"{p}_inputs.jsonl") for p in PARTS}
    frozen(SCORING/"implementation.json",json_bytes(dict(source=sha(Path(__file__)),
           plan=sha(SCORING/"plan.json"),model=sha(OLD),contrasts=CONTRASTS,
           definition="Max wins first, among tied candidates select the highest original logit, then canonical content ID. For each-ring perfect override, among two-win candidates take the strongest original candidate, retaining original if none. Both-perfect means beating all four opponents in both orders; the four-win candidate is unique when present.")))


def prediction_rows(raw):
    params=json.loads(OLD.read_bytes())["params"]["AQuA-RAT"]
    representations=[]; extras=[]
    for q in raw:
        orig=q["original"]
        if "display" not in orig:
            assert orig["order"]==IDS
            q=q | {"original":orig | {"display":orig["order"]}}
        features=history.represent(q)
        representations.append(features)
        z=np.asarray(orig["logits"])
        order=np.lexsort((np.arange(5),-z))
        top,runner=map(int,order[:2])
        ranks=np.argsort(order)+1
        rings={a:history.read_ring(q[v],IDS) for a,v in (("A","pairs_a"),("B","pairs_b"))}
        w={a:np.rint(features["features"]["win_fraction_"+a]*d).astype(int)
           for a,d in (("A",2),("B",2),("AB",4))}
        assert np.array_equal(w["A"]+w["B"],w["AB"])
        edge=tuple(sorted((top,runner)))
        against=[a for a in ("A","B") if edge in rings[a]]
        assert len(against)==1 and (w["AB"]==4).sum()<=1
        simple={}
        for a in ("A","B","AB"):
            winner=int(np.lexsort((np.arange(5),-z,-w[a]))[0])
            simple["maxwins_"+a]=IDS[winner]
            threshold=4 if a=="AB" else 2
            simple["both_perfect" if a=="AB" else "perfect_"+a]=IDS[winner if w[a][winner]==threshold else top]
        extra=dict(wins={a:v.tolist() for a,v in w.items()},rank=ranks.tolist(),
                   runner_faces_top=against[0],viewer_rules=simple)
        extras.append(extra)
    out=[]
    for q,extra in zip(history.predict(representations,params),extras,strict=True):
        choices={m:IDS[np.argmax(p)] for m,p in q["probs"].items()} | extra.pop("viewer_rules")
        out.append(q | extra | {"choices":choices})
    return out


def predict(part):
    p=OUT/f"{part}_bundles.jsonl"
    qs=prediction_rows(read(p))
    assert len(qs)==len({rowkey(q) for q in qs})=={"natural":1280,"matched":480}[part]
    expected={rowkey(q):q for q in read(SOURCE/f"{part}_inputs.jsonl")}
    assert set(expected)==set(map(rowkey,qs))
    for q in qs:
        assert (q["group"],q["split"],q["source_split"])==tuple(expected[rowkey(q)][i] for i in ("group","split","source_split"))
    dest=SCORING/f"{part}_blind.jsonl"
    frozen(dest,dump(qs))
    frozen(SCORING/f"{part}_blind_manifest.json",json_bytes(dict(n=len(qs),predictions=sha(dest),bundles=sha(p),
           model=sha(OLD),implementation=sha(Path(__file__)),plan=sha(SCORING/"plan.json"))))


def boot_weights(qs,matched):
    strata=defaultdict(lambda:defaultdict(list))
    for i,q in enumerate(qs):
        s=(q["source_split"],q["split"]) if matched else (q["split"],)
        strata[s][q["group"] if matched else q["qid"]].append(i)
    w=np.zeros((10000,len(qs)),dtype=np.float64)
    rng=np.random.default_rng(921482)
    for s,groups in sorted(strata.items()):
        blocks=np.array(list(groups.values()))
        assert blocks.shape==(len(groups),5 if matched else 1)
        n=len(blocks)
        counts=rng.multinomial(n,np.full(n,1/n),size=len(w))
        for within in blocks.T:
            w[:,within]=counts
    assert np.all(w.sum(axis=1)==len(qs))
    return w


def interval(point,draws):
    valid=draws[np.isfinite(draws)]
    if not len(valid):
        return {"value":None,"ci95":None,"ci97.5":None,"valid":0}
    p=np.quantile(valid,[.0125,.025,.975,.9875])
    return {"value":float(point),"ci95":p[[1,2]].tolist(),"ci97.5":p[[0,3]].tolist(),"valid":len(valid)}


def ratios(numerator,denom,numerator_draws,denom_draws):
    if denom<=0:
        return interval(0,np.array([]))
    r=np.divide(numerator_draws,denom_draws,out=np.full_like(numerator_draws,np.nan),where=denom_draws>0)
    return interval(numerator/denom,r)


def diagnostics(qs,y,weights):
    n=len(qs)
    wins={a:np.asarray([r["wins"][a] for r in qs]) for a in ("A","B","AB")}
    ranks=np.array([q["rank"] for q in qs])
    correct=np.eye(5,dtype=int)[y]
    original_p=np.asarray([q["probs"]["original"] for q in qs])
    metrics={}
    masks={}
    for name,mask in (("all",ranks>0),("rank2",ranks==2)):
        for a,limit in (("A",2),("B",2),("AB",4)):
            for j in range(limit+1):
                masks[name,a,j]=(wins[a]==j)&mask
    qnum=np.stack([(m*correct).sum(axis=1) for m in masks.values()],axis=1)
    qden=np.stack([m.sum(axis=1) for m in masks.values()],axis=1)
    draw_num=weights@qnum
    draw_den=weights@qden
    for k,((name,a,j),mask) in enumerate(masks.items()):
        den=int(qden[:,k].sum()); num=int(qnum[:,k].sum())
        metrics.setdefault(name,{}).setdefault(a,{})[str(j)]=dict(
            candidates=den,correct=num,mean_original_p=float(original_p[mask].mean()) if den else None,
            rate=ratios(num,den,draw_num[:,k],draw_den[:,k]))
    both={}
    for name,mask in (("all",ranks>0),("rank2",ranks==2)):
        counts=np.array([[(mask&(wins["A"]==u)&(wins["B"]==v)).sum() for v in range(3)] for u in range(3)])
        both[name]={"counts_A_by_B":counts.tolist(),"equal_wins":int(np.trace(counts)),
                    "candidates":int(mask.sum()),"B_perfect_among_A_perfect":[int(counts[2,2]),int(counts[2].sum())]}
    correlations=[]
    for wa,wb in zip(wins["A"],wins["B"],strict=True):
        ra,rb=rankdata(wa),rankdata(wb)
        correlations.append(np.corrcoef(ra,rb)[0,1] if np.ptp(ra)>0 and np.ptp(rb)>0 else np.nan)
    valid=np.isfinite(correlations)
    values=np.nan_to_num(correlations)
    corr=ratios(values.sum(),valid.sum(),weights@values,weights@valid.astype(float))
    runner=np.nonzero(ranks==2)[1]
    face_A=np.array([q["runner_faces_top"]=="A" for q in qs])
    aa=wins["A"][np.arange(n),runner];bb=wins["B"][np.arange(n),runner]
    face=np.where(face_A,aa,bb)==2;avoid=np.where(face_A,bb,aa)==2
    diff=avoid.astype(float)-face
    rcorrect=runner==y
    return dict(gradient=metrics,agreement=both,
                mean_per_question_rank_correlation=corr,
                rank2_vs_top=dict(n=n,perfect_in_facing_top_group=int(sum(face)),
                perfect_in_avoiding_top_group=int(sum(avoid)),both_perfect=int((face&avoid).sum()),
                correct_when_facing_perfect=int((rcorrect&face).sum()),
                correct_when_avoiding_perfect=int((rcorrect&avoid).sum()),
                avoid_minus_face=interval(diff.mean(),(weights@diff)/n)))


def panel(qs,keys,matched):
    y=np.asarray([IDS.index(keys[rowkey(q)]) for q in qs]);n=len(y)
    ws=boot_weights(qs,matched)
    methods=list(qs[0]["choices"])
    preds={m:np.array([IDS.index(q["choices"][m]) for q in qs]) for m in methods}
    columns={};metrics={}
    for m in methods:
        hit=(preds[m]==y).astype(float)
        columns[m,"accuracy"]=hit
        metrics[m]={"correct":int(hit.sum()),"accuracy":float(hit.mean())}
        if m not in qs[0]["probs"]:
            continue
        p=np.asarray([q["probs"][m] for q in qs])
        assert np.allclose(p.sum(axis=1),1) and np.all(p>=0)
        for tag,v in (("nll",-np.log(np.maximum(p[np.arange(n),y],1e-300))),
                      ("brier",((p-np.eye(5)[y])**2).sum(axis=1))):
            columns[m,tag]=v
            metrics[m][tag]=float(v.mean())
    draws=(ws@np.stack(list(columns.values()),axis=1))/n
    boot=dict(zip(columns,draws.T,strict=True))
    paired={}
    for m,ref in CONTRASTS:
        x=columns[m,"accuracy"]-columns[ref,"accuracy"]
        a={"rescued":int(sum(x>0)),"harmed":int(sum(x<0)),"changed":int(sum(preds[m]!=preds[ref]))}
        for k in ("accuracy","nll","brier"):
            if (m,k) in columns and (ref,k) in columns:
                a[k]=interval((columns[m,k]-columns[ref,k]).mean(),boot[m,k]-boot[ref,k])
        paired[m+" minus "+ref]=a
    return {"n":n,"methods":metrics,"contrasts":paired,"candidate_diagnostics":diagnostics(qs,y,ws)}


def score(part):
    for name in PARTS:
        path=SCORING/f"{name}_blind.jsonl";mark=json.loads((SCORING/f"{name}_blind_manifest.json").read_bytes())
        assert mark["predictions"]==sha(path) and mark["model"]==sha(OLD) and mark["implementation"]==sha(Path(__file__))
    labels=read(SOURCE/f"{part}_labels.jsonl")
    keys={rowkey(q):q["gold"][0] for q in labels}
    qs=read(SCORING/f"{part}_blind.jsonl")
    assert len(keys)==len(labels)==len(qs) and set(keys)==set(map(rowkey,qs))
    result={}
    for sp in ("all","confirm","reserve"):
        subset=[q for q in qs if sp=="all" or q["split"]==sp]
        result[sp]=panel(subset,keys,part=="matched")
    frozen(SCORING/f"{part}_summary.json",json_bytes(result))


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("action",choices=("freeze","predict","score","select"))
    ap.add_argument("part",nargs="?",choices=PARTS)
    ap.add_argument("--input",type=Path)
    args=ap.parse_args()
    if args.action=="select":
        if args.input is None: ap.error("--input must specify a label-free bundle JSONL")
        for r in prediction_rows(read(args.input)):
            m=PRIMARY[0]
            print(json.dumps(dict(qid=r["qid"],choice=r["choices"][m],probabilities=dict(zip(IDS,r["probs"][m])))))
    else:
        lock_implementation()
        if args.action=="predict": predict(args.part)
        if args.action=="score": score(args.part)
