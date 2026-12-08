"""Four-option duel verification and fixed-rank, probability-stratified secondary diagnostics."""
import argparse
from collections import defaultdict
from itertools import combinations, permutations
import json
from pathlib import Path

import numpy as np
from scipy.special import softmax
from scipy.stats import rankdata

from kev4b_signal_design import dump, frozen, read, rowkey
from kev4b_signal_challenge import json_bytes
from kev4b_three_design import sha


ROOT = Path(__file__).resolve().parents[1] / "results/kev4b_cross_benchmark_20261202"
DEST = ROOT / "diagnostics"
IDS = list("ABCD")
PARTS = ("arc", "race")
PRIMARY = ("original", "wins", "margin", "wins_low80")
TOL = 1e-12
BINS = (0, .1, .2, .3, 1.01)
METRICS = ("wins", "margin", "wins_low80", "unique_win_override", "agreement_override", "perfect_override")


def save(file, data):
    frozen(DEST / file, json_bytes(data))


def views(q):
    for k in ("pairs", "pairs12"):
        if k in q:
            return q[k]
    raise ValueError("Missing twelve directed pair views")


def independent(q):
    original = q["original"]
    assert q["pool"] == original["order"] == IDS
    assert original.get("display", IDS) == IDS
    z = np.asarray(original["logits"], dtype=float)
    assert z.shape == (4,) and np.isfinite(z).all()
    menus = views(q)
    observed = {}
    fingerprints = []
    for v in menus:
        if "forwards" in v:
            assert v["forwards"] == 2
        labels = tuple(v["order"])
        assert list(labels) == v.get("display", list(labels)) and labels not in observed
        scores = np.asarray(v["logits"], dtype=float)
        assert scores.shape == (2,) and np.isfinite(scores).all()
        observed[labels] = dict(zip(labels, scores, strict=True))
        if v.get("input_ids_sha256"):
            fingerprints.append(v["input_ids_sha256"])
    assert set(observed) == set(permutations(IDS, 2)) and len(menus) == 12
    assert not fingerprints or len(set(fingerprints)) == len(fingerprints) == 12
    edges = np.zeros((6,4))
    targets = np.zeros(6)
    wins = np.zeros(4, dtype=int)
    centered_sum = np.zeros(4)
    margins = []
    flips, tied, strict = 0, 0, 0
    for k,(i,j) in enumerate(combinations(range(4),2)):
        a,b = IDS[i],IDS[j]
        fwd, backward = observed[a,b], observed[b,a]
        first, second = float(fwd[a] - fwd[b]), float(backward[a] - backward[b])
        vi, vj = first > 0 and second > 0, first < 0 and second < 0
        wins[i] += vi
        wins[j] += vj
        strict += int(vi or vj)
        tied += int(first == 0 or second == 0)
        flips += int(first * second < 0)
        edges[k,i], edges[k,j] = 1,-1
        targets[k] = (first+second)/2
        centered_sum[i] += targets[k]
        centered_sum[j] -= targets[k]
        margins.append([first,second])
    assert flips+tied+strict == 6 and strict == sum(wins) and max(wins) <= 3 and sum(wins==3) <= 1
    u, _, rank, _ = np.linalg.lstsq(edges,targets,rcond=None)
    assert rank == 3 and abs(u.sum()) < TOL
    error = float(np.max(np.abs(centered_sum / 4 - u)))
    assert error < TOL
    p = softmax(z)
    orig_order = sorted(range(4), key=lambda i: (-z[i],i))
    top = orig_order[0]
    w = max(range(4),key=lambda i:(wins[i],z[i],-i))
    tied_u = np.flatnonzero(u.max() - u <= TOL)
    m = int(tied_u[0])
    decisions = dict(original=top,wins=w,margin=m,wins_low80=w if p[top]<.8 else top,
                     unique_win_override=w if sum(wins==wins.max())==1 else top,
                     agreement_override=w if m==w else top,perfect_override=w if wins[w]==3 else top)
    return {k:q[k] for k in ("dataset","qid","pool","split","group","source_split")} | {
        "choices":{k:IDS[i] for k,i in decisions.items()},
        "win_counts":wins.tolist(),"original_logits":z.tolist(),"probabilities":p.tolist(),
        "utilities":u.tolist(),"original_order":orig_order,"oriented_margins":margins,
        "strict_edges":strict,"flip_edges":flips,"tied_edges":tied,"native_hashes":len(fingerprints),
        "utility_tie_count":len(tied_u),"solver_error":error}


def verify_fixture():
    import itertools
    logits = [1.,4.,-3.,.125]
    q = dict(dataset="fixture", qid="fixture", pool=IDS, split="confirm", group="g", source_split="src",
             original=dict(order=IDS,logits=logits),pairs=[])
    for i,j in itertools.permutations(range(4),2):
        order=[IDS[i],IDS[j]]
        q["pairs"].append(dict(order=order,display=order,logits=[-200+logits[i],-200+logits[j]]))
    clean = independent(q)
    assert clean["win_counts"] == [2,3,0,1]
    assert np.allclose(clean["utilities"],np.array(logits)-np.mean(logits))
    assert clean["strict_edges"] == 6 and clean["choices"]["margin"] == "B"
    # Flipping one order makes that edge count as zero for both competitors.
    q["pairs"][0]["logits"] = q["pairs"][0]["logits"][::-1]
    flip=independent(q)
    assert flip["win_counts"] == [2,2,0,1] and flip["flip_edges"] == 1
    q["pairs"][0]["logits"] = [-4,-4]
    tie=independent(q)
    assert tie["win_counts"] == [2,2,0,1] and tie["flip_edges"] == 0 and tie["tied_edges"] == 1


def freeze():
    verify_fixture()
    save("implementation.json",dict(script=sha(Path(__file__)),protocol=sha(DEST/"plan.json"),
        test_fixtures=["six strict, fully consistent edges","split order edge","one order tied, other decisive"],
        orientation="Canonical edges AB AC AD BC BD CD. Each stored array contains margins for canonical first candidate in forward and reversed displays."))


def predict(part):
    source = ROOT / f"{part}_bundles.jsonl"
    items = read(source); rows = list(map(independent,items))
    assert len(rows) == len({rowkey(q) for q in rows}) and len({q["dataset"] for q in rows}) == 1
    public = ROOT / f"{part}_inputs.jsonl"
    index = {rowkey(q):q for q in read(public)}
    assert index.keys() == {rowkey(q) for q in rows}
    assert all(q[k] == index[rowkey(q)][k] for q in rows for k in ("split","group","source_split"))
    file = DEST / f"{part}_blind.jsonl"
    frozen(file,dump(rows))
    save(f"{part}_manifest.json",dict(n=len(rows),bundles=sha(source),inputs=sha(public),
         predictions=sha(file),implementation=sha(Path(__file__)),plan=sha(DEST/"plan.json"),
         strict_edges=sum(q["strict_edges"] for q in rows),tied_edges=sum(q["tied_edges"] for q in rows),
         flip_edges=sum(q["flip_edges"] for q in rows),max_centered_utility_error=max(q["solver_error"] for q in rows),
         native_hashes=sum(q["native_hashes"] for q in rows)))


def qa(part):
    target = ROOT / "scoring" / f"{part}_blind.jsonl"
    reference = {rowkey(q):q for q in read(target)}
    rows = read(DEST / f"{part}_blind.jsonl")
    assert reference.keys() == {rowkey(q) for q in rows}
    max_error = 0.
    tie_convention_disagreements = 0
    for row in rows:
        r = reference[rowkey(row)]
        for field in ("split","group"):
            assert row[field] == r[field], (row["qid"],field)
        for field in ("original_logits","win_counts"):
            assert isinstance(r[field],dict) and set(r[field]) == set(IDS)
            assert row[field] == [r[field][c] for c in IDS], (row["qid"],field)
        assert abs(float(r["top_probability"]) - max(row["probabilities"])) < TOL
        assert set(r["utilities"]) == set(IDS)
        err = float(np.max(np.abs(np.array([r["utilities"][c] for c in IDS])-row["utilities"])))
        max_error = max(max_error,err)
        assert err < TOL
        assert r["split_order_pairs"] == row["flip_edges"] and r["tie_pairs"] == row["tied_edges"]
        # The primary protocol uses original logits to resolve tied maximum utilities.
        # Our separately locked secondary rule uses canonical identity at that last step.
        u = np.asarray(row["utilities"])
        near = np.flatnonzero(u.max() - u <= TOL)
        m_top = max(near, key=lambda i: (row["original_logits"][i], -i))
        match = dict(row["choices"], margin=IDS[m_top])
        tie_convention_disagreements += int(match["margin"] != row["choices"]["margin"])
        for m in PRIMARY:
            assert r["choices"][m] == match[m], (row["qid"],m)
    save(f"{part}_primary_qa.json",dict(n=len(rows),primary_hash=sha(target),
        exact_choice_matches={m:len(rows) for m in PRIMARY},matching_raw_logit_and_win_entries=len(rows)*4,
        utility_max_abs_error=max_error,questions_with_tied_best_utility=sum(q["utility_tie_count"]>1 for q in rows),
        secondary_canonical_vs_primary_original_utility_tie_disagreements=tie_convention_disagreements,
        exact_split_order_and_tied_edge_counts=len(rows),directed_prompt_coverage=len(rows)*12,unordered_edge_coverage=len(rows)*6))


class Bootstrap:
    def __init__(self,rows):
        self.n=len(rows)
        self.groups=defaultdict(list)
        strata=defaultdict(set)
        for i,q in enumerate(rows):
            self.groups[q["group"]].append(i)
            strata[q["split"]].add(q["group"])
        assert sum(map(len,strata.values())) == len(self.groups), "Cluster crosses two waves"
        names=sorted(self.groups)
        idx={v:i for i,v in enumerate(names)}
        self.members=[np.array(self.groups[g]) for g in names]
        self.draw=np.zeros((10000,len(names)))
        rng=np.random.default_rng(223103)
        for _,gs in sorted(strata.items()):
            subset=sorted(gs);n=len(subset)
            self.draw[:,[idx[g] for g in subset]]=rng.multinomial(n,np.full(n,1/n),len(self.draw))
        self.draw_n=self.draw@np.array([len(m) for m in self.members])

    def counts(self,values):
        v=np.asarray(values)
        return self.draw@np.stack([v[m].sum(axis=0) for m in self.members])

    def mean(self,values):
        v=np.asarray(values)
        draws=self.counts(v)
        return ci(np.mean(v),draws/self.draw_n)


def ci(point,samples):
    s=np.asarray(samples)
    finite=s[np.isfinite(s)]
    return dict(value=float(point) if np.isfinite(point) else None,
                ci95=np.quantile(finite,[.025,.975]).tolist() if len(finite) else None,
                valid=int(len(finite)))


def div(x,y):
    with np.errstate(invalid="ignore",divide="ignore"):
        return np.true_divide(x,y)


def panel(qs,keys):
    b=Bootstrap(qs);n=len(qs);ix=np.arange(n)
    gold=np.asarray([IDS.index(keys[rowkey(q)]) for q in qs])
    rank=np.asarray([q["original_order"] for q in qs])
    top,runner=rank[:,0],rank[:,1]
    counts=np.asarray([q["win_counts"] for q in qs])
    probs=np.asarray([q["probabilities"] for q in qs])
    winners={m:np.asarray([IDS.index(q["choices"][m]) for q in qs]) for m in ("original",*METRICS)}
    runner_wins=counts[ix,runner]; runner_prob=probs[ix,runner]; runner_hit=runner==gold
    high=runner_wins>=2
    masks={}
    for ri in range(4):
        for w in range(4):
            mask=counts[ix,rank[:,ri]]==w
            masks[f"rank{ri+1}_{w}"]=(mask,rank[:,ri],probs[ix,rank[:,ri]])
    bins=np.digitize(runner_prob,BINS[1:-1])
    for band in range(len(BINS)-1):
        for w in range(4):
            masks[f"rank2_prob{band}_{w}"]=((bins==band)&(runner_wins==w),runner,runner_prob)
    denom=np.column_stack([m for m,_,_ in masks.values()])
    numer=np.column_stack([m&(pred==gold) for m,pred,_ in masks.values()])
    nd=b.counts(numer);dd=b.counts(denom)
    rates={}
    for j,(name,(m,_,p)) in enumerate(masks.items()):
        d=int(m.sum());num=int(numer[:,j].sum())
        rates[name]=dict(correct=num,n=d,mean_original_probability=float(p[m].mean()) if d else None,
                        rate=ci(num/d if d else np.nan,div(nd[:,j],dd[:,j])))
    standard=[]
    for k in range(4):
        low=f"rank2_prob{k}_0";start=list(masks).index(low)
        cols=np.arange(start,start+4)
        def group(c):
            t=int(denom[:,c].sum());s=int(numer[:,c].sum())
            return t,div(s,t),div(nd[:,c].sum(axis=1),dd[:,c].sum(axis=1))
        nlo,rlo,blo=group(cols[:2]);nhi,rhi,bhi=group(cols[2:])
        if nlo and nhi:standard.append((nlo+nhi,rhi-rlo,bhi-blo))
    weight=sum(x[0] for x in standard)
    std=(ci(sum(w*d for w,d,_ in standard)/weight,sum(w*d for w,_,d in standard)/weight)
         if weight else ci(np.nan,np.empty(0)))
    rules={}
    for m in METRICS:
        choice=winners[m]
        hit=choice==gold;orig=top==gold
        changed=choice!=top
        rescued=int((hit&~orig).sum()); harmed=int((~hit&orig).sum())
        rules[m]=dict(correct=int(hit.sum()),changed=int(changed.sum()),rescued=rescued,harmed=harmed,
              changed_both_wrong=int(changed.sum())-rescued-harmed,
              delta_accuracy=b.mean(hit.astype(int)-orig.astype(int)))
    sweep=counts.max(axis=1)==3
    sweep_top=sweep&(counts[ix,top]==3)
    conflict=sweep&~sweep_top
    sw=np.argmax(counts,axis=1)
    corr=[]
    for q,c in zip(qs,counts,strict=True):
        rr=rankdata(q["original_logits"]);rw=rankdata(c)
        corr.append(np.corrcoef(rr,rw)[0,1] if np.ptp(rr)>0 and np.ptp(rw)>0 else np.nan)
    corr=np.asarray(corr);valid=np.isfinite(corr)
    return dict(n=n,groups=len(b.groups),max_group_size=max(map(len,b.members)),original_correct=int((top==gold).sum()),
        rules=rules,by_rank_and_count=rates,runner_probability_bins=list(BINS),
        runner_high_minus_low_standardized=std,standardization_covered_questions=weight,
        rank_correlation=ci(np.nanmean(corr) if valid.any() else np.nan,div(b.counts(np.nan_to_num(corr)),b.counts(valid))),
        sweeps=dict(n=int(sweep.sum()),also_original=int(sweep_top.sum()),disagreements=int(conflict.sum()),
          sweep_correct_on_disagreement=int((conflict&(sw==gold)).sum()),original_correct_on_disagreement=int((conflict&(top==gold)).sum()),
          sweep_original_overlap_among_sweeps=ci(div(sweep_top.sum(),sweep.sum()),div(b.counts(sweep_top),b.counts(sweep))),
          fraction_originals_that_sweep=b.mean(sweep_top.astype(float))),
        unique_leaders=int((np.sum(counts==counts.max(axis=1)[:,None],axis=1)==1).sum()),
        wins_margin_agree=int((winners["wins"]==winners["margin"]).sum()))


def score(part):
    for p in PARTS:
        manifest=json.loads((DEST/f"{p}_manifest.json").read_bytes())
        assert manifest["implementation"]==sha(Path(__file__)) and manifest["predictions"]==sha(DEST/f"{p}_blind.jsonl")
        assert (DEST/f"{p}_primary_qa.json").exists()
    rows=read(DEST/f"{part}_blind.jsonl")
    labels=read(ROOT/f"{part}_labels.jsonl")
    keys={rowkey(q):q["gold"][0] for q in labels}
    assert len(rows)==len(keys)==len(labels) and {rowkey(q) for q in rows}==keys.keys()
    assert all(len(q["gold"])==1 and q["gold"][0] in IDS for q in labels)
    splits=sorted({q["split"] for q in rows})
    out={s:panel(rows if s=="all" else [q for q in rows if q["split"]==s],keys) for s in ["all",*splits]}
    save(f"{part}_summary.json",out)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=("freeze","predict","qa","score"))
    p.add_argument("part",nargs="?",choices=PARTS)
    args=p.parse_args()
    freeze()
    if args.action=="predict": predict(args.part)
    elif args.action=="qa": qa(args.part)
    elif args.action=="score": score(args.part)
