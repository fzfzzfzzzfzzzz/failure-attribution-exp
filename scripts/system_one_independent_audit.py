"""Independent re-count of metrics, paired effects and route controls from frozen raw JSONL."""
import argparse
import csv
import hashlib
import itertools
import json
import math
from collections import Counter, defaultdict
from fractions import Fraction
from pathlib import Path
from statistics import mean

from scipy.stats import beta, binomtest


def records(path):
    return [json.loads(line) for line in path.read_bytes().splitlines() if line]


def csv_rows(path):
    with path.open(encoding="utf-8",newline="") as f:
        return list(csv.DictReader(f))


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def key(r):
    return r["dataset"],r["qid"]


def quantile(xs,q):
    ys=sorted(xs)
    p=(len(ys)-1)*q
    i=math.floor(p)
    return ys[i]+(p-i)*(ys[min(len(ys)-1,i+1)]-ys[i])


def add_distributions(a,b):
    out=Counter()
    for x,p in a.items():
        for y,q in b.items():
            out[x+y]+=p*q
    return out


def audit(args):
    root=args.root.resolve()
    repo=root.parents[1]
    analysis=root/"analysis"
    source=records(analysis/"score_inputs.json")[0]
    raw=defaultdict(dict)
    for name,expected in source["raw_sha256"].items():
        path=repo/name
        assert digest(path)==expected
        for r in records(path):
            k=key(r)
            method=r["method"]
            if "|E5_" in r["qid"]:
                uid,method=r["qid"].rsplit("|",1)
                k=r["dataset"],uid
            if not method.startswith("E0_drop_"):
                assert k not in raw[method]
                raw[method][k]=r
    panel={key(r):r for r in records(root/"panel.jsonl")}
    gold={key(r):set(r["gold"]) for r in records(root/"panel_labels.jsonl")}
    assert panel.keys()==gold.keys() and len(panel)==56
    e0,e2=raw["E0"],raw["E2"]
    routes=defaultdict(dict)
    for r in records(analysis/"routing_decisions.jsonl"):
        k=key(r)
        assert k not in routes[r["method"]]
        routes[r["method"]][k]=r
    preds={m:{k:v["prediction"] for k,v in rs.items()} for m,rs in raw.items()}
    bygroup=defaultdict(list)
    for k,v in panel.items():
        bygroup[k[0],v["split"]].append(k)
    margins={}
    for k in panel:
        p=sorted(e0[k]["probabilities"].values(),reverse=True)
        margins[k]=p[0]-p[1]
    thresholds={(r["dataset"],r["budget"]):r["threshold"] for r in records(analysis/"routing_thresholds.jsonl")}
    stats={(r["split"],r["dataset"],r["method"]):r for r in csv_rows(analysis/"metrics.csv")}
    random_exp={(r["dataset"],r["split"],int(r["budget_pct"])):r for r in csv_rows(analysis/"random_expectation.csv")}
    route_audit={}
    group_cost=defaultdict(list)
    route_cost=defaultdict(dict)
    for split in ("dev","evaluation"):
        route_audit[split]={}
        for pct in (25,50,75):
            budget=pct/100
            margin_pick=0
            oracle_budget,oracle_free=0,0
            score_dist=Counter({0:Fraction(1)})
            for (domain,s),ks in bygroup.items():
                if s!=split:
                    continue
                q=quantile([margins[k] for k in bygroup[domain,"dev"]],budget)
                assert abs(q-thresholds[domain,budget])<1e-12
                chosen={k for k in ks if margins[k]<=q}
                random_count=len(chosen)
                ranked=sorted(ks,key=lambda k:hashlib.sha256(("route-v1|"+"|".join([*k,split,str(budget)])).encode()).hexdigest())
                for kind,selected in (("margin",chosen),("random",set(ranked[:random_count]))):
                    method=f"C_{kind}_{pct}"
                    target=preds.setdefault(method,{})
                    for k in ks:
                        use=k in selected
                        answer=(e2[k]["prediction"] or e0[k]["prediction"]) if use else e0[k]["prediction"]
                        actual=routes[method][k]
                        assert (actual["routed"],actual["prediction"])==(use,answer)
                        assert abs(actual["margin"]-margins[k])<1e-12
                        target[k]=answer
                        cost=dict(seconds=e0[k]["seconds"]+(e2[k]["seconds"] if use else 0),
                                  requests=1+int(use), serial_steps=e0[k]["serial_steps"]+(e2[k]["forwards"] if use else 0),
                                  output_tokens=e2[k]["output_tokens"] if use else 0)
                        route_cost[method][k]=cost
                val=[int(e0[k]["prediction"] in gold[k]) for k in ks]
                diff=[int((e2[k]["prediction"] or e0[k]["prediction"]) in gold[k])-v for k,v in zip(ks,val)]
                dist=Counter(sum(val)+sum(diff[i] for i in ix) for ix in itertools.combinations(range(len(ks)),random_count))
                pmf={x:Fraction(n,sum(dist.values())) for x,n in dist.items()}
                ex=sum(x*y for x,y in pmf.items())
                rr=random_exp[domain,split,pct]
                assert abs(float(ex)-float(rr["expected_correct"]))<1e-10
                assert int(rr["oracle_calls"])==sum(v>0 for v in diff) and int(rr["oracle_correct"])==sum(val)+sum(v>0 for v in diff)
                assert abs(float(rr["expected_output_tokens"])-random_count*mean(e2[k]["output_tokens"] for k in ks))<1e-9
                score_dist=add_distributions(score_dist,pmf)
                oracle_budget+=sum(val)+sum(sorted(diff,reverse=True)[:random_count])
                oracle_free+=sum(val)+sum(v>0 for v in diff)
                margin_pick+=len(chosen)
            ms=sum(preds[f"C_margin_{pct}"][k] in gold[k] for k in panel if panel[k]["split"]==split)
            rs=sum(preds[f"C_random_{pct}"][k] in gold[k] for k in panel if panel[k]["split"]==split)
            for kind in ("margin","random"):
                m=f"C_{kind}_{pct}"
                costs=[c for k,c in route_cost[m].items() if panel[k]["split"]==split]
                r=stats[split,"ALL",m]
                assert all(abs(mean(c[f] for c in costs)-float(r["mean_"+f]))<1e-8 for f in costs[0])
            route_audit[split][str(pct)]=dict(actual_count=margin_pick,margin_correct=ms,seeded_random_correct=rs,
                random_mean=float(sum(x*p for x,p in score_dist.items())),random_probability_equal_or_better=float(sum(v for x,v in score_dist.items() if x>=ms)),
                cost_constrained_oracle=oracle_budget,free_oracle=oracle_free,random_pmf={str(k):float(v) for k,v in sorted(score_dist.items())})
    checks=0
    for (split,domain,method),published in stats.items():
        if domain.startswith("RegisterMod10-depth-"):
            members=[k for k,q in panel.items() if k[0]=="RegisterMod10" and str(q["depth"])==domain.rsplit("-",1)[1] and q["split"]==split]
        else:
            members=[k for k,q in panel.items() if (domain=="ALL" or k[0]==domain) and q["split"]==split]
        members=[k for k in members if k in preds[method]]
        flags=[(e0[k]["prediction"] in gold[k],e2[k]["prediction"] in gold[k],preds[method][k] in gold[k]) for k in members]
        wanted=dict(n=len(flags),correct=sum(m for _,_,m in flags),invalid=sum(preds[method][k] is None for k in members),
                    w2c=sum(not k and m for k,b,m in flags),c2w=sum(k and not m for k,b,m in flags),
                    rr=sum(not k and b and m for k,b,m in flags),w2c_n=sum(not k for k,b,m in flags),
                    c2w_n=sum(k for k,b,m in flags),rr_n=sum(not k and b for k,b,m in flags))
        assert all(int(published[n])==v for n,v in wanted.items()), (method,split,domain)
        n=wanted["w2c"]+wanted["c2w"]
        p=binomtest(wanted["w2c"],n).pvalue if n else 1.
        assert abs(float(published["mcnemar_p"])-p)<1e-12
        checks+=1
    pair_methods=[("E0","E2"),("E0","E4"),("E2","E4"),("E0","E6"),("B1_0","E6"),("A3_full","E6"),
                  ("B1_0","A3_early"),("B1_decision_init","B1_decision_trained"),("B1_scratch_init","B1_scratch_trained"),
                  ("B1_decision_trained","B1_scratch_trained"),("struct_native","struct_native_trained_query"),
                  ("B2_h1","B2_h1_trained_query"),("struct_native_trained_query","B2_h1_trained_query"),("B2_fill2","B2_h2")]
    pairs={}
    generation={}
    allcall={}
    for split in ("dev","evaluation"):
        keys=[k for k,q in panel.items() if q["split"]==split]
        pairs[split]={}
        for left,right in pair_methods:
            flags=[(preds[left][k] in gold[k],preds[right][k] in gold[k]) for k in keys]
            fixed=sum(not a and b for a,b in flags)
            harmed=sum(a and not b for a,b in flags)
            nc=sum(a for a,b in flags)
            upper=1. if harmed==nc else float(beta.ppf(.975,harmed+1,nc-harmed))
            diff=[k for k in keys if preds[left][k]!=preds[right][k]]
            pairs[split][left+" -> "+right]=dict(fixed=fixed,harmed=harmed,n_ref_correct=nc,disagreements=len(diff),
                harm_upper95_clopper_pearson=upper,exact_p=float(binomtest(fixed,fixed+harmed).pvalue) if fixed+harmed else 1.,
                disagreements_qids=[list(k) for k in diff] if (left,right)==("A3_full","E6") else None)
        generation[split]={}
        for m in ("E2","E2-CoT","E4"):
            rs=[raw[m][k] for k in keys]
            generation[split][m]=dict(invalid=sum(r["prediction"] is None for r in rs),
                non_eos_cap=sum(not r["ended_with_eos"] and r["output_tokens"]==r["max_new_tokens"] for r in rs),
                invalid_with_non_eos_cap=sum(r["prediction"] is None and not r["ended_with_eos"] and r["output_tokens"]==r["max_new_tokens"] for r in rs),
                valid_correct=sum(r["prediction"] in gold[key(r)] for r in rs),valid=sum(r["prediction"] is not None for r in rs))
        allcall[split]=dict(n=len(keys),correct=sum((e2[k]["prediction"] or e0[k]["prediction"]) in gold[k] for k in keys),
                requests_per_item=2,mean_amortized_seconds=mean(e0[k]["seconds"]+e2[k]["seconds"] for k in keys))
    result=dict(metric_groups_verified=checks,raw_hashes_verified=len(source["raw_sha256"]),score_inputs_sha=digest(analysis/"score_inputs.json"),
        report_hashes={p.name:digest(p) for p in analysis.iterdir() if p.is_file()},
        paired=pairs,routing=route_audit,all_call_E0_plus_E2_invalid_to_E0=allcall,generation=generation,
        caveats=["C's offline seconds add a singleton E0 latency to padded-batch E2 elapsed / batch size. Only live same-batch measurements support deployment latency.",
                 "Exact random control matches number routed per task, not wall-clock time or output-token budget. Reported oracle_correct is unrestricted and varies independently from per-task route counts.",
                 "BF16 serving E0 caches the state and executes two passes; structural B1_0 uses an unpadded single full-sequence pass. Both are useful baselines. E6 also aligns each option's absolute positions while A3_full preserves native physical positions and uses a different FP implementation.",
                 "Trained B1 adds one learned embedding vs matched tuned decision marker. No scratch-trained top-1 changes relative to its own initialization. E4 performance is influenced by how often decoding ends with a valid answer under the cap.",
                 "RR, W2C, C2W denominators are label-dependent descriptive subsets. Bootstrap intervals with zero harms in tiny samples can look overly decisive. Exact p-values are exploratory and unadjusted."])
    path=root/("independent_audit_"+result["score_inputs_sha"][:12]+".json")
    text=json.dumps(result,ensure_ascii=False,indent=2)+"\n"
    if path.exists():
        assert path.read_text(encoding="utf-8")==text
    else:
        path.write_text(text,encoding="utf-8")
    print(path,checks)
    for split in route_audit:
        print(split,{p:(row["actual_count"],row["margin_correct"],row["random_mean"],row["random_probability_equal_or_better"]) for p,row in route_audit[split].items()})


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,required=True)
    audit(parser.parse_args())
