"""Score the frozen two-stage candidate interventions and equal-budget full-menu decisions."""
import argparse
from collections import defaultdict
import csv
from functools import lru_cache
import json
from pathlib import Path
import statistics

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
import numpy as np

from kev_menu_paired_prepare import read_rows, sha
from kev_scale_stability_score import check, key, unique


MODELS = ("Kev-9B","Kev-27B")
ORIENTATIONS = ("AB","BA")
POSITIONS = ("front","middle","back")
ARMS = ("repeat","reorder","mixed")


def csv_output(path, rows):
    with path.open("w",encoding="utf-8",newline="") as f:
        w = csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def choice(menu, scores):
    return menu[int(np.argmax(scores))]


def predictions(files, questions):
    by_model = defaultdict(dict)
    expected = {(*key(q),v["view_id"]):v for q in questions.values() for v in q["views"]}
    check(len(expected)==sum(len(q["views"]) for q in questions.values()),"Repeated registered view ID")
    for file in files:
        for r in read_rows(file):
            k = (*key(r),r["view_id"])
            m = r["model"]
            check(k in expected and m in MODELS and k not in by_model[m],f"Unregistered/duplicate {m} {k}")
            order = r["order"]
            z = np.asarray(r["logits"],dtype=float)
            check(order==expected[k]["order"] and z.shape==(len(order),) and np.isfinite(z).all() and
                  r["prediction"]==choice(order,z) and r["tokens"]>0 and r["physical_batch"]==1 and
                  np.isfinite(r["seconds"]) and r["seconds"]>0, f"Invalid native call {m} {k}")
            check(all(len(r[f])==len(order) for f in ("choice_positions","choice_starts","choice_span_sha256"))
                  and all(0<=s<e<r["tokens"] for s,e in zip(r["choice_starts"],r["choice_positions"],strict=True)),
                  f"Invalid candidate token coordinates {m} {k}")
            by_model[m][k] = r
    check(set(by_model)==set(MODELS) and all(t.keys()==expected.keys() for t in by_model.values()),
          "Incomplete two-model panel")
    for k in expected:
        left,right = [by_model[m][k] for m in MODELS]
        check(all(left[f]==right[f] for f in ("tokens","input_ids_sha256","choice_starts","choice_positions",
                                             "choice_span_sha256")),f"Cross-size token mismatch {k}")
    return by_model


def strata(questions):
    groups = defaultdict(list)
    for k,q in sorted(questions.items()):
        groups[k[0],"all","all"].append(k)
        groups[k[0],"wave",q["wave"]].append(k)
    return groups


def unit_id(q):
    return q["qid"] if q["dataset"]=="AQuA-RAT" else q["group"]


@lru_cache(maxsize=8)
def weights(layout):
    # One count per selected source task, applied to every trajectory in that task.
    rng=np.random.default_rng(20261203)
    w=np.zeros((10000,len(layout)),dtype=float)
    for wave in sorted({a for a,b in layout}):
        groups=sorted({b for a,b in layout if a==wave})
        samples=rng.multinomial(len(groups),np.ones(len(groups))/len(groups),size=len(w))
        ix={g:i for i,g in enumerate(groups)}
        for i,(a,b) in enumerate(layout):
            if a==wave:w[:,i]=samples[:,ix[b]]
    return w/w.sum(axis=1,keepdims=True)


def estimate(qs, keys, values):
    values=np.asarray(values,dtype=float)
    layout=tuple((qs[k]["wave"],unit_id(qs[k])) for k in keys)
    draw=np.einsum("ij,j->i",weights(layout),values)
    lo,hi=np.quantile(draw,[.025,.975])
    return float(values.mean()),float(lo),float(hi)


def contrast(qs, keys, left_values, right_values, **meta):
    left,right = np.asarray(left_values),np.asarray(right_values)
    delta,lo,hi = estimate(qs,keys,left-right)
    return dict(**meta,n=len(keys),units=len({unit_id(qs[k]) for k in keys}),
                left_mean=left.mean(),right_mean=right.mean(),delta=delta,ci_low=lo,ci_high=hi)


def cell(qs, keys, values, **meta):
    value,lo,hi = estimate(qs,keys,values)
    return dict(**meta,n=len(keys),units=len({unit_id(qs[k]) for k in keys}),mean=value,ci_low=lo,ci_high=hi)


def stage1(qs, models):
    scored, questions, cost = [], [], []
    stats, contrasts, scales = [], [], []
    mapping = {}
    for k,q in sorted(qs.items()):
        a,b,j = (q[f] for f in ("A","B","J"))
        check(len({a,b,j})==3, f"Non-distinct A/B/J {k}")
        ids = [c["id"] for c in q["candidates"]]
        rest = [i for i in ids if i not in (a,b,j)]
        views = {(v["orientation"],v["position"],v["condition"]):v for v in q["views"] if v["view_id"]!="original"}
        original = models["Kev-9B"][*k,"original"]
        ranked = sorted(zip(original["order"],original["logits"]),key=lambda t:-t[1])
        check(original["order"]==ids and [r[0] for r in ranked[:2]]==[a,b],f"9B reference top two mismatch {k}")
        for m in MODELS:
            calls = models[m]
            for orientation in ORIENTATIONS:
                pair = [a,b] if orientation=="AB" else [b,a]
                drop_ref = None
                for pos, offset in zip(POSITIONS,(0,1,2),strict=True):
                    three = pair.copy()
                    three.insert(offset,j)
                    records = {}
                    for c in ("full","neutral","drop"):
                        v = views[orientation,pos,c]
                        r = calls[*k,v["view_id"]]
                        check(r["order"]==(pair if c=="drop" else three)+rest,f"Invalid treatment order {k} {v}")
                        records[c]=r
                    full = records["full"]
                    neutral = records["neutral"]
                    drop = records["drop"]
                    # Coordinates and all untouched candidate tokens must be identical.
                    check(full["tokens"]==neutral["tokens"] and full["input_ids_sha256"]!=neutral["input_ids_sha256"]
                          and full["choice_positions"]==neutral["choice_positions"] and full["choice_starts"]==neutral["choice_starts"],
                          f"Unmatched neutralization {k} {orientation} {pos}")
                    for i,opt in enumerate(full["order"]):
                        check((full["choice_span_sha256"][i]==neutral["choice_span_sha256"][i])==(opt!=j),
                              f"Neutral changed wrong candidate {k} {opt}")
                    if drop_ref is None:
                        drop_ref = drop
                    check(all(drop_ref[f]==drop[f] for f in ("input_ids_sha256","order","logits")),f"Drop alias drift {k}")
                    def margin(r):
                        return r["logits"][r["order"].index(a)]-r["logits"][r["order"].index(b)]
                    base = margin(full)
                    for cond in ("neutral","drop","drop_after_neutral"):
                        treated = records["drop" if cond=="drop_after_neutral" else cond]
                        reference_condition = "neutral" if cond=="drop_after_neutral" else "full"
                        reference = margin(records[reference_condition])
                        after = margin(treated)
                        rec = dict(dataset=k[0],qid=k[1],group=q["group"],wave=q["wave"],model=m,
                                   A=a,B=b,J=j,orientation=orientation,position=pos,condition=cond,
                                   reference_condition=reference_condition,full_margin=base,reference_margin=reference,
                                   treated_margin=after,signed_change=after-reference,
                                   abs_change=abs(after-reference),strict_flip=int(after*reference<0),
                                   either_tied=int(after==0 or reference==0),reference_tied=int(reference==0),
                                   full_tied=int(base==0),treated_tied=int(after==0))
                        for name,run in (("reference",records[reference_condition]),("treated",treated)):
                            rec[name+"_tokens"]=run["tokens"]
                            for candidate,ident in (("A",a),("B",b)):
                                i=run["order"].index(ident)
                                rec[f"{name}_{candidate}_start"]=run["choice_starts"][i]
                                rec[f"{name}_{candidate}_end"]=run["choice_positions"][i]
                        scored.append(rec)
                        mapping[k,m,orientation,pos,cond]=rec
            cost.append(dict(dataset=k[0],qid=k[1],model=m,arm="stage1",calls=len(q["views"]),
                             seconds=sum(calls[*k,v["view_id"]]["seconds"] for v in q["views"]),
                             tokens=sum(calls[*k,v["view_id"]]["tokens"] for v in q["views"])))
            for cond in ("original","full","neutral","drop"):
                called=[calls[*k,v["view_id"]] for v in q["views"] if v.get("condition","original")==cond]
                cost.append(dict(dataset=k[0],qid=k[1],model=m,arm=cond,calls=len(called),
                                 seconds=sum(r["seconds"] for r in called),tokens=sum(r["tokens"] for r in called)))
            for pos in POSITIONS:
                for c in ("neutral","drop","drop_after_neutral"):
                    both = [mapping[k,m,o,pos,c] for o in ORIENTATIONS]
                    rec = dict(dataset=k[0],qid=k[1],group=q["group"],wave=q["wave"],model=m,position=pos,condition=c)
                    for metric in ("full_margin","reference_margin","treated_margin","signed_change","abs_change","strict_flip","either_tied"):
                        rec[metric]=np.mean([r[metric] for r in both])
                    mapping[k,m,"both",pos,c]=rec
                    questions.append(rec)
    for (ds,scope,wave),ks in strata(qs).items():
        for m in MODELS:
            for o in ("both",*ORIENTATIONS):
                for c in ("drop","neutral","drop_after_neutral"):
                    for metric in ("signed_change","abs_change","strict_flip","either_tied"):
                        meta=dict(dataset=ds,scope=scope,wave=wave,model=m,orientation=o,condition=c,metric=metric,
                                  secondary_control=int(c=="drop_after_neutral"))
                        values={p:[mapping[k,m,o,p,c][metric] for k in ks] for p in POSITIONS}
                        for pos in POSITIONS:
                            stats.append(cell(qs,ks,values[pos],**meta,position=pos))
                        contrasts.append(contrast(qs,ks,values["front"],values["back"],**meta,
                                                  comparison="front_minus_back"))
        for c in ("drop","neutral","drop_after_neutral"):
            for metric in ("signed_change","abs_change","strict_flip"):
                effects={m:[mapping[k,m,"both","front",c][metric]-mapping[k,m,"both","back",c][metric] for k in ks]
                         for m in MODELS}
                scales.append(contrast(qs,ks,effects["Kev-27B"],effects["Kev-9B"],dataset=ds,scope=scope,wave=wave,
                                       condition=c,metric=metric,comparison="27B_minus_9B_front_minus_back"))
    tables=dict(views=scored,questions=questions,position_stats=stats,paired=contrasts,scale_contrasts=scales)
    return tables,cost


def full_scores(ids, views):
    base = np.asarray(views[0]["logits"],dtype=float)
    check(views[0]["order"]==ids,"Slot 0 must be a real original call in every arm")
    net = np.zeros_like(base)
    for r in views:
        ix = [ids.index(c) for c in r["order"]]
        z = np.asarray(r["logits"])
        net[ix] += (z-z.mean())-(base[ix]-base[ix].mean())
    # With complete menus this equals the mean logits up to a constant. Preserve exact
    # ties by directly using that identity instead of subtracting large offsets.
    if all(len(r["order"])==len(ids) for r in views):
        average = np.mean([[r["logits"][r["order"].index(c)] for c in ids] for r in views],axis=0)
        return average + (base.mean()-average.mean())
    return base+net/len(views)


def stage2(qs,labels,models):
    selected, cost, paired, absolute, scales = [],[],[],[],[]
    mapped = {}
    for k,q in sorted(qs.items()):
        ids = [c["id"] for c in q["candidates"]]
        b = min(5,len(ids))
        gold = labels[k]["gold"]
        gold = [gold] if isinstance(gold,str) else gold
        check(set(gold) and set(gold)<=set(ids),f"Invalid label {k}")
        specs=unique(q["views"],lambda v:(v["arm"],v["slot"]),f"scheduled slot {k}")
        check(set(specs)=={(a,i) for a in ARMS for i in range(b)},f"Unequal number of calls {k}")
        for m in MODELS:
            runs={arm:[models[m][*k,specs[arm,i]["view_id"]] for i in range(b)] for arm in ARMS}
            base = runs["repeat"][0]
            for r in [*runs["repeat"],runs["reorder"][0],runs["mixed"][0]]:
                check(all(base[f]==r[f] for f in ("order","input_ids_sha256","logits","tokens")),f"Original replay drift {k} {m}")
            check(all(v["order"]==ids for v in runs["repeat"]) and all(set(v["order"])==set(ids) for v in runs["reorder"]),
                  f"Incorrect full-menu baseline {k}")
            for i in range(b-2):
                left,right = runs["reorder"][i],runs["mixed"][i]
                check(all(left[f]==right[f] for f in ("order","input_ids_sha256","logits","tokens")),f"Unmatched common prefix {k}")
            last=[s["order"] for s in runs["mixed"][-2:]]
            check(len(last[0])==len(ids)-1 and len(last[1])==len(ids)-2 and set(last[1]) < set(last[0]) and
                  all(order==[v for v in ids if v in order] for order in last),f"Incorrect mixed deletion {k}")
            for arm,rs in [("original", [base]),*runs.items()]:
                scores=full_scores(ids,rs)
                top=choice(ids,scores)
                hit=[ids.index(c) for c in gold]
                rec=dict(dataset=k[0],qid=k[1],group=q["group"],wave=q["wave"],model=m,arm=arm,
                         prediction=top,correct=int(top in gold),gold=json.dumps(gold),order=json.dumps(ids),
                         scores=json.dumps(scores.tolist()),calls=len(rs),seconds=sum(r["seconds"] for r in rs),
                         tokens=sum(r["tokens"] for r in rs),nll=float(np.logaddexp.reduce(scores)-np.logaddexp.reduce(scores[hit])),
                         original_choice=base["prediction"],changed=int(top!=base["prediction"]))
                selected.append(rec)
                mapped[k,m,arm]=rec
                cost.append({f:rec[f] for f in ("dataset","qid","model","arm","calls","seconds","tokens")})
    for (ds,scope,wave),ks in strata(qs).items():
        for m in MODELS:
            for a in ("original",*ARMS):
                vals=[mapped[k,m,a]["correct"] for k in ks]
                absolute.append(cell(qs,ks,vals,dataset=ds,scope=scope,wave=wave,model=m,arm=a,correct=sum(vals)))
            for a,h in (("mixed","reorder"),("mixed","repeat"),("reorder","repeat"),("repeat","original"),
                        ("mixed","original"),("reorder","original")):
                for metric in ("correct","nll","seconds","tokens"):
                    left=[mapped[k,m,a][metric] for k in ks];right=[mapped[k,m,h][metric] for k in ks]
                    transition=[l-r for l,r in zip(left,right,strict=True)]
                    paired.append(contrast(qs,ks,left,right,dataset=ds,scope=scope,wave=wave,model=m,left=a,right=h,
                                           metric=metric,rescues=transition.count(1) if metric=="correct" else None,
                                           harms=transition.count(-1) if metric=="correct" else None,
                                           both_wrong=sum(l==r==0 for l,r in zip(left,right,strict=True)) if metric=="correct" else None,
                                           different_wrong=sum(not mapped[k,m,a]["correct"] and not mapped[k,m,h]["correct"] and
                                                               mapped[k,m,a]["prediction"]!=mapped[k,m,h]["prediction"]
                                                               for k in ks) if metric=="correct" else None))
        for a,h in (("original",None),("reorder",None),("mixed",None),("mixed","reorder")):
            effects={m:[mapped[k,m,a]["correct"]-(mapped[k,m,h]["correct"] if h else 0) for k in ks] for m in MODELS}
            scales.append(contrast(qs,ks,effects["Kev-27B"],effects["Kev-9B"],dataset=ds,scope=scope,wave=wave,
                                   arm_left=a,arm_right=h,metric="correct",comparison="27B_minus_9B"))
    return dict(questions=selected,accuracy=absolute,paired=paired,scale_contrasts=scales),cost


def plot(phase,tables,out):
    first=phase=="phase1"
    rows=[r for r in tables["position_stats" if first else "paired"] if r["scope"]=="all"]
    datasets=sorted({r["dataset"] for r in rows})
    fig, axes=plt.subplots(2 if first else 1,len(datasets),squeeze=False,layout="constrained",
                          figsize=(4.6*len(datasets),5.7 if first else 3.5))
    for j,ds in enumerate(datasets):
        for i,metric in enumerate(("abs_change","strict_flip") if first else ("correct",)):
            ax=axes[i,j]
            for mi,(m,color) in enumerate(zip(MODELS,("#165f80","#bd5927"),strict=True)):
                if first:
                    for ci,(cond,style) in enumerate((("drop","-"),("neutral","--"))):
                        series={r["position"]:r for r in rows if r["dataset"]==ds and r["model"]==m and
                                r["condition"]==cond and r["metric"]==metric and r["orientation"]=="both"}
                        points=[series[p] for p in POSITIONS]
                        x=np.arange(3)+(.045*(2*mi+ci-1.5))
                        y=np.array([r["mean"] for r in points]); mult=100 if metric=="strict_flip" else 1
                        ax.errorbar(x,y*mult,yerr=mult*np.array([[max(0,r["mean"]-r["ci_low"]) for r in points],
                                                               [max(0,r["ci_high"]-r["mean"]) for r in points]]),
                                    color=color,ls=style,marker="o" if ci==0 else "s",ms=4,lw=1.4,capsize=2,
                                    label=f"{m}, {cond}")
                    ax.set_xticks(range(3),["Front","Middle","Back"])
                    ax.set_xlabel("Position of J")
                else:
                    pairs=[("reorder","repeat"),("mixed","repeat"),("mixed","reorder")]
                    points=[next(r for r in rows if r["dataset"]==ds and r["model"]==m and r["metric"]=="correct"
                                 and (r["left"],r["right"])==pair) for pair in pairs]
                    ax.errorbar(np.arange(3)+.06*(mi-.5),[100*r["delta"] for r in points],
                                yerr=100*np.array([[max(0,r["delta"]-r["ci_low"]) for r in points],
                                                  [max(0,r["ci_high"]-r["delta"]) for r in points]]),
                                ls="none",color=color,marker="o",capsize=3,label=m)
                    ax.axhline(0,color="#888",lw=.8)
                    ax.set_xticks(range(3),["Reorder\n− repeat","Mixed\n− repeat","Mixed\n− reorder"])
            ax.grid(axis="y",alpha=.22);ax.spines[["top","right"]].set_visible(False)
            if i==0:ax.set_title(ds)
            if j==0:
                ax.set_ylabel(("Mean absolute margin change" if metric=="abs_change" else "Strict A/B reversals (%)")
                              if first else "Paired accuracy difference (pp)")
    fig.legend(*axes[0,0].get_legend_handles_labels(),loc="outside upper center",ncols=4 if first else 2,frameon=False)
    fig.savefig(out/("position_effects.png" if first else "budget_comparison.png"),dpi=170,bbox_inches="tight")
    plt.close(fig)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase",choices=["phase1","phase2"])
    for flag in ("questions","out"):p.add_argument("--"+flag,type=Path,required=True)
    p.add_argument("--labels",type=Path)
    p.add_argument("--predictions",type=Path,nargs="+",required=True)
    args=p.parse_args()
    qs=unique(read_rows(args.questions),key,"question")
    raw=predictions(args.predictions,qs)
    check(qs,"Empty cohort")
    if args.phase=="phase1":
        tables,cost=stage1(qs,raw)
    else:
        if not args.labels:p.error("phase2 requires --labels after inference is frozen")
        labels=unique(read_rows(args.labels),key,"label")
        check(labels.keys()==qs.keys(),"Label coverage mismatch")
        tables,cost=stage2(qs,labels,raw)
    times=defaultdict(list)
    for r in cost:times[r["model"],r["dataset"],r["arm"]].append(r)
    tables["latency"]=[dict(model=m,dataset=d,arm=a,n=len(rs),calls=sum(r["calls"] for r in rs),
                            tokens=sum(r["tokens"] for r in rs),mean_question_ms=1000*np.mean([r["seconds"] for r in rs]),
                            p50_question_ms=1000*statistics.median(r["seconds"] for r in rs),
                            p95_question_ms=1000*np.quantile([r["seconds"] for r in rs],.95)) for (m,d,a),rs in times.items()]
    args.out.mkdir(exist_ok=True,parents=True)
    for name,rs in tables.items():csv_output(args.out/(name+".csv"),rs)
    plot(args.phase,tables,args.out)
    files=[args.questions,*args.predictions]+([args.labels] if args.phase=="phase2" else [])
    summary=dict(phase=args.phase,questions=len(qs),rows={m:len(t) for m,t in raw.items()},
                 inputs=[dict(path=f.as_posix(),sha256=sha(f)) for f in files],script_sha256=sha(Path(__file__)),
                 ci="10,000 paired bootstrap draws, seed 20261203. Per-question effects are equally weighted. "
                    "Resample source-task clusters in trace cohorts or entire AQuA questions within waves. Pointwise 95% CIs.")
    (args.out/"summary.json").write_text(json.dumps(summary,indent=2)+"\n",encoding="utf8")
    print(args.phase,len(qs),summary["rows"])


if __name__=="__main__":
    main()
