"""Independently reconstruct position contrasts and full-space decisions from native calls."""
import argparse
import csv
from collections import defaultdict
from hashlib import sha256
import json
from math import fsum, isclose
from pathlib import Path


def read(path):
    return [json.loads(s) for s in path.read_bytes().splitlines()]


def tab(path):
    with path.open(encoding="utf8",newline="") as f:
        return list(csv.DictReader(f))


def check(condition,message):
    if not condition:
        raise ValueError(message)


def close(a,b):
    return isclose(float(a),float(b),abs_tol=2e-10,rel_tol=2e-10)


def mean(xs):
    return fsum(xs)/len(xs)


def phase1(questions,native,folder):
    metadata={(q["dataset"],q["qid"],v["view_id"]):v for q in questions.values() for v in q["views"]}
    by_treatment={}
    confirmed_anchors=0
    for (d,qid),q in questions.items():
        if "reference_original_input_sha256" not in q:
            continue
        native_base=native["Kev-9B",d,qid,"original"]
        check(native_base["input_ids_sha256"]==q["reference_original_input_sha256"],f"Changed original anchor {(d,qid)}")
        ids=native_base["order"]
        top=sorted(range(len(ids)),key=lambda i:(-native_base["logits"][i],i))[:2]
        ab=[ids[i] for i in top]
        hashed=lambda c:sha256(json.dumps(["menu-j",d,qid,c],separators=(",",":"),ensure_ascii=False).encode()).digest()
        third=min((c for c in ids if c not in ab),key=hashed)
        check([q["A"],q["B"],q["J"]]==[*ab,third],f"Changed A/B/J selection {d} {qid}")
        confirmed_anchors+=1
    for (model,ds,qid,vid), r in native.items():
        v=metadata[ds,qid,vid]
        if vid=="original":
            continue
        q=questions[ds,qid]
        z=dict(zip(r["order"],r["logits"],strict=True))
        margin=z[q["A"]]-z[q["B"]]
        by_treatment[model,ds,qid,v["orientation"],v["position"],v["condition"]]=margin
    unique=set()
    samples={}
    for row in tab(folder/"views.csv"):
        m,d,q,o,p,c=[row[t] for t in ("model","dataset","qid","orientation","position","condition")]
        base=by_treatment[m,d,q,o,p,"full"]
        ref=by_treatment[m,d,q,o,p,"neutral"] if c=="drop_after_neutral" else base
        other=by_treatment[m,d,q,o,p,"drop" if c=="drop_after_neutral" else c]
        diff=other-ref
        strict=(other<0<ref) or (ref<0<other)
        metrics=dict(full_margin=base,treated_margin=other,abs_change=abs(diff),strict_flip=int(strict),
                     reference_margin=ref,reference_tied=int(ref==0),full_tied=int(base==0),treated_tied=int(other==0),
                     either_tied=int(ref==0 or other==0),signed_change=diff)
        check(all(close(row[key],n) for key,n in metrics.items()),f"Incorrect raw pair margin {d} {q} {o} {p} {c}")
        ident=m,d,q,o,p,c
        check(ident not in unique,"Repeated scored condition")
        unique.add(ident)
        samples[ident]=metrics
    check(len(unique)==18*len(questions)*len({k[0] for k in native}),"Missing scored position/condition")
    comparisons=tab(folder/"paired.csv")
    for r in comparisons:
        m,ds,o,c,v=(r[h] for h in ("model","dataset","orientation","condition","metric"))
        ds_items=[q for (d,q),item in questions.items() if d==ds and (r["scope"]=="all" or r["wave"]==item["wave"])]
        os=("AB","BA") if o=="both" else (o,)
        f=[mean([samples[m,ds,q,orientation,"front",c][v] for orientation in os]) for q in ds_items]
        b=[mean([samples[m,ds,q,orientation,"back",c][v] for orientation in os]) for q in ds_items]
        check(len(f)==int(r["n"]) and close(mean(f),r["left_mean"]) and close(mean(b),r["right_mean"])
              and close(mean([x-y for x,y in zip(f,b,strict=True)]),r["delta"]),f"Incorrect front/back contrast {r}")
    return dict(verified_reference_selections=confirmed_anchors,margin_observations=len(unique),
                recomputed_paired_contrasts=len(comparisons))


def phase2(questions,native,labels,folder):
    records={}
    checked=0
    for row in tab(folder/"questions.csv"):
        m,ds,qid,a=(row[k] for k in ("model","dataset","qid","arm"))
        q=questions[ds,qid]
        ids=[v["id"] for v in q["candidates"]]
        arm="repeat" if a=="original" else a
        spec=sorted((s for s in q["views"] if s["arm"]==arm),key=lambda v:v["slot"])
        if a=="original":spec=spec[:1]
        n=len(spec)
        actual=[native[m,ds,qid,v["view_id"]] for v in spec]
        base=dict(zip(actual[0]["order"],actual[0]["logits"],strict=True))
        aggregate={}
        for id_ in ids:
            contributions=[]
            for r in actual:
                observed=dict(zip(r["order"],r["logits"],strict=True))
                if id_ in observed:
                    # Pairwise-margin identity for the centered-logit update. This
                    # path operates on pairs, independently of the scoring code.
                    contributions.append(mean([(observed[id_]-observed[j])-(base[id_]-base[j]) for j in observed]))
            aggregate[id_]=base[id_]+fsum(contributions)/n
        published=json.loads(row["scores"])
        check(ids==json.loads(row["order"]) and all(close(aggregate[k],score) for k,score in zip(ids,published,strict=True)),
              f"Full-space probability score mismatch {m} {qid} {a}")
        target=max(ids,key=lambda c:aggregate[c])
        gold=labels[ds,qid]["gold"]
        gold={gold} if isinstance(gold,str) else set(gold)
        check(target==row["prediction"] and int(row["correct"])==int(target in gold),f"Prediction mismatch {m} {qid}")
        check(int(row["calls"])==n and int(row["tokens"])==sum(r["tokens"] for r in actual) and
              close(row["seconds"],fsum(r["seconds"] for r in actual)),f"Budget mismatch {m} {qid}")
        records[m,ds,qid,a]=row
        checked+=len(ids)
    check(len(records)==len(questions)*len({k[0] for k in native})*4,"Missing question/decision arm")
    contrasts=tab(folder/"paired.csv")
    for r in contrasts:
        m,ds,a,b,metric=(r[k] for k in ("model","dataset","left","right","metric"))
        ks=[qid for (d,qid),q in questions.items() if d==ds and (r["scope"]=="all" or r["wave"]==q["wave"])]
        pairs=[(float(records[m,ds,q,a][metric]),float(records[m,ds,q,b][metric])) for q in ks]
        check(len(ks)==int(r["n"]) and close(mean([x-y for x,y in pairs]),r["delta"]),f"Incorrect paired contrast {r}")
    return dict(full_space_candidate_scores=checked,verified_decisions=len(records),recomputed_paired_contrasts=len(contrasts))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase",choices=("phase1","phase2"))
    p.add_argument("--questions",required=True,type=Path)
    p.add_argument("--labels",type=Path)
    p.add_argument("--predictions",required=True,nargs="+",type=Path)
    p.add_argument("--out",type=Path,required=True)
    opts=p.parse_args()
    qs={(q["dataset"],q["qid"]):q for q in read(opts.questions)}
    all_raw=[r for path in opts.predictions for r in read(path)]
    native={(r["model"],r["dataset"],r["qid"],r["view_id"]):r for r in all_raw}
    check(len(native)==len(all_raw),"Duplicate native record")
    if opts.phase=="phase1":
        audit=phase1(qs,native,opts.out)
    else:
        if not opts.labels:p.error("--labels required for phase2")
        labels={(r["dataset"],r["qid"]):r for r in read(opts.labels)}
        audit=phase2(qs,native,labels,opts.out)
    audit.update(phase=opts.phase,questions=len(qs),calls=len(native),
                 script_sha256=sha256(Path(__file__).read_bytes()).hexdigest(),
                 scoring_manifest_sha256=sha256((opts.out/"summary.json").read_bytes()).hexdigest())
    (opts.out/"independent_audit.json").write_text(json.dumps(audit,indent=2)+"\n",encoding="utf8")
    print(audit)


if __name__=="__main__":
    main()
