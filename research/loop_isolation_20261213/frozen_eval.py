"""Offline paired evaluation for one completed split of extract.py.

Only train labels (for the position-only baseline) and the requested split's
labels are loaded. The four D selectors are clustered by original task.
"""
import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
D = HERE.parents[1]/"results/pruning_abcd_20261213/D"
PRO = HERE/"pro"
FROZEN = HERE/"frozen"
ARMS = ("hybrid", "masprism_top3", "triage", "dependency")
FRESH = ("tree", "loop2", "loop4", "raw2", "context", "singleton", "anchor")
ARCHIVE = ("D_native_C", "D_tree_C", "D_tree_B")
SEED, REPS = 20261213, 10_000


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def lines(path, expected=None):
    raw = path.read_bytes()
    if expected is not None and hashlib.sha256(raw).hexdigest() != expected:
        raise ValueError(f"SHA256 mismatch: {path}")
    return [json.loads(line) for line in raw.splitlines() if line.strip()]


def load_pro(split, manifest):
    meta = manifest["partitions"][split]
    requests = lines(PRO/split/"inputs.jsonl",meta["inputs_sha256"])
    answers = lines(PRO/split/"labels.jsonl",meta["labels_sha256"])
    assert len(requests) == len(answers) == meta["n"]
    for x,y in zip(requests,answers,strict=True):
        assert x["qid"] == y["qid"] and y["strict_gold"]
        assert set(y["strict_gold"]) <= set(y["gold"]) <= set(x["menu"])
    return requests,answers


def fit_position(manifest):
    """Learn the most often correct ordinal on the decontaminated Pro train split."""
    xs,ys = load_pro("train",manifest)
    counts = defaultdict(Counter)
    for x,y in zip(xs,ys,strict=True):
        menu = list(x["menu"])
        for key in ((y["framework"],len(menu)), (None,len(menu)), (None,None)):
            counts[key].update(menu.index(step) for step in y["gold"])

    def predict(framework, keep):
        k = len(keep)
        for level,key in (("framework_k",(framework,k)),("k",(None,k)),("global",(None,None))):
            if key in counts:
                return keep[max(range(k),key=counts[key].__getitem__)],level
        raise RuntimeError("training data empty")
    return predict


def evaluate_d(protocol, audit):
    meta = json.loads((D/"freeze.json").read_bytes())
    assert meta["inputs_sha256"]==protocol["D"]
    xs = lines(D/"inputs.jsonl",meta["inputs_sha256"])
    labels = lines(D/"labels.jsonl",meta["labels_sha256"])
    views = {}
    for file in sorted((D/"gpu").glob("shard??.jsonl")):
        seal = json.loads(file.with_suffix(".json").read_bytes())
        assert seal["identity"]["inputs"] == protocol["D"]
        assert all(seal["identity"][k]==v for k,v in protocol["checkpoint"].items())
        rows = lines(file,seal["sha256"])
        assert len(rows)==seal["rows"]
        for row in rows:
            assert row["qid"] not in views
            views[row["qid"]] = row["views"]
    assert len(xs)==len(labels)==len(views)==134
    for x,y in zip(xs,labels,strict=True):
        q = x["qid"]
        assert q==y["qid"] and y["gold"] in x["menu"] and set(x["short"])==set(ARMS)
        y.update(gold=[y["gold"]],strict_gold=[y["gold"]],benchmark="Who&When",
                 framework=q[3:-5],truncated=False)
        for arm,keep in {"full":list(x["menu"]),**x["short"]}.items():
            view = views[q][arm]
            assert keep==view["order"]==[k for k in x["menu"] if k in keep] and keep
            for m in ("tree","native"):
                z = view[m]["logits"]
                assert len(z)==len(keep) and all(map(math.isfinite,z))
                assert keep[z.index(max(z))]==view[m]["choice"]
    audit["D_labels_sha256"]=meta["labels_sha256"]
    return xs,labels,views


def load_snapshot(folder, split, xs, proto, audit):
    """Check split completeness, input order and the available stage of each shard."""
    packed = lines(FROZEN/"inputs.jsonl",proto["inputs"])
    xp = {x["qid"]:x for x in xs}
    target = [x for x in packed if x["split"]==split]
    assert len(packed)==proto["n"] and len(target)==len(xs)==len(xp)==proto["counts"][split]
    for row in target:
        source = xp[row["qid"]]
        assert {k:v for k,v in row.items() if k!="split"}=={k:v for k,v in source.items() if k!="short"}
        assert list(row["menu"])==list(source["menu"])
    scored = {}
    for i in range(3):
        path = folder/f"part{i:02}.jsonl"
        raw = path.read_bytes()
        info = {"sha256":hashlib.sha256(raw).hexdigest(),"stage":"snapshot"}
        header = path.with_suffix(".json")
        expected = packed[i::3]
        seal = json.loads(header.read_bytes()) if header.exists() else {}
        if "identity" in seal:
            ident = seal["identity"]
            assert ident["index"]==i and ident["shards"]==3 and ident["n"]==len(expected)
            assert ident["protocol"]==audit["protocol_sha256"]
            assert all(ident["meta"][k]==v for k,v in proto["checkpoint"].items())
            info["verified_identity"] = True
        records = raw.splitlines()
        if seal.get("sha256") and len(records)==len(expected):
            assert info["sha256"]==seal["sha256"] and len(records)==seal["rows"]
            info["stage"]="sealed"
        assert len(records)<=len(expected)
        info["rows"] = len(records)
        audit["parts"][path.name]=info
        for j,source in enumerate(expected):
            if source["split"]!=split:
                continue
            if j>=len(records):
                raise ValueError(f"{split} incomplete in {path.name}: missing {source['qid']}")
            r = json.loads(records[j])
            assert r["qid"]==source["qid"] and r["qid"] not in scored and r["split"]==split
            assert r["order"]==list(source["menu"]) and 0 < r["tokens"] <= 8192
            for m in FRESH:
                z=r["logits"][m]
                assert len(z)==len(r["order"]) and all(map(math.isfinite,z))
            scored[r["qid"]]=r
    assert set(scored)==set(xp)
    checks=[r["checks"] for r in scored.values() if r.get("checks")]
    audit["n_forward_checks"]=len(checks)
    if checks:
        audit["largest_checked_absolute_delta"]={
            **{key:max(c[key] for c in checks) for key in ("reference_max","reverse_loop2_max")},
            **{"delete_reverse_"+k:max(c["delete_reverse_max"][k] for c in checks)
               for k in ("context","singleton","anchor")}}
    return scored


def cases(xs,ys,scored,archive,position,audit):
    out=[]
    delta=[]
    differing=[]
    for x,y in zip(xs,ys,strict=True):
        q=x["qid"]
        r=scored[q]
        order=r["order"]
        logits={m:dict(zip(order,r["logits"][m],strict=True)) for m in FRESH}
        if archive:
            old=archive[q]["full"]
            assert r["hash"]==old["input_ids_sha256"] and r["tokens"]==old["tokens"],q
            dlogits=dict(zip(order,old["tree"]["logits"],strict=True))
            delta.extend(abs(logits["tree"][k]-dlogits[k]) for k in order)
            if max(order,key=logits["tree"].get)!=old["tree"]["choice"]:
                differing.append(q)
        for arm in (("full",*ARMS) if archive else ("full",)):
            keep=order if arm=="full" else x["short"][arm]
            prediction={m:max(keep,key=z.get) for m,z in logits.items()}
            if archive:
                v=archive[q][arm]
                prediction.update(D_native_C=v["native"]["choice"],D_tree_C=v["tree"]["choice"],
                                  D_tree_B=max(keep,key=dlogits.get))
            pos,level=position(y["framework"],keep)
            prediction.update(first=keep[0],last=keep[-1],position=pos)
            assert all(s in keep for s in prediction.values())
            out.append(dict(qid=q,group=y["group"],arm=arm,framework=y["framework"],benchmark=y["benchmark"],
                            truncated=int(y["truncated"]),tokens=r["tokens"],full_k=len(order),k=len(keep),
                            order=" ".join(keep),gold=" ".join(y["gold"]),strict_gold=" ".join(y["strict_gold"]),
                            retained=int(bool(set(keep)&set(y["gold"]))),position_source=level,**prediction))
    if archive:
        audit["D_parity"]=dict(verified_token_sha256=len(xs),full_top1_disagreements=differing,
                               max_logit_delta=max(delta),mean_logit_delta=float(np.mean(delta)))
    return out


def strata(rows):
    yield "all",rows
    for col in ("framework","benchmark","truncated"):
        groups=defaultdict(list)
        for r in rows:
            groups[r[col]].append(r)
        if len(groups)>1:
            for key,block in sorted(groups.items()):
                yield f"{col}={key}",block
    if rows[0]["arm"]!="full":
        yield "shorter_multi",[r for r in rows if 1<r["k"]<r["full_k"]]
        yield "gold_retained",[r for r in rows if r["retained"]]


def summarize(data,ww,split):
    methods=(*FRESH,"first","last","position")+(ARCHIVE if ww else ())
    refs=("tree","position")+(ARCHIVE if ww else ())
    pairs=[(m,ref) for ref in refs for m in methods if m!=ref]
    mi,bi=[np.array([methods.index(x) for x in col]) for col in zip(*pairs)]
    summary,contrasts=[],[]
    for arm in (("full",*ARMS,"pooled") if ww else ("full",)):
        selected=[r for r in data if (r["arm"]!="full" if arm=="pooled" else r["arm"]==arm)]
        for scope,rows in strata(selected):
            if not rows:
                continue
            _,cluster=np.unique([r["group"] for r in rows],return_inverse=True)
            sizes=np.bincount(cluster)
            n=len(sizes)
            draws=np.random.default_rng(SEED).integers(n,size=(REPS,n))
            weights=np.bincount((draws+np.arange(REPS)[:,None]*n).ravel(),minlength=REPS*n).reshape(REPS,n)
            denominators=weights@sizes
            preds=np.array([[r[m] for m in methods] for r in rows])
            switched=preds[:,mi]!=preds[:,bi]
            changed=switched.sum(0)
            for target in (("gold",) if ww else ("gold","strict_gold")):
                info=dict(split=split,arm=arm,scope=scope,target=target,n=len(rows),groups=n,
                          traces=len({r["qid"] for r in rows}))
                valid=[set(r[target].split()) for r in rows]
                correct=np.array([[r[m] in labels for m in methods] for r,labels in zip(rows,valid)],dtype=np.int64)
                totals=correct.sum(0)
                for m,c in zip(methods,totals):
                    summary.append(dict(**info,method=m,correct=int(c),accuracy=c/len(rows)))
                delta=correct[:,mi]-correct[:,bi]
                gain,loss=(delta==1).sum(0),(delta==-1).sum(0)
                # Pro may accept several step IDs, so a switch can retain a hit.
                right_switch=(switched & (correct[:,mi]==1) & (correct[:,bi]==1)).sum(0)
                wrong_switch=(switched & (correct[:,mi]==0) & (correct[:,bi]==0)).sum(0)
                assert np.array_equal(changed, gain+loss+right_switch+wrong_switch)
                by_group=np.zeros((n,len(methods)),dtype=np.int64)
                np.add.at(by_group,cluster,correct)
                sampled=weights@by_group
                low,high=np.quantile(100*(sampled[:,mi]-sampled[:,bi])/denominators[:,None],[.025,.975],axis=0)
                for j,(m,b) in enumerate(pairs):
                    contrasts.append(dict(**info,method=m,baseline=b,correct=totals[mi[j]],
                        baseline_correct=totals[bi[j]],gain=gain[j],loss=loss[j],switch=changed[j],
                        right_switch=right_switch[j],wrong_switch=wrong_switch[j],delta_pp=100*(gain[j]-loss[j])/len(rows),
                        low_pp=low[j],high_pp=high[j]))
    return summary,contrasts


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--split",required=True,choices=("ww","dev","test","framework_holdout"))
    p.add_argument("--parts",type=Path,default=FROZEN)
    p.add_argument("--out",type=Path,help="default frozen/eval/<split>")
    args=p.parse_args()
    split=args.split
    out=args.out or FROZEN/"eval"/split
    proto=json.loads((FROZEN/"protocol.json").read_bytes())
    assert digest(HERE/"extract.py")==proto["extract"]
    assert digest(PRO/"manifest.json")==proto["pro_manifest"]
    manifest=json.loads((PRO/"manifest.json").read_bytes())
    audit=dict(split=split,protocol_sha256=digest(FROZEN/"protocol.json"),script_sha256=digest(Path(__file__)),
               parts={},train_labels_sha256=manifest["partitions"]["train"]["labels_sha256"],
               ci="95% paired percentile by original task group. Pooled keeps all selectors together.",
               units="accuracy is a fraction. delta_pp is method minus baseline in percentage points.",
               position="Most hits at current menu size by training framework and K, then K, then globally. Earliest tie.",
               scoring="Frozen logits masked at output only. D_native_C and D_tree_C use measured menu re-scores. D_tree_B masks the archived D full-tree logits.",
               repeats=REPS,seed=SEED)
    position=fit_position(manifest)
    if split=="ww":
        xs,ys,archive=evaluate_d(proto,audit)
    else:
        xs,ys=load_pro(split,manifest)
        archive={}
        audit["labels_sha256"]=manifest["partitions"][split]["labels_sha256"]
    scored=load_snapshot(args.parts,split,xs,proto,audit)
    rows=cases(xs,ys,scored,archive,position,audit)
    summary,contrasts=summarize(rows,split=="ww",split)
    out.mkdir(parents=True,exist_ok=True)
    for name,items in [("cases",rows),("summary",summary),("contrasts",contrasts)]:
        target=out/f"{name}.csv"
        with target.open("w",encoding="utf-8-sig",newline="") as stream:
            w=csv.DictWriter(stream,fieldnames=list(items[0]))
            w.writeheader()
            w.writerows(items)
        audit[name+"_sha256"]=digest(target)
    (out/"audit.json").write_bytes((json.dumps(audit,indent=2)+"\n").encode())
    print(split, "n", len(xs), "groups",len({r["group"] for r in rows}),out)
    if archive:
        print(audit["D_parity"])
    for arm in dict.fromkeys(r["arm"] for r in summary):
        print(arm,{r["method"]:r["correct"] for r in summary if r["arm"]==arm and r["scope"]=="all" and r["target"]=="gold"})


if __name__=="__main__":
    main()
