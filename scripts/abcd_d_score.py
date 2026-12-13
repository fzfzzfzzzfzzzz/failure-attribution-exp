"""Independently join and evaluate experiment D after inference, checking prior archives."""
import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import math
from pathlib import Path
from statistics import mean, median

import numpy as np
from abcd_d_freeze import DEP, OUT, PANELS, SCALE, TREE, assemble, digest, read, rows, save

ARMS = ("hybrid","masprism_top3","triage","dependency")
MODELS = ("native","tree")


def csv_write(path, data):
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(data[0]))
        writer.writeheader()
        writer.writerows(data)


def old_outputs():
    native = {}
    for arm, path in {"full":SCALE, **PANELS}.items():
        folder = path/("final-out" if path == DEP else "kev4")
        file = folder/"predictions.jsonl"
        assert digest(file) == read(folder/"complete.json")["predictions_sha256"]
        native[arm] = {(r["qid"],tuple(r["order"])):r for r in rows(file) if r["dataset"] == "Who&When"}
    assert digest(TREE/"predictions.jsonl") == read(TREE/"summary.json")["outputs"]["predictions.jsonl"]
    tree = {r["id"]:r["scores"]["tree"]["original"] for r in rows(TREE/"predictions.jsonl") if r["dataset"]=="Who&When"}
    return native, tree


def choose(view, model, keep):
    z = dict(zip(view["order"],view[model]["logits"],strict=True))
    assert all(map(math.isfinite,z.values())) and view[model]["choice"] == max(z,key=z.get)
    assert view[model]["seconds"]>0
    return max(keep,key=z.get)


def load_predictions(directory, cpu, protocol, partial):
    name = "cpu" if cpu else "shard"
    expected = read(SCALE/"kev4/setup.json")["shards"][0]["identity"]
    parts = sorted(directory.glob(name+"??.jsonl"))
    assert parts
    metadata, values = [], {}
    for f in parts:
        header = read(f.with_suffix(".json"))
        meta = header["identity"]
        assert meta["inputs"] == protocol["inputs_sha256"]
        assert meta["revision"] == expected["revision"] and meta["base_revision"] == expected["base_revision"]
        assert meta["weights"] == {k:expected["release_files"][k] for k in ("head.pt","adapter_model.safetensors")}
        assert meta["precision"] == ("torch.float32" if cpu else "torch.bfloat16")
        for k,v in meta["scripts"].items():
            assert digest(Path(__file__).with_name(k)) == v, k
        for k,v in meta["vendor"].items():
            assert v == digest(Path(__file__).resolve().parents[1]/"vendor/kev/kev"/k), k
        if cpu:
            val = header["validation"]
            for m in MODELS:
                assert val["direct"][m]["choice"] == val["cached"][m]["choice"]
                assert max(abs(x-y) for x,y in zip(val["direct"][m]["logits"], val["cached"][m]["logits"], strict=True))<.001
            sharing = directory/("sharing"+f.stem[-2:]+".json")
            if sharing.exists():
                record = read(sharing)
                assert digest(Path(__file__).with_name("abcd_d_share.py")) == record["script"]
                start = f.read_bytes().splitlines(keepends=True)[:len(record["no_snapshot"])]
                assert hashlib.sha256(b"".join(start)).hexdigest()==record["before"]
                header["sharing"] = record
        items = rows(f)
        if not partial:
            assert digest(f) == header["sha256"] and len(items)==header["rows"]==meta["n"]
        for row in items:
            assert row["qid"] not in values
            values[row["qid"]] = row
        metadata.append(header)
    if not partial:
        assert all(h["identity"]["shards"] == len(parts) for h in metadata)
        assert {h["identity"]["index"] for h in metadata} == set(range(len(parts)))
    return values,metadata


def align(data,labels,values):
    old, tree = old_outputs()
    parity, details, times = [], [], []
    for row,label in zip(data,labels,strict=True):
        q = row["qid"]
        assert label["qid"] == q
        if q not in values:
            continue
        value = values[q]
        views = value["views"]
        g, full = label["gold"], list(row["menu"])
        assert views.keys() == {"full",*ARMS} and len({v["state_tokens"] for v in views.values()}) == 1
        assert list(tree[q]) == full
        for arm, order in {"full":full,**row["short"]}.items():
            cur = views[arm]
            assert cur["order"] == order
            for m in MODELS:
                pred = choose(cur, m, order)
                if m == "tree" and arm != "full":
                    continue
                if m == "native":
                    ref = old[arm].get((q, tuple(order)))
                    if len(order)==1:
                        assert pred == order[0]
                        continue
                    assert ref is not None and cur["tokens"] == ref["tokens"]
                    assert cur["input_ids_sha256"] == ref["input_ids_sha256"]
                    z = ref["logits"]
                else:
                    z = list(tree[q].values())
                prior = order[z.index(max(z))]
                parity.append(dict(qid=q,arm=arm,model=m,same_choice=int(pred==prior),prior=prior,current=pred,
                                   max_abs_logit_delta=max(abs(u-v) for u,v in zip(cur[m]["logits"],z,strict=True))))
        for m in MODELS:
            for arm in ("full", *ARMS):
                times.append(dict(qid=q,arm=arm,model=m,k=len(views[arm]["order"]),
                                  tokens=views[arm]["tokens"],seconds=views[arm][m]["seconds"],
                                  shared_prefix_seconds=value.get("prefix_seconds",0.),
                                  tree_preparation_seconds=value.get("tree_setup_seconds",0.)))
        for arm in ARMS:
            keep = row["short"][arm]
            a = {m:choose(views["full"],m,full) for m in MODELS}
            b = {m:choose(views["full"],m,keep) for m in MODELS}
            c = {m:choose(views[arm],m,keep) for m in MODELS}
            for m in MODELS:
                if a[m] in keep:
                    assert a[m] == b[m]
                if len(keep) == 1 or keep == full:
                    assert b[m] == c[m]
                details.append(dict(arm=arm, qid=q, group=label["group"], model=m, gold=g, full_k=len(full),
                                    k=len(keep), order=" ".join(keep), shrunk=int(len(keep)<len(full)),
                                    opportunity=int(1<len(keep)<len(full)), gold_retained=int(g in keep),
                                    a=a[m], b=b[m], c=c[m], both_a_correct=int(all(x==g for x in a.values())),
                                    both_b_correct=int(all(x==g for x in b.values())),
                                    a_correct=int(a[m]==g), b_correct=int(b[m]==g), c_correct=int(c[m]==g),
                                    ab_gain=int(a[m]!=g==b[m]),ab_loss=int(a[m]==g!=b[m]),
                                    ab_wrong_switch=int(a[m]!=b[m] and g not in (a[m],b[m])),
                                    bc_gain=int(b[m]!=g==c[m]),bc_loss=int(b[m]==g!=c[m]),
                                    bc_wrong_switch=int(b[m]!=c[m] and g not in (b[m],c[m])),
                                    bc_switch=int(b[m]!=c[m]),correct_at_risk=int(a[m]==g and g in keep and 1<len(keep)<len(full)),
                                    original_native_abc_match=int([a[m],b[m],c[m]]==label["historical"][arm]) if m=="native" else ""))
    return details,parity,times


def summarize(details):
    result = []
    for arm in ARMS:
        for m in MODELS:
            members = [r for r in details if r["arm"]==arm and r["model"]==m]
            for scope, fn in {
                    "all":lambda r:True, "shorter_multi":lambda r:r["opportunity"],
                    "singleton":lambda r:r["k"]==1, "unchanged_menu":lambda r:not r["shrunk"],
                    "gold_retained":lambda r:r["gold_retained"],
                    "a_correct":lambda r:r["a_correct"], "a_correct_at_risk":lambda r:r["correct_at_risk"],
                    "common_a":lambda r:r["both_a_correct"],
                    "common_a_at_risk":lambda r:r["both_a_correct"] and r["correct_at_risk"],
                    "common_b_multi":lambda r:r["both_b_correct"] and r["opportunity"]}.items():
                sub = [r for r in members if fn(r)]
                n = len(sub)
                counts = {key:sum(r[key] for r in sub) for key in
                          ("gold_retained","a_correct","b_correct","c_correct","ab_gain","ab_loss","ab_wrong_switch",
                           "bc_gain","bc_loss","bc_wrong_switch","bc_switch","correct_at_risk")}
                assert counts["b_correct"]-counts["a_correct"] == counts["ab_gain"]-counts["ab_loss"]
                assert counts["c_correct"]-counts["b_correct"] == counts["bc_gain"]-counts["bc_loss"]
                assert counts["bc_switch"] == counts["bc_gain"]+counts["bc_loss"]+counts["bc_wrong_switch"]
                result.append(dict(arm=arm,model=m,scope=scope,n=n,groups=len({r["group"] for r in sub}),**counts,
                                   at_risk_loss=sum(r["bc_loss"] for r in sub if r["correct_at_risk"]),
                                   c_accuracy=counts["c_correct"]/n if n else None))
    return result


def paired(details):
    estimates = []
    for arm in ARMS:
        grouped = defaultdict(dict)
        for r in details:
            if r["arm"]==arm:
                grouped[r["qid"]][r["model"]] = r
        for scope,metric in [("all","c_correct"),("all","bc_switch"),("shorter_multi","bc_switch"),
                             ("common_a_at_risk","bc_loss"),("common_b_multi","bc_loss")]:
            groups = defaultdict(list)
            for cases in grouped.values():
                a,b = cases["native"],cases["tree"]
                if scope=="shorter_multi" and not a["opportunity"]:
                    continue
                if scope=="common_a_at_risk" and not (a["both_a_correct"] and a["correct_at_risk"]):
                    continue
                if scope=="common_b_multi" and not (a["both_b_correct"] and a["opportunity"]):
                    continue
                groups[a["group"]].append((a[metric],b[metric]))
            if not groups:
                continue
            diff = np.array([sum(b-a for a,b in g) for g in groups.values()])
            n = np.array(list(map(len,groups.values())))
            idx = np.random.default_rng(20261213).integers(0,len(n),size=(10000,len(n)))
            lo,hi = np.quantile(100*diff[idx].sum(axis=1)/n[idx].sum(axis=1),[.025,.975])
            counts = Counter(x for g in groups.values() for x in g)
            estimates.append(dict(arm=arm,scope=scope,metric=metric,n=int(n.sum()),groups=len(n),both=counts[1,1],
                                  native_only=counts[1,0],tree_only=counts[0,1],neither=counts[0,0],
                                  tree_minus_native_pp=100*diff.sum()/n.sum(),cluster_low=lo,cluster_high=hi))
    return estimates


def switches(details, values):
    output = []
    for r in details:
        if r["b"] == r["c"]:
            continue
        q,m = r["qid"],r["model"]
        def margin(name):
            v = values[q]["views"][name]
            scores = dict(zip(v["order"], v[m]["logits"], strict=True))
            return scores[r["b"]]-scores[r["c"]]
        before,after = margin("full"),margin(r["arm"])
        assert before>=0 and after<=0
        output.append(dict(qid=q, arm=r["arm"], model=m, order=r["order"], gold=r["gold"],
                           a=r["a"], b=r["b"], c=r["c"], b_minus_c_before=before, b_minus_c_after=after,
                           bc_gain=r["bc_gain"], bc_loss=r["bc_loss"], bc_wrong_switch=r["bc_wrong_switch"]))
    return output


def main(args):
    inputs,labels,hashes = assemble()
    protocol = read(OUT/"freeze.json")
    assert protocol["sources"] == hashes and rows(OUT/"inputs.jsonl")==inputs and rows(OUT/"labels.jsonl")==labels
    assert digest(OUT/"inputs.jsonl")==protocol["inputs_sha256"] and digest(OUT/"labels.jsonl")==protocol["labels_sha256"]
    directory = OUT/("cpu" if args.cpu else "gpu")
    values,metadata = load_predictions(directory,args.cpu,protocol,args.partial)
    assert values.keys() <= {r["qid"] for r in inputs}
    assert args.partial or len(values)==len(inputs)==134
    details,parity,times = align(inputs,labels,values)
    assert len(details)==len(values)*8
    if not args.partial:
        assert len(parity)==758 and sum(r["model"]=="native" for r in parity)==624
        assert sum(r["k"]==1 for r in details)==92
        assert sum(not r["shrunk"] for r in details)==2
    target = directory/"progress" if args.partial else directory
    target.mkdir(parents=True,exist_ok=True)
    metrics = summarize(details)
    timing = []
    for m in MODELS:
        for arm in ("full",*ARMS):
            sub = [r for r in times if r["arm"]==arm and r["model"]==m]
            secs = [r["seconds"] for r in sub]
            timing.append(dict(arm=arm,model=m,n=len(secs),sum_seconds=sum(secs),mean_seconds=mean(secs),
                               median_seconds=median(secs),p90_seconds=float(np.quantile(secs,.9))))
    for filename,table in [("cases",details),("summary",metrics),("paired",paired(details)),("parity",parity),
                           ("timings",times),("timing_summary",timing)]:
        csv_write(target/(filename+".csv"),table)
    switch_rows = switches(details, values)
    if switch_rows:
        csv_write(target/"switches.csv", switch_rows)
    save(target/"audit.json",dict(partial=args.partial, n=len(values), groups=len({r["group"] for r in details}),
         prior_checks=len(parity), native_token_hash_matches=sum(r["model"]=="native" for r in parity),
         max_prior_logit_diff=max(r["max_abs_logit_delta"] for r in parity),
         prior_choice_changes=Counter(r["model"]+"_"+r["arm"] for r in parity if not r["same_choice"]),
         native_abc_differences=sum(r["original_native_abc_match"]==0 for r in details),
         prefix_from_A=sum(r.get("shared_from")=="A" for r in values.values()),
         prefix_shared_with_A=sum("snapshot_seconds" in r for r in values.values()),
         read_seconds=sum(r.get("read_seconds",0.) for r in values.values()),
         snapshot_seconds=sum(r.get("snapshot_seconds",0.) for r in values.values()),
         prefix_seconds=sum(r.get("prefix_seconds",0.) for r in values.values()),
         tree_preparation_seconds=sum(r.get("tree_setup_seconds",0.) for r in values.values()),
         inference_and_tokenization_seconds=sum(r["elapsed"] for r in values.values()), shards=metadata))
    for r in metrics:
        if r["scope"] in ("all","common_a_at_risk"):
            print(r["arm"],r["model"],r["scope"],r["n"],r["c_correct"],r["bc_gain"],r["bc_loss"],r["bc_wrong_switch"])


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cpu",action="store_true")
    parser.add_argument("--partial",action="store_true",help="Label a progress snapshot; never produce final results.")
    main(parser.parse_args())
