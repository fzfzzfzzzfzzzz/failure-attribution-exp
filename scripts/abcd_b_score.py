"""Paired B census. Separate archival subset, exact native CUDA, and CPU sensitivity panels."""
import argparse
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path

import numpy as np

from abcd_b_prepare import OUT, SCALE, CACHES, PINNED, check, menus, native, order, validate, ww


SEED = 20261213
REPS = 10000


def write_csv(name, rows):
    with (OUT / name).open("w", encoding="utf8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def read(name):
    return native.records(OUT / name)


def indexed(rows):
    index = {native.rkey(r): r for r in rows}
    check(len(index) == len(rows), "Duplicate input")
    return index


def partial_cpu_audit(rows, cache):
    """Keep the stopped CPU diagnostic separate from every primary estimate."""
    partial = indexed(read("cpu_partial.jsonl"))
    check(set(partial) <= set(rows), "Unexpected CPU menu")
    comparison = []
    for k, r in partial.items():
        ref = rows[k]
        check(r["device"] == "cpu" and r["variant"] == "prefix" and
              r["input_ids_sha256"] == ref["input_ids_sha256"], "CPU input mismatch")
        comparison.append(dict(qid=r["qid"],order=" ".join(r["order"]),cached=int(k in cache),
                               cuda=ref["prediction"],cpu=r["prediction"],
                               agree=int(r["prediction"]==ref["prediction"]),
                               max_abs_logit=max(abs(x-y) for x,y in zip(r["logits"],ref["logits"],strict=True))))
    write_csv("cpu_partial_compare.csv",comparison)
    native.write_json(OUT / "cpu_partial_audit.json",dict(
        scope="unfinished independent CPU timing run only; no CPU logits in CUDA statistics",
        note="physical_batch on CPU denotes the requested cap; native _rows_hidden may split it further",
        n=len(comparison), n_qids=len({r["qid"] for r in comparison}),
        correct_replay=sum(r["agree"] for r in comparison),
        max_abs_logit=max(r["max_abs_logit"] for r in comparison),
        cpu_sha256=native.sha(OUT / "cpu_partial.jsonl"),
        runner_sha256=native.sha(Path(__file__).with_name("abcd_b_cpu.py"))))


def get_data(mode):
    meta = json.loads((OUT / "manifest.json").read_bytes())
    for path, sha in meta["hashes"].items():
        check(native.sha(OUT / path) == sha, "Changed panel manifest")
    for fn, digest in PINNED.items():
        check(native.sha(SCALE / fn) == digest, "Changed scale source")
    panel = read("panel.jsonl")
    cache = indexed(read("cache.jsonl"))
    enc = indexed(read("encoded.jsonl"))
    check(len(cache) == 416 and len(enc) == 1062, "Panel counts changed")
    for key, r in cache.items():
        validate(r)
        check(enc[key]["arm"] == "cached" and enc[key]["input_ids_sha256"] == r["input_ids_sha256"],
              "Cache not aligned")
    details = dict(mode=mode, hashes={"manifest": native.sha(OUT / "manifest.json"),
                                    "encoded": native.sha(OUT / "encoded.jsonl")})
    if mode == "archived":
        rows = cache
    elif mode == "cuda":
        complete = json.loads((OUT / "complete.json").read_bytes())
        setup = json.loads((OUT / "setup.json").read_bytes())
        check(complete["new_sha256"] == native.sha(OUT / "new.jsonl") and
              complete["setup_sha256"] == native.sha(OUT / "setup.json") and
              complete["smoke_sha256"] == native.sha(OUT / "smoke.jsonl") == meta["smoke_sha256"] and
              setup["inputs_sha256"] == details["hashes"]["encoded"] and
              complete["plan_sha256"] == setup["plan_sha256"] == meta["hashes"]["plan.jsonl"] and
              setup["runner_sha256"] == meta["runner_sha256"] and
              setup["worker_sha256"] == native.sha(Path(__file__).with_name("abcd_b_run.py")),
              "Incomplete native run")
        check(all(setup["identity"][k] == v for k, v in meta["identity"].items()), "Changed identity")
        new = indexed(read("new.jsonl"))
        check(set(new) == set(enc)-set(cache) and len(new)==646, "Not an exact supplement")
        for r in new.values():
            validate(r)
        rows = cache | new
        details["hashes"]["new"] = native.sha(OUT / "new.jsonl")
        if (OUT / "cpu_partial.jsonl").is_file():
            partial_cpu_audit(rows,cache)
    elif mode == "cpu":
        cpu = indexed(read("cpu_census.jsonl"))
        originals = indexed(ww(SCALE / "kev4/predictions.jsonl"))
        labels = {r["qid"]: r["gold"] for r in ww(SCALE / "labels.jsonl")}
        q0 = [(*native.qkey(q),order(q)) for q in ww(SCALE / "questions.jsonl")]
        check(set(cpu) == set(enc) | set(q0), "CPU census is incomplete")
        check(all(r["fast"] and r["device"]=="cpu" and r["variant"]=="prefix" and
                  r["physical_batch"]==8 and r["model"]=="Kev-4B" and
                  r["prediction"]==r["order"][r["logits"].index(max(r["logits"]))] for r in cpu.values()),
              "Mixed CPU methods")
        rows = {k: cpu[k] for k in enc}
        compare = []
        for k in sorted(set(q0) | set(cache)):
            a, b = cache.get(k) or originals[k], cpu[k]
            check(a["input_ids_sha256"] == b["input_ids_sha256"], "CPU ID drift")
            compare.append(dict(qid=a["qid"], order=" ".join(a["order"]), original=int(k in q0),
                                gpu=a["prediction"], cpu=b["prediction"], gold=" ".join(labels[a["qid"]]),
                                gpu_correct=int(a["prediction"] in labels[a["qid"]]),
                                cpu_correct=int(b["prediction"] in labels[a["qid"]]),
                                agree=int(a["prediction"] == b["prediction"]),
                                abs_max=max(abs(x-y) for x,y in zip(a["logits"],b["logits"],strict=True))))
        write_csv("cpu_compare.csv",compare)
        details["cpu_replay"] = {}
        for name, sub in [("all_originals", [r for r in compare if r["original"]]),
                          ("frozen_panel_originals", [r for r in compare if r["original"] and r["gpu_correct"]]),
                          ("edited_cache", [r for r in compare if not r["original"]])]:
            details["cpu_replay"][name] = dict(n=len(sub), agree=sum(r["agree"] for r in sub),
                gpu_hits=sum(r["gpu_correct"] for r in sub), cpu_hits=sum(r["cpu_correct"] for r in sub),
                lost=[r["qid"] for r in sub if r["gpu_correct"] and not r["cpu_correct"]],
                gained=[r["qid"] for r in sub if r["cpu_correct"] and not r["gpu_correct"]],
                max_abs_logit=max(r["abs_max"] for r in sub))
        details["hashes"]["cpu_census"] = native.sha(OUT / "cpu_census.jsonl")
    for k, r in rows.items():
        check(r["input_ids_sha256"] == enc[k]["input_ids_sha256"] and r["tokens"] == enc[k]["tokens"],
              "Encoded tokens changed")
    details["top_score_ties"] = sum(r["logits"].count(max(r["logits"]))>1 for r in rows.values())
    details["smallest_gap"] = min(sorted(r["logits"])[-1]-sorted(r["logits"])[-2] for r in rows.values())
    return panel, cache, rows, details


def paired(panel, cache, rows, mode):
    pairs, traces, singles = [], [], []
    for q in panel:
        qid, group, gold, seq = q["qid"], q["group"], q["gold"][0], q["order"]
        qm = {drop: ("Who&When",qid,kept) for drop,kept in menus(seq, {gold})}
        base = rows[qm[()]]["prediction"]
        single = {d[0]: rows[k]["prediction"] for d,k in qm.items() if len(d)==1}
        stable = all(x==gold for x in single.values())
        common = dict(qid=qid,group=group,gold=gold,base=base,base_hit=int(base==gold),
                      n_options=len(seq),all_single_hit=int(stable))
        singles.extend([dict(**common,drop=d,winner=w,harm=int(w!=gold)) for d,w in single.items()])
        trace = []
        for drop,k in qm.items():
            if len(drop)!=2 or k not in rows:
                continue
            a,b = drop
            sa,sb,ab = single[a],single[b],rows[k]["prediction"]
            hits = int(sa==gold)+int(sb==gold)
            e2 = int(ab!=gold)
            e1 = (2-hits)/2
            removes_winner = int(sa==b or sb==a)
            source = cache[k]["source"] if k in cache else "new"
            row = dict(**common,drop_a=a,drop_b=b,only_a=sa,only_b=sb,both=ab,
                       source=source if mode!="cpu" else "cpu",scale_pair=int(source==CACHES[0]),
                       single_hits=hits,single_loss_avg=e1,double_loss=e2,delta_loss=e2-e1,
                       two_hits_to_loss=int(hits==2 and e2),one_hit_to_hit=int(hits==1 and not e2),
                       no_hit_to_hit=int(hits==0 and not e2),any_loss_to_hit=int(hits<2 and not e2),
                       removed_single_winner=removes_winner,
                       both_keep_single_winners=int(not removes_winner))
            trace.append(row)
            pairs.append(row)
        count = Counter((r["single_hits"],r["double_loss"]) for r in trace)
        if mode != "archived":
            # Each eligible single deletion occurs in exactly m-1 pairs.
            exposures = Counter(r[k] for r in trace for k in ("drop_a","drop_b"))
            check(exposures == Counter({d:len(single)-1 for d in single}), "Unbalanced pair census")
            check(sum(2*r["single_loss_avg"] for r in trace)==
                  (len(single)-1)*sum(x!=gold for x in single.values()), "Within-trace pairing error")
        traces.append(dict(**common,singles=len(single),single_harms=sum(x!=gold for x in single.values()),
                           planned_pairs=len(single)*(len(single)-1)//2,pairs=len(trace),
                           both_ok=count[2,0]+count[2,1],both_ok_then_harm=count[2,1],
                           mixed=count[1,0]+count[1,1],mixed_then_ok=count[1,0],
                           neither_ok=count[0,0]+count[0,1],neither_ok_then_ok=count[0,0],
                           double_harms=sum(r["double_loss"] for r in trace),
                           mean_delta_loss=sum(r["delta_loss"] for r in trace)/len(trace)))
    check(len(singles)==206 and len(pairs)==(184 if mode=="archived" else 830), "Coverage mismatch")
    if mode != "cpu":
        check(sum(r["harm"] for r in singles)==34 and sum(r["all_single_hit"] for r in traces)==18,
              "Unexpected single outcomes")
        ring = [r for r in pairs if r["scale_pair"]]
        check((len(ring), sum(r["single_hits"]==2 for r in ring), sum(r["two_hits_to_loss"] for r in ring),
               sum(r["double_loss"] for r in ring))==(180,131,0,40), "Scale archive did not reproduce")
    if mode=="cuda":
        check(Counter(r["single_hits"] for r in pairs)=={2:552,1:203,0:75}, "Conditional counts drifted")
        check(sum(r["all_single_hit"] for r in pairs)==416, "All-single-stable count changed")
    return pairs, traces, singles


def summarize(rows, label, cohorts):
    """Bootstrap whole source tasks, preserving all trajectories and orders of a selected task."""
    metrics = []
    for name, eligible, value in cohorts:
        subset = [r for r in rows if eligible(r)]
        if not subset:
            continue
        groups = defaultdict(list)
        tasks = {}
        for r in subset:
            groups[r["qid"]].append(float(value(r)))
            tasks[r["qid"]]=r["group"]
        names = sorted(set(tasks.values()))
        n = len(names)
        rng = np.random.default_rng(SEED)
        mult = rng.multinomial(n, np.ones(n)/n, size=REPS)
        for unit in ["item", "trace"]:
            sums, den = np.zeros(n), np.zeros(n)
            for qid, vs in groups.items():
                i = names.index(tasks[qid])
                sums[i] += sum(vs) if unit=="item" else np.mean(vs)
                den[i] += len(vs) if unit=="item" else 1
            estimates = (mult @ sums) / (mult @ den)
            lo,hi = np.quantile(estimates,[.025,.975])
            loo = (sums.sum()-sums)/(den.sum()-den) if n > 1 else []
            metrics.append(dict(panel=label,metric=name,unit=unit,n_items=len(subset),n_traces=len(groups),
                                n_groups=n,positive_traces=sum(any(x>0 for x in vs) for vs in groups.values()),
                                numerator=float(sums.sum()),denominator=int(den.sum()),estimate=float(sums.sum()/den.sum()),
                                lo=float(lo),hi=float(hi),constant=int(np.allclose(estimates,estimates[0])),
                                drop_one_task_min=min(loo,default=None),drop_one_task_max=max(loo,default=None)))
    return metrics


def metrics(pairs, singles, panel):
    all_ = lambda r: True
    cols = [
        ("double_loss",all_,lambda r:r["double_loss"]),
        ("matched_single_loss",all_,lambda r:r["single_loss_avg"]),
        ("delta_loss",all_,lambda r:r["delta_loss"]),
        ("both_ok_then_harm_unconditional",all_,lambda r:r["two_hits_to_loss"]),
        ("both_ok_then_harm",lambda r:r["single_hits"]==2,lambda r:r["double_loss"]),
        ("mixed_then_ok",lambda r:r["single_hits"]==1,lambda r:1-r["double_loss"]),
        ("both_wrong_then_ok",lambda r:r["single_hits"]==0,lambda r:1-r["double_loss"]),
        ("both_wrong_then_ok_winners_retained",
         lambda r:r["single_hits"]==0 and not r["removed_single_winner"],lambda r:1-r["double_loss"]),
        ("any_wrong_then_ok",lambda r:r["single_hits"]<2,lambda r:1-r["double_loss"]),
        ("any_wrong_then_ok_winners_retained",
         lambda r:r["single_hits"]<2 and not r["removed_single_winner"],lambda r:1-r["double_loss"]),
        ("all_singles_stable_double_loss",lambda r:r["all_single_hit"],lambda r:r["double_loss"]),
        ("some_single_failed_double_loss",lambda r:not r["all_single_hit"],lambda r:r["double_loss"]),
        ("some_single_failed_both_ok_then_harm",
         lambda r:not r["all_single_hit"] and r["single_hits"]==2,lambda r:r["double_loss"]),
    ]
    return (summarize(singles,panel,[("single_loss",all_,lambda r:r["harm"])])+
            summarize(pairs,panel,cols))


def score(mode):
    panel, cache, rows, detail = get_data(mode)
    pairs, traces, singles = paired(panel, cache, rows, mode)
    write_csv(mode+"_pairs.csv",pairs)
    write_csv(mode+"_traces.csv",traces)
    write_csv(mode+"_singles.csv",singles)
    report = metrics(pairs,singles,"frozen26")
    if mode == "cpu" and not all(r["base_hit"] for r in traces):
        report.extend(metrics([r for r in pairs if r["base_hit"]],[r for r in singles if r["base_hit"]],
                              "frozen26_also_correct_cpu"))
    write_csv(mode+"_summary.csv",report)
    detail.update(menus=len(rows),panel=len(panel),groups=len({q["group"] for q in panel}),
                  seed=SEED,bootstrap=REPS,unit="task group",pairs=len(pairs),single_menus=len(singles))
    native.write_json(OUT / (mode+"_audit.json"), detail)
    print(mode, "observed", len(pairs), "of 830 pairs")
    for r in report:
        if r["unit"]=="item":
            print(r["panel"], r["metric"], f'{r["numerator"]:g}/{r["denominator"]}',
                  f'{r["estimate"]:.4%}',r["positive_traces"],"of",r["n_traces"],"traces")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=["archived", "cuda", "cpu"])
    score(p.parse_args().mode)
