"""Validate precommitted A inputs, verify the native KEV runs, then join labels and score."""
import argparse
from collections import Counter, defaultdict
import json
import math
from abcd_a_selector import ROOT,OUT,sha,rows,write,frozen,audit,digest
from abcd_a_panels import ARCHIVE,controls,historical_scores
from kev_pruning_score_20261210 import score_items,write_csv,trace_key
from external_pruning_analysis import ARMS,metadata,enrich,matched_contrasts,summarize_subset

ARMS["binary"]=("binary","topk","random")


def key(r):
    return r["qid"],tuple(r["order"])


def preflight():
    data,seal=frozen(OUT)
    protocol=json.loads((OUT/"protocol.json").read_bytes())
    assert sha(ROOT/"scripts/abcd_a_panels.py")==protocol["panels_script_sha256"]
    kev=protocol["kev"]
    assert sha(ROOT/"scripts/kev_scale_stability_run.py")==kev["native_runner_sha256"]
    for name,value in kev["files"].items():
        assert sha(OUT/name)==value
    questions={q["qid"]:q for q in rows(OUT/"queries.jsonl")}
    assert len(questions)==134
    keys={(i,tuple(v["order"])) for i,q in questions.items() for v in q["views"]}
    cached=historical_scores(keys)
    assert cached=={key(r):r for r in rows(OUT/"archive_scores.jsonl")}
    missing={(q["qid"],tuple(v["order"])) for q in rows(OUT/"missing_queries.jsonl") for v in q["views"]}
    assert set(cached)==keys-missing and missing==keys-set(cached)
    possible=rows(OUT/"possible_panels.jsonl")
    panels={(r["qid"],r["side"],r["arm"]):r for r in possible}
    assert len(panels)==len(possible)==6*len(questions)
    expected=set()
    for q in data:
        i=q["qid"]
        orig=q["eligible"]
        assert questions[i]["group"]==q["group"]
        assert orig==[c["id"] for c in questions[i]["candidates"]]
        expected.add((i,tuple(orig)))
        prior=cached[i,tuple(orig)]
        for side in ("upper","lower"):
            mid=(len(orig)-1)//2
            keep=orig[:mid+1] if side=="upper" else orig[mid+1:]
            alternatives=[keep,*controls(orig,prior["logits"],i,len(keep))]
            for arm,order in zip(ARMS["binary"],alternatives,strict=True):
                p=panels[i,side,arm]
                assert p["original_order"]==orig and p["order"]==order and p["group"]==q["group"]
                assert 2<=len(order)==len(keep)<len(orig) and order==[s for s in orig if s in set(order)]
                expected.add((i,tuple(order)))
    assert expected==keys
    report=dict(protocol_sha256=seal,traces=len(questions),groups=len({q["group"] for q in data}),
                history_messages=sum(len(q["history"]) for q in data),first_round_branches=len(data)*2,
                possible_panels=len(possible),unique_views=len(keys),matched_historical_views=len(cached),
                missing_from_archive=len(missing),remaining_queries=len(rows(OUT/"missing_queries.jsonl")),
                combined_historical_sources=Counter(r["archive"] for r in cached.values()),
                first_round_K=Counter(len(p["order"]) for p in possible if p["arm"]=="binary"),
                both_sides_have_two_or_more=True, labels_used=False)
    write(OUT/"preflight.json",report)
    print(json.dumps(report))
    return protocol,questions,cached,keys,panels


def verify_kev(protocol,questions,cached,keys):
    run=OUT/"kev4"
    done=json.loads((run/"complete.json").read_bytes())
    setup=json.loads((run/"setup.json").read_bytes())
    assert done["questions_sha256"]==setup["questions_sha256"]
    assert done["predictions_sha256"]==sha(run/"predictions.jsonl")
    assert done["timings_sha256"]==sha(run/"timings.jsonl")
    ref=json.loads((ARCHIVE/"kev4/setup.json").read_bytes())["shards"][0]
    assert setup["runner_sha256"]==ref["runner_sha256"]==protocol["kev"]["native_runner_sha256"]
    for shard in setup["shards"]:
        for name in ("model","revision","base_revision","release_files","native_sources",
                     "attention","merged","precision","temperature","head_dtype"):
            assert shard["identity"][name]==ref["identity"][name],name
    files=protocol["kev"]["files"]
    partial=done["questions_sha256"]==files["missing_queries.jsonl"]
    assert partial or done["questions_sha256"]==files["queries.jsonl"]
    source=rows(run/"predictions.jsonl")
    preds={key(r):r for r in source}
    assert len(preds)==len(source)==done["rows"] and set(preds)==(keys-set(cached) if partial else keys)
    timings=rows(run/"timings.jsonl")
    assert len(timings)==done["timings"]>0
    for r in timings:
        assert all(r[name]==preds[key(r)][name] for name in ("input_ids_sha256","logits","prediction"))
    conflicts=[]
    for k in set(cached)&set(preds):
        old,new=cached[k],preds[k]
        assert old["input_ids_sha256"]==new["input_ids_sha256"] and old["tokens"]==new["tokens"]
        if old["logits"]!=new["logits"]:
            conflicts.append(dict(qid=k[0],order=k[1],changed_winner=old["prediction"]!=new["prediction"]))
    merged={**cached,**preds}
    for k,r in merged.items():
        assert r["model"]=="Kev-4B" and r["dataset"]=="Who&When" and r["physical_batch"]==1
        z=r["logits"]
        assert len(z)==len(r["order"]) and all(math.isfinite(x) for x in z)
        assert r["prediction"]==r["order"][z.index(max(z))]
    for i,q in questions.items():
        full=tuple(c["id"] for c in q["candidates"])
        assert cached[i,full]["prediction"]==merged[i,full]["prediction"]
    report=dict(verified=len(merged),timing_replays=len(timings),historical_comparisons=len(set(cached)&set(preds)),
                historical_score_differences=conflicts,mode="supplement" if partial else "full",
                checksums=done,setup_sha256=sha(run/"setup.json"),protocol_sha256=sha(OUT/"protocol.json"))
    write(OUT/"kev_audit.json",report)
    print(json.dumps(report))
    return merged


def cpu_results(questions,cached,partial):
    path=OUT/"kev_cpu"
    seal=sha(path/"protocol.json")
    config=json.loads((path/"protocol.json").read_bytes())
    assert config["parent_protocol"]==sha(OUT/"protocol.json")
    assert config["queries_sha256"]==sha(OUT/"queries.jsonl")
    assert all(sha(ROOT/"scripts"/name)==h for name,h in config["code"].items())
    assert all(r["protocol"]==seal and r["device"]=="cpu" and r["dtype"]=="fp32" for r in rows(path/"runs.jsonl"))
    data=rows(path/"predictions.jsonl")
    if not partial:
        info=json.loads((path/"complete.json").read_bytes())
        assert info==dict(traces=134,protocol=seal,predictions=sha(path/"predictions.jsonl"))
        assert set(questions)=={r["qid"] for r in data} and len(data)==134
    assert len(data)==len(set(r["qid"] for r in data)) and len(data)>0
    assert data[0]["validation"]["max_abs_error"]<0.005
    panels,merged,paths={},{},[]
    differences=[]
    def validate(view,order):
        vals=view["logits"]
        assert view["order"]==order and len(vals)==len(order) and all(math.isfinite(x) for x in vals)
        assert view["choice"]==order[vals.index(max(vals))] and len(view["input_ids_sha256"])==64
    for r in data:
        i=r["qid"]
        q=questions[i]
        full=[c["id"] for c in q["candidates"]]
        assert r["group"]==q["group"] and r["views"]["original"]["order"]==full
        span=full
        for s in r["route"]:
            assert s["span"]==span and len(span)>=2
            validate(s,["upper half","lower half"])
            mid=(len(span)-1)//2
            span=span[:mid+1] if s["choice"]=="upper half" else span[mid+1:]
            assert s["keep"]==span
        assert span==[r["terminal"]]
        branch=r["route"][0]
        side=branch["choice"].split()[0]
        first=branch["keep"]
        assert 2<=len(first)<len(full)
        k=len(first)
        z=r["views"]["original"]["logits"]
        top={full[j] for j in sorted(range(len(full)),key=lambda j:-z[j])[:k]}
        seed=config["random_seed"]
        rand=set(sorted(full,key=lambda s:digest((seed+"|"+i+"|"+s).encode()))[:k])
        orders=dict(original=full,binary=first,topk=[s for s in full if s in top],random=[s for s in full if s in rand])
        assert set(r["views"])==set(orders)
        for arm,order in orders.items():
            view=r["views"][arm]
            validate(view,order)
            ident=i,tuple(order)
            if ident in merged:
                assert merged[ident]["logits"]==view["logits"]
            merged[ident]=dict(view,prediction=view["choice"])
            if ident in cached:
                old=cached[ident]
                assert view["input_ids_sha256"]==old["input_ids_sha256"] and view["tokens"]==old["tokens"]
                if old["prediction"]!=view["choice"]:
                    differences.append(dict(qid=i,arm=arm,old=old["prediction"],new=view["choice"]))
            if arm!="original":
                assert len(order)==k
                panels[i,side,arm]=dict(dataset="Who&When",qid=i,group=q["group"],model="Kev-4B",
                                       side=side,arm=arm,original_order=full,order=order)
        paths.append(dict(qid=i,first=first,terminal=span,path=[dict(chosen=s["choice"],parser="argmax",
                                       order=s["span"],keep=s["keep"]) for s in r["route"]]))
    check=dict(cpu_protocol=seal,verified_traces=len(data),unique_views=len(merged),
               first_choices=Counter(r["route"][0]["choice"] for r in data),
               first_size=Counter(len(r["route"][0]["keep"]) for r in data),
               round_count=Counter(len(r["route"]) for r in data),total_decisions=sum(len(r["route"]) for r in data),
               shared_from_D=sum(r["shared_from_D"] for r in data),first_validation=data[0]["validation"],
               common_archived_inputs=len(set(merged)&set(cached)),full_top1_changes=sum(x["arm"]=="original" for x in differences),
               archive_comparison=differences,raw_sha256=sha(path/"predictions.jsonl"))
    print(json.dumps(check))
    if not partial:
        write(path/"paths.jsonl",paths)
        write(path/"audit.json",check)
        analyze(panels,merged,paths,path)


def analyze(panels,merged,paths=None,folder=OUT):
    # Load labels only after both the selector and native runs have complete, verified manifests.
    if paths is None:
        paths=audit(OUT)
    sample,traces,labels=metadata()
    assert all(len(x)==1 for x in labels.values())
    panel_index=defaultdict(dict)
    published=[]
    for r in paths:
        i=r["qid"]
        side=r["path"][0]["chosen"].split()[0]
        assert r["first"]==panels[i,side,"binary"]["order"]
        for arm in ARMS["binary"]:
            p=panels[i,side,arm]
            assert sample[i]["candidate_ids"]==p["original_order"] and sample[i]["group_id"]==p["group"]
            panel_index[trace_key(p)][arm]=p
            published.append(p)
    write(folder/"panels.jsonl",published)
    pred={("Who&When",i,"Kev-4B",order):r["logits"] for (i,order),r in merged.items()}
    gold={("Who&When",i):sids for i,sids in labels.items()}
    paired=score_items(panel_index,pred,gold,arm_names=ARMS["binary"],topk_arms=("topk",))
    grouped={arm:[] for arm in ARMS["binary"]}
    for item in paired:
        i=item["qid"]
        full,order=tuple(json.loads(item["original_order"])),tuple(json.loads(item["order"]))
        z=merged[i,full]["logits"]
        assert item["a"]==merged[i,full]["prediction"] and item["c"]==merged[i,order]["prediction"]
        assert item["b"]==min(order,key=lambda s:-z[full.index(s)])
        grouped[item["arm"]].append(enrich(item,traces[i]))
    summary=[summarize_subset(group,"all") for group in grouped.values()]
    baseline=summary[0]["a_correct"]
    assert all(s["traces"]==134 and s["a_correct"]==baseline and s["singleton"]==0 for s in summary)
    assert folder!=OUT or baseline==26
    contrasts=matched_contrasts("binary",grouped)
    binary={r["qid"]:r for r in grouped["binary"]}
    terminal=[]
    for r in paths:
        i=r["qid"]
        step=r["terminal"][0]
        assert step in r["first"]
        row=binary[i]
        terminal.append(dict(qid=i,group=row["group"],gold=labels[i][0],first_retain=row["gold_retained"],
                             full=row["a"],first_kev=row["c"],terminal=step,terminal_hit=step in labels[i],
                             depth=len(r["path"]),parser_fallback=any(s["parser"]=="fallback_upper" for s in r["path"])))
    end=dict(traces=len(terminal),correct=sum(t["terminal_hit"] for t in terminal),
             from_full_gain=sum(t["full"]!=t["gold"] and t["terminal_hit"] for t in terminal),
             from_full_harm=sum(t["full"]==t["gold"] and not t["terminal_hit"] for t in terminal),
             same_as_first_kev=sum(t["first_kev"]==t["terminal"] for t in terminal),
             from_first_kev_gain=sum(t["first_kev"]!=t["gold"] and t["terminal_hit"] for t in terminal),
             from_first_kev_harm=sum(t["first_kev"]==t["gold"] and not t["terminal_hit"] for t in terminal))
    assert end["correct"]==baseline+end["from_full_gain"]-end["from_full_harm"]
    assert end["correct"]==summary[0]["c_correct"]+end["from_first_kev_gain"]-end["from_first_kev_harm"]
    out=folder/"analysis"
    out.mkdir(exist_ok=True)
    for f,records in (("paired",paired),("summary",summary),("matched",contrasts),("terminal",terminal)):
        write_csv(out/(f+".csv"),records)
    write(out/"terminal_summary.json",end)
    write(out/"verification.json",dict(protocol_sha256=sha(folder/"protocol.json"),paths_sha256=sha(folder/"paths.jsonl"),
         kev_sha256=sha(folder/("kev_audit.json" if folder==OUT else "audit.json")),panels_sha256=sha(folder/"panels.jsonl"),
         paired_sha256=sha(out/"paired.csv"),summary_sha256=sha(out/"summary.csv"),terminal_sha256=sha(out/"terminal.csv"),
         top1_harms_with_gold=[r["qid"] for r in binary.values() if r["a_correct"] and r["gold_retained"] and not r["c_correct"]]))
    print(json.dumps([summary,contrasts,end]))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=["preflight","kev","all","cpu","cpu-check"])
    args=parser.parse_args()
    protocol,questions,cached,keys,panels=preflight()
    if args.action.startswith("cpu"):
        cpu_results(questions,cached,args.action=="cpu-check")
    elif args.action!="preflight":
        scores=verify_kev(protocol,questions,cached,keys)
        if args.action=="all":
            analyze(panels,scores)
