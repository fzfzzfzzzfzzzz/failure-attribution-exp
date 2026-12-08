"""Independent new-item replication of the frozen six formulations and three factual aids."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess

import kev4b_invariance_design as original
from kev4b_invariance_pull import fetch_files
from kev4b_signal_collect import reject_labels
from kev4b_signal_design import dump, frozen, read, rowkey
from kev4b_three_design import sha


OUT = original.OUT.parent/"kev4b_invariance_replication_20261202"
REMOTE = "~/failure-attribution-p2-20261104/results/kev4b_invariance_replication_20261202"
SIX = ("original","word1","word2","word3","format1","format2")
EXTRAS = ("table","relation","inverse")


def requests(part):
    old_plan=json.loads((original.OUT/"probe_plan.json").read_bytes())
    assert old_plan["script_sha256"] == sha(Path(original.__file__))
    inputs=read(OUT/f"{part}_inputs.jsonl")
    assert len(inputs)==len({rowkey(q) for q in inputs})
    extras={}
    if part=="matched":
        aug=read(OUT/"matched_annotations.jsonl")
        extras={rowkey(q):q for q in aug}
        assert len(extras)==len(aug)==len(inputs) and extras.keys()=={rowkey(q) for q in inputs}
    for q in inputs:
        reject_labels(q)
        versions=original.variants(q)
        variants={k:versions[k] for k in SIX}
        if part=="matched":
            a=extras[rowkey(q)]
            reject_labels(a)
            assert set(a) == {"dataset","qid",*EXTRAS}
            variants.update({k:(q["evidence"]+"\n\n"+a[k],q["instruction"]) for k in EXTRAS})
        for arm,(stem,instruction) in variants.items():
            req={"dataset":q["dataset"],"qid":original.expanded_id(q["qid"],arm),"evidence":stem,
                 "instruction":instruction,"question_id":q["question_id"],"candidates":q["candidates"]}
            yield q,arm,req


def prepare(part):
    stage=OUT/part
    stage.mkdir(parents=True,exist_ok=True)
    ins,plans=[],[]
    for _,arm,r in requests(part):
        ins.append(r)
        plans.append({"dataset":r["dataset"],"qid":r["qid"],"probes":[
                      {"probe_id":arm,"order":original.LETTERS,"display":original.LETTERS}]})
    frozen(stage/"inputs.jsonl",dump(ins))
    frozen(stage/"probe_manifest.jsonl",dump(plans))
    info={"part":part,"views":SIX,"extra_views":EXTRAS if part=="matched" else [],
          "priors_sha256":sha(original.OUT/"probe_plan.json"),"script_sha256":sha(Path(__file__)),
          "inputs_sha256":sha(OUT/f"{part}_inputs.jsonl"),"requests_sha256":sha(stage/"inputs.jsonl"),
          "manifest_sha256":sha(stage/"probe_manifest.jsonl")}
    if part=="matched":
        info["matched_annotations_sha256"]=sha(OUT/"matched_annotations.jsonl")
    frozen(stage/"plan.json",dump([info]))
    print(part,len(ins),"sealed native requests",flush=True)


def pull(part):
    stage=OUT/part
    plan=json.loads((stage/"plan.json").read_bytes())
    assert plan["script_sha256"]==sha(Path(__file__))
    fetch_files(part,OUT,REMOTE)
    complete=json.loads((stage/"complete.json").read_bytes())
    assert complete["responses_sha256"]==sha(stage/"responses.jsonl") and plan["requests_sha256"]==sha(stage/"inputs.jsonl")
    out={}
    token_count,forward_count,seconds=0,0,0.
    for (q,arm,request),frozen_request,m,enc in zip(requests(part),read(stage/"inputs.jsonl"),
                                    read(stage/"responses.jsonl"),read(stage/"expected_encodings.jsonl"),strict=True):
        assert request==frozen_request and rowkey(m)==rowkey(request)==rowkey(enc)
        assert arm==m["probe_id"]==enc["probe_id"] and m["run_id"]==complete["run_id"]
        assert m["order"]==m["display"]==m["returned_keys"]==original.LETTERS and m["status"]=="ok" and m["forwards"]==2
        assert m["input_ids_sha256"]==enc["input_ids_sha256"] and m["tokens"]==enc["tokens"]
        assert m["evidence_sha256"]==hashlib.sha256(request["evidence"].encode()).hexdigest()
        if rowkey(q) not in out:
            item={k:q[k] for k in ("dataset","qid","group","split","source_split")} | {"pool":original.LETTERS,"views":{}}
            if part=="matched":
                item["extra_views"]={}
            out[rowkey(q)]=item
        field="views" if arm in SIX else "extra_views"
        out[rowkey(q)][field][arm]={k:m[k] for k in
                       ("order","logits","tokens","input_ids_sha256","forwards","processed_tokens","seconds")}
        token_count+=m["processed_tokens"]
        forward_count+=m["forwards"]
        seconds+=m["seconds"]
    n_views=len(SIX)+(len(EXTRAS) if part=="matched" else 0)
    assert len(out)*n_views == complete["menus"]
    for q in out.values():
        assert list(q["views"])==list(SIX) and (part!="matched" or list(q["extra_views"])==list(EXTRAS))
        views=q["views"]|q.get("extra_views",{})
        assert len({v["input_ids_sha256"] for v in views.values()})==n_views
    dest=OUT/f"{part}_bundles.jsonl"
    frozen(dest,dump(out.values()))
    audit={"questions":len(out),"views_per_question":n_views,"menus":complete["menus"],"forwards":forward_count,
           "processed_tokens":token_count,"synchronized_model_seconds":seconds,"responses_sha256":sha(stage/"responses.jsonl"),
           "encodings_sha256":sha(stage/"expected_encodings.jsonl"),"bundles_sha256":sha(dest)}
    frozen(stage/"bundle_audit.json",dump([audit]))
    print(audit,flush=True)


def summarize():
    stages, releases={},{}
    canonical=json.loads((original.OUT.parent/"kev4b_probability_20261202/new/model.json").read_bytes())
    for part in ("natural","matched"):
        d=OUT/part
        assert json.loads((d/"model.json").read_bytes())==canonical
        stages[part]=json.loads((d/"bundle_audit.json").read_bytes())
        ds=[json.loads(f.read_bytes()) for f in d.glob("dispatch_*.json")]
        assert ds and all(g["memory_used_mib"]<=700 and g["utilization_percent"]<=5 for v in ds for g in v["preflight"].values())
        stages[part]["preflights"]=ds
        raw=subprocess.run(["ssh","-o","BatchMode=yes","lab158",f"cat {REMOTE}/{part}_gpu_release.json"],
                           capture_output=True,check=True).stdout
        frozen(OUT/f"{part}_gpu_release.json",raw)
        rel=json.loads(raw)
        assert rel["all_staged_model_workers_finished"]
        releases[part]=rel
    totals={k:sum(s[k] for s in stages.values()) for k in ("questions","menus","forwards","processed_tokens","synchronized_model_seconds")}
    result={"model":canonical,"total":totals,"stages":stages,"release_observations":releases}
    frozen(OUT/"collection_audit.json",(json.dumps(result,indent=2)+"\n").encode())
    print(totals)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=("prepare","pull","summary"))
    p.add_argument("part",nargs="?",choices=("natural","matched"))
    a=p.parse_args()
    if a.action=="summary":
        summarize()
    else:
        {"prepare":prepare,"pull":pull}[a.action](a.part)
