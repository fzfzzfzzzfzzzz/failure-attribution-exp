"""Physically measure a native five-option reference and all ordered opponent pairs on fresh CSQA."""
import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import subprocess

from kev4b_duel_replication_collect import ROOT, LETTERS, REFERENCE, SEED, schedule
from kev4b_invariance_pull import fetch_files
from kev4b_signal_collect import digest, lines, reject_labels
from kev4b_signal_design import dump, frozen, read, rowkey
from kev4b_three_design import probe, sha


OUT = ROOT/"results/kev4b_csqa_duels_20261202"
REMOTE = "~/failure-attribution-p2-20261104/results/kev4b_csqa_duels_20261202"
PARTS = ("dev","train")
HOST = "lab158"


def ssh(cmd):
    return subprocess.run(["ssh","-o","BatchMode=yes","-o","ConnectTimeout=10",HOST,cmd],capture_output=True,check=True).stdout


def inventory():
    fields="index,uuid,name,compute_mode,memory.used,utilization.gpu"
    rows=ssh("nvidia-smi --query-gpu="+fields+" --format=csv,noheader,nounits").decode().splitlines()
    pids=ssh("nvidia-smi --query-compute-apps=gpu_uuid,pid,used_gpu_memory --format=csv,noheader,nounits").decode().splitlines()
    data={"alias":HOST,"observed_utc":datetime.now(timezone.utc).isoformat(),"gpu_rows":rows,"compute_pids":pids}
    OUT.mkdir(exist_ok=True,parents=True)
    frozen(OUT/"initial_gpu_inventory.json",dump([data]))
    print(data)


def prepare(part):
    stage=OUT/part
    stage.mkdir(parents=True,exist_ok=True)
    source=OUT/f"{part}_inputs.jsonl"
    qs=read(source)
    assert qs and len({rowkey(q) for q in qs})==len(qs)
    manifests=[]
    for q in qs:
        reject_labels(q)
        assert q["dataset"]=="CommonsenseQA"
        assert [v["id"] for v in q["candidates"]]==LETTERS
        a,b=schedule(q)
        manifests.append({"dataset":q["dataset"],"qid":q["qid"],"probes":[probe(LETTERS),*a,*b]})
    frozen(stage/"inputs.jsonl",source.read_bytes())
    frozen(stage/"probe_manifest.jsonl",dump(manifests))
    plan={"part":part,"n":len(qs),"queries":21*len(qs),"seed":SEED,"code_sha256":sha(Path(__file__)),
          "schedule_code_sha256":sha(Path(schedule.__code__.co_filename)),"inputs_sha256":sha(source),
          "manifest_sha256":sha(stage/"probe_manifest.jsonl"),
          "method":"Physically score original ordered five, then both orientations of the original hash cycle's five edges and both orientations of its complementary cycle. Semantic labels and answer texts are unchanged. No inference cache."}
    frozen(stage/"collection_plan.json",dump([plan]))
    print(part,len(qs),plan["queries"],"native requests",flush=True)


def bundle(part):
    stage=OUT/part
    plan=json.loads((stage/"collection_plan.json").read_bytes())
    assert plan["code_sha256"]==sha(Path(__file__)) and plan["schedule_code_sha256"]==sha(Path(schedule.__code__.co_filename))
    fetch_files(part,OUT,REMOTE)
    complete=json.loads((stage/"complete.json").read_bytes())
    assert complete["responses_sha256"]==sha(stage/"responses.jsonl") and complete["menus"]==plan["queries"]
    assert plan["manifest_sha256"]==sha(stage/"probe_manifest.jsonl") and plan["inputs_sha256"]==sha(stage/"inputs.jsonl")
    requests=lines(stage/"responses.jsonl")
    encodings=lines(stage/"expected_encodings.jsonl")
    qs=read(stage/"inputs.jsonl")
    out=[]
    count,forwards,tokens,seconds=0,0,0,0.
    sizes,workers=Counter(),Counter()
    all_hashes=set()
    for q in qs:
        a,b=schedule(q)
        dst={k:q[k] for k in ("dataset","qid","group","source_split","split")}
        dst["pool"]=LETTERS
        bound=set()
        for key,group in (("original",[probe(LETTERS)]),("pairs_a",a),("pairs_b",b)):
            views=[]
            for p in group:
                m,e=next(requests),next(encodings)
                assert rowkey(q)==rowkey(m)==rowkey(e) and p["probe_id"]==m["probe_id"]==e["probe_id"]
                assert m["order"]==m["display"]==m["returned_keys"]==p["order"]==p["display"]
                assert m["status"]=="ok" and m["run_id"]==complete["run_id"] and m["forwards"]==2
                assert m["tokens"]==e["tokens"] and m["input_ids_sha256"]==e["input_ids_sha256"]
                assert m["evidence_sha256"]==hashlib.sha256(q["evidence"].encode()).hexdigest()
                assert len(m["logits"])==len(m["order"])
                bound.add(m["input_ids_sha256"])
                views.append({k:m[k] for k in ("order","display","logits","input_ids_sha256","tokens","forwards","processed_tokens","seconds")})
                count+=1;forwards+=m["forwards"];tokens+=m["processed_tokens"];seconds+=m["seconds"]
                sizes[len(m["order"])]+=1;workers[m["worker"]]+=1
            dst[key]=views[0] if key=="original" else views
        assert len(bound)==21
        all_hashes.update(bound)
        out.append(dst)
    assert all(next(it,None) is None for it in (requests,encodings))
    assert count==plan["queries"]==21*len(out) and sizes=={2:20*len(out),5:len(out)} and forwards==2*count
    dest=OUT/f"{part}_bundles.jsonl"
    frozen(dest,dump(out))
    audit={"questions":len(out),"menus":count,"menu_sizes":dict(sizes),"forwards":forwards,"processed_tokens":tokens,
           "synchronized_model_seconds":seconds,"physical_requests":count,"reused_requests":0,"distinct_input_encodings":len(all_hashes),
           "workers":dict(workers),"input_sha256":plan["inputs_sha256"],"schedule_sha256":plan["manifest_sha256"],
           "expected_encodings_sha256":sha(stage/"expected_encodings.jsonl"),"native_responses_sha256":complete["responses_sha256"],
           "bundles_sha256":sha(dest)}
    frozen(stage/"bundle_audit.json",dump([audit]))
    print(part,audit,flush=True)


def summarize():
    canonical=json.loads((REFERENCE/"new/model.json").read_bytes())
    records,groups,token_sets,rels={},{},{},{}
    for part in PARTS:
        s=OUT/part
        assert json.loads((s/"model.json").read_bytes())==canonical
        identity=json.loads((s/"identity.json").read_bytes())
        reference_identity=json.loads((REFERENCE/"new/identity.json").read_bytes())
        for field in ("model","dtype","label_mode","collector_sha256","shared_collector_sha256","adapter_sha256"):
            assert identity[field]==reference_identity[field]
        assert digest(identity)==json.loads((s/"complete.json").read_bytes())["run_id"]
        info=json.loads((s/"bundle_audit.json").read_bytes())
        ds=[json.loads(f.read_bytes()) for f in s.glob("dispatch_*.json")]
        assert ds and all(g["memory_used_mib"]<=700 and g["utilization_percent"]<=5 for d in ds for g in d["preflight"].values())
        raw=ssh(f"cat {REMOTE}/{part}_gpu_release.json")
        frozen(OUT/f"{part}_gpu_release.json",raw)
        release=json.loads(raw)
        assert release["all_staged_model_workers_finished"]
        info["dispatch"]=ds
        records[part]=info
        rels[part]=release
        groups[part]={rowkey(q) for q in lines(s/"inputs.jsonl")}
        token_sets[part]={q["input_ids_sha256"] for q in lines(s/"expected_encodings.jsonl")}
    assert groups["dev"].isdisjoint(groups["train"])
    prior=set()
    for archive in sorted((ROOT/"results").glob("*/*/expected_encodings.jsonl")):
        if OUT in archive.parents:
            continue
        for r in lines(archive):
            if r["dataset"]=="CommonsenseQA":
                prior.add(r["input_ids_sha256"])
    all_enc=token_sets["dev"]|token_sets["train"]
    totals={k:sum(r[k] for r in records.values()) for k in ("questions","menus","forwards","processed_tokens",
             "synchronized_model_seconds","physical_requests","reused_requests")}
    totals.update(unique_tokenizations=len(all_enc),cross_split_token_overlap=len(token_sets["dev"]&token_sets["train"]),
                  prior_archived_token_overlap=len(all_enc&prior))
    frozen(OUT/"collection_audit.json",(json.dumps({"model":canonical,"total":totals,"stages":records,"release":rels},indent=2)+"\n").encode())
    print(totals,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=("inventory","prepare","pull","summary"))
    p.add_argument("part",nargs="?",choices=PARTS)
    a=p.parse_args()
    if a.action=="inventory":inventory()
    elif a.action=="summary":summarize()
    else:{"prepare":prepare,"pull":bundle}[a.action](a.part)
