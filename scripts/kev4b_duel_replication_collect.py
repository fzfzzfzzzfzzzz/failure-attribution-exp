"""Collect all 20 ordered two-option menus per fresh question, split by the original hashed cycle."""
import argparse
from collections import Counter
import hashlib
import itertools
import json
from pathlib import Path
import subprocess

from kev4b_invariance_design import LETTERS
from kev4b_invariance_pull import fetch_files
from kev4b_probability_design import SEED
from kev4b_signal_collect import reject_labels
from kev4b_signal_design import dump, frozen, read, rowkey, signature
from kev4b_three_design import probe, sha


ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/"results/kev4b_duel_replication_20261202"
SOURCE=ROOT/"results/kev4b_invariance_replication_20261202"
REFERENCE=ROOT/"results/kev4b_probability_20261202"
REMOTE="~/failure-attribution-p2-20261104/results/kev4b_duel_replication_20261202"


def schedule(row):
    ids=[c["id"] for c in row["candidates"]]
    assert ids==LETTERS
    hashed=sorted(ids,key=lambda c:signature(SEED,*rowkey(row),c))
    groups=[]
    for step in (1,2):
        observed=[]
        for i in range(5):
            order=[hashed[i*step%5],hashed[(i+1)*step%5]]
            observed.extend([probe(order),probe(order[::-1])])
        groups.append(observed)
    all_orders=[tuple(p["order"]) for group in groups for p in group]
    assert len(all_orders)==20 and set(all_orders)==set(itertools.permutations(ids,2))
    return groups


def prepare(part):
    stage=OUT/part
    stage.mkdir(parents=True,exist_ok=True)
    inputs=SOURCE/f"{part}_inputs.jsonl"
    qs=read(inputs)
    assert len(qs)==len({rowkey(q) for q in qs})
    manifest=[]
    for q in qs:
        reject_labels(q)
        a,b=schedule(q)
        manifest.append({"dataset":q["dataset"],"qid":q["qid"],"probes":a+b})
    frozen(stage/"inputs.jsonl",inputs.read_bytes())
    frozen(stage/"probe_manifest.jsonl",dump(manifest))
    frozen(stage/"collection_plan.json",dump([{"seed":SEED,"script_sha256":sha(Path(__file__)),
           "inputs_sha256":sha(inputs),"manifest_sha256":sha(stage/"probe_manifest.jsonl"),"queries":20*len(qs),
           "design":"Original SHA-256 semantic-order cycle step 1 then its complement step 2; each edge in both orders. All 20 native binary queries physically executed. Original five-option logits reused from identical new question."}]))
    print(part,len(qs),20*len(qs),"physical native two-option queries",flush=True)


def bundle(part):
    stage=OUT/part
    plan=json.loads((stage/"collection_plan.json").read_bytes())
    assert plan["script_sha256"]==sha(Path(__file__))
    fetch_files(part,OUT,REMOTE)
    completed=json.loads((stage/"complete.json").read_bytes())
    assert completed["responses_sha256"]==sha(stage/"responses.jsonl") and plan["manifest_sha256"]==sha(stage/"probe_manifest.jsonl")
    base={rowkey(q):q for q in read(SOURCE/f"{part}_bundles.jsonl")}
    results=[]
    n,tokens,forwards,seconds=0,0,0,0.
    responses=iter(read(stage/"responses.jsonl"))
    encodings=iter(read(stage/"expected_encodings.jsonl"))
    seen=set()
    workers=Counter()
    for q in read(stage/"inputs.jsonl"):
        src=base[rowkey(q)]
        assert src["pool"]==LETTERS and src["views"]["original"]["order"]==LETTERS
        a,b=schedule(q)
        out={k:q[k] for k in ("dataset","qid","group","split","source_split")}
        out.update(pool=LETTERS,original=src["views"]["original"])
        for name, group in (("pairs_a",a),("pairs_b",b)):
            vs=[]
            for p in group:
                m,e=next(responses),next(encodings)
                assert rowkey(q)==rowkey(m)==rowkey(e)
                assert m["order"]==m["display"]==m["returned_keys"]==p["order"]==p["display"]
                assert m["probe_id"]==p["probe_id"]==e["probe_id"] and len(m["logits"])==2
                assert m["evidence_sha256"]==hashlib.sha256(q["evidence"].encode()).hexdigest()
                assert m["run_id"]==completed["run_id"] and m["forwards"]==2 and m["status"]=="ok"
                assert m["tokens"]==e["tokens"] and m["input_ids_sha256"]==e["input_ids_sha256"]
                seen.add(m["input_ids_sha256"])
                vs.append({k:m[k] for k in ("order","display","logits","input_ids_sha256","tokens","forwards","processed_tokens","seconds")})
                n+=1
                tokens+=m["processed_tokens"]
                forwards+=m["forwards"]
                seconds+=m["seconds"]
                workers[m["worker"]]+=1
            out[name]=vs
        results.append(out)
    assert all(next(it,None) is None for it in (responses,encodings))
    assert len(results)==len(base) and n==20*len(results)==completed["menus"]
    dest=OUT/f"{part}_bundles.jsonl"
    frozen(dest,dump(results))
    hist=set()
    for previous in (REFERENCE,ROOT/"results/kev4b_complement_20261202"):
        for old_stage in ("old","new"):
            for item in read(previous/old_stage/"expected_encodings.jsonl"):
                hist.add(item["input_ids_sha256"])
    audit={"questions":len(results),"menus":n,"forwards":forwards,"processed_tokens":tokens,
           "synchronized_model_seconds":seconds,"workers":dict(workers),
           "unique_tokenized_requests":len(seen),"duplicates_of_prior_archived_encodings":len(seen & hist),
           "physically_measured":n,"reused_binary_menus":0,"reused_original_vectors":len(base),
           "source_original_bundles_sha256":sha(SOURCE/f"{part}_bundles.jsonl"),
           "independent_token_hash_file_sha256":sha(stage/"expected_encodings.jsonl"),"responses_sha256":sha(stage/"responses.jsonl"),
           "bundles_sha256":sha(dest)}
    frozen(stage/"bundle_audit.json",dump([audit]))
    print(part,audit,flush=True)


def verify():
    result={}
    seen=set()
    identities={}
    canonical=json.loads((REFERENCE/"new/model.json").read_bytes())
    for part in ("natural","matched"):
        stage=OUT/part
        s=json.loads((stage/"bundle_audit.json").read_bytes())
        assert json.loads((stage/"model.json").read_bytes())==canonical
        entries={q["input_ids_sha256"] for q in read(stage/"expected_encodings.jsonl")}
        identities[part]=entries
        seen.update(entries)
        ds=[json.loads(f.read_bytes()) for f in stage.glob("dispatch_*.json")]
        assert ds and all(g["memory_used_mib"]<=700 and g["utilization_percent"]<=5 for d in ds for g in d["preflight"].values())
        raw=subprocess.run(["ssh","-o","BatchMode=yes","lab158",f"cat {REMOTE}/{part}_gpu_release.json"],check=True,capture_output=True).stdout
        frozen(OUT/f"{part}_gpu_release.json",raw)
        s["release"]=json.loads(raw)
        assert s["release"]["all_staged_model_workers_finished"]
        s["dispatch"]=ds
        result[part]=s
    totals={k:sum(v[k] for v in result.values()) for k in ("questions","menus","forwards","processed_tokens","synchronized_model_seconds","reused_original_vectors","reused_binary_menus")}
    assert totals["questions"]==1760 and totals["menus"]==35200 and totals["forwards"]==70400
    totals["unique_native_tokenizations"]=len(seen)
    totals["cross_source_token_overlap"]=len(identities["natural"]&identities["matched"])
    frozen(OUT/"collection_audit.json",(json.dumps({"stages":result,"total":totals,"model":canonical},indent=2)+"\n").encode())
    print(totals)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=("prepare","pull","summary"))
    p.add_argument("stage",nargs="?",choices=("natural","matched"))
    a=p.parse_args()
    if a.action=="summary":
        verify()
    else:
        {"prepare":prepare,"pull":bundle}[a.action](a.stage)
