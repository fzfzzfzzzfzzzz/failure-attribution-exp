"""Verify actual collection, historical cache compatibility and each fixed comparison's cost."""
import hashlib
import json
from collections import Counter, defaultdict

from kev4b_signal_collect import digest, reject_labels
from kev4b_signal_design import OLD, OUT, frozen, read, rowkey


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def one(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def costs(rows):
    return dict(menus=len(rows),backbone_forwards=sum(r["forwards"] for r in rows),
                processed_tokens=sum(r["processed_tokens"] for r in rows),
                measured_model_seconds=sum(r["seconds"] for r in rows))


def main():
    models=[]
    for p in sorted((OLD/"parts").glob("native*.model.json")):
        m=one(p)
        models.append({k:v for k,v in m.items() if k not in ("host","gpu")})
    assert len(models)==2 and models[0]==models[1]
    legacy=one(OLD/"protocol.json")
    assert sha(OLD/"inputs.jsonl")==legacy["inputs_sha256"]
    result={"new_collection":{},"logical_budgets":{},"model":models[0]}
    flat=[]
    for part in ("old","new"):
        for w in (1,2):
            name=f"{part}_wave{w}"
            folder=OUT/name
            ident=one(folder/"identity.json")
            finish=one(folder/"complete.json")
            assert models[0]==one(folder/"model.json")
            assert sha(folder/"inputs.jsonl")==ident["inputs_sha256"]
            assert ident["adapter_sha256"]==models[0]["source_sha256"]
            assert sha(folder/"probe_manifest.jsonl")==ident["manifest_sha256"]
            assert sha(folder/"responses.jsonl")==finish["responses_sha256"]
            assert digest(ident)==finish["run_id"]
            inputs={rowkey(r):r for r in read(folder/"inputs.jsonl")}
            plan=read(folder/"probe_manifest.jsonl")
            expected={(rowkey(r),p["probe_id"]):p["order"] for r in plan for p in r["probes"]}
            rows=read(folder/"responses.jsonl")
            assert len(expected)==len(rows)==finish["menus"] and len(plan)==finish["questions"]==len(inputs)
            for r in rows:
                reject_labels(r)
                assert expected.pop((rowkey(r),r["probe_id"]))==r["order"]
                assert r["forwards"]==2 and r["status"]=="ok" and r["run_id"]==finish["run_id"]
                assert hashlib.sha256(inputs[rowkey(r)]["evidence"].encode()).hexdigest()==r["evidence_sha256"]
            assert not expected
            result["new_collection"][name]=dict(**costs(rows),sha256=finish["responses_sha256"],workers=dict(Counter(r["worker"] for r in rows)))
            flat.extend(rows)
        result["logical_budgets"][part]={}
        records=read(OUT/f"{part}_bundles.jsonl")
        assays=defaultdict(list)
        for r in records:
            f,d=r["full"],r["deleted"]
            assays["scout11"].extend(f[:6]+d)
            assays["perm11"].extend(f[:11])
            assays["cross12"].extend(f[:2]+r["cross"])
            assays["perm12"].extend(f[:12])
            assays["challenge15"].extend(f[:6]+d+r["challenge"]["views"])
            assays["perm15"].extend(f[:15])
            assays["union"].extend({tuple(v["order"]):v for v in f+d+r["cross"]+r["challenge"]["views"]}.values())
        for k,v in assays.items():
            result["logical_budgets"][part][k]=costs(v)
    result["total_new_excluding_smoke"]=costs(flat)
    smoke_dir=OUT/"new_wave1/smoke"
    smoke=[r for p in smoke_dir.glob("*.json") if len(p.stem)==64 for r in one(p)]
    repeat_lookup={(rowkey(r),r["probe_id"]):r for r in flat}
    assert len(smoke)==28
    for r in smoke:
        twin=repeat_lookup[rowkey(r),r["probe_id"]]
        assert all(r[k]==twin[k] for k in ("order","logits","evidence_sha256","processed_tokens","forwards"))
    result["smoke_excluded_from_analysis"]=costs(smoke)
    result["old_exact_menus_reused"]=result["logical_budgets"]["old"]["union"]["menus"]-sum(result["new_collection"][k]["menus"] for k in ("old_wave1","old_wave2"))
    frozen(OUT/"collection_audit.json",(json.dumps(result,ensure_ascii=False,indent=2)+"\n").encode())
    print(result["total_new_excluding_smoke"])


if __name__=="__main__":
    main()
