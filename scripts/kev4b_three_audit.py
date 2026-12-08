"""Audit menu identity, remapping, resource use and equal-query controls for the three assays."""
import json
from collections import Counter, defaultdict

from kev4b_signal_audit import costs, one
from kev4b_signal_collect import digest, reject_labels
from kev4b_signal_design import OLD, frozen, read, rowkey
from kev4b_three_design import OUT, probe, sha


def uid(v):
    return tuple(v["order"]),tuple(v["display"])


def main():
    runtime=one(next((OLD/"parts").glob("native*.model.json")))
    runtime={k:v for k,v in runtime.items() if k not in ("host","gpu")}
    audit=dict(model=runtime,stages={},readouts={})
    allrows=[]
    for stage in ("new_base","old_main","new_main"):
        folder=OUT/stage
        ident=one(folder/"identity.json")
        end=one(folder/"complete.json")
        assert one(folder/"model.json")==runtime
        assert ident["adapter_sha256"]==runtime["source_sha256"] and ident["inputs_sha256"]==sha(folder/"inputs.jsonl")
        assert ident["manifest_sha256"]==sha(folder/"probe_manifest.jsonl") and digest(ident)==end["run_id"]
        expected={(rowkey(r),p["probe_id"]):uid(p) for r in read(folder/"probe_manifest.jsonl") for p in r["probes"]}
        scored=read(folder/"responses.jsonl")
        assert len(expected)==len(scored)==end["menus"] and sha(folder/"responses.jsonl")==end["responses_sha256"]
        observed=defaultdict(dict)
        for v in scored:
            reject_labels(v)
            k=rowkey(v)
            pid=v["probe_id"]
            assert probe(*uid(v))["probe_id"]==pid and expected.pop((k,pid))==uid(v)
            assert v["returned_keys"]==v["display"] and v["forwards"]==2 and v["run_id"]==end["run_id"]
            assert len(v["input_ids_sha256"])==64
            assert v["input_ids_sha256"] not in observed[k]
            observed[k][v["input_ids_sha256"]]=pid
        assert not expected
        workers=Counter(v["worker"] for v in scored)
        audit["stages"][stage]=dict(**costs(scored),sha256=end["responses_sha256"],workers=dict(workers),
                                    device_prechecks={w:one(folder/(w+".json"))["preflight"] for w in workers})
        allrows.extend(scored)
    for part in ("old","new"):
        qs=read(OUT/f"{part}_bundles.jsonl")
        arms=("deletion","bystander","labels","joint")
        spend=defaultdict(list)
        for r in qs:
            ids=r["pool"]
            assert len(ids)==5 and r["original"]["order"]==ids
            for t,v in enumerate(r["labels"]):
                assert v["order"]==ids and v["display"]==ids[t:]+ids[:t]
            by_arm={a:r[a] for a in arms[:3]}
            by_arm["joint"]=sum(by_arm.values(),[])
            for a,views in by_arm.items():
                unique={uid(v):v for v in [r["original"],*views]}
                assert len(unique)==r["budgets"][a]
                spend[a].extend(unique.values())
                ctrl=r["permutations"][:len(unique)]
                assert len(set(map(uid,ctrl)))==len(unique)
                spend[a+"_permutation_control"].extend(ctrl)
            spend["all_unique"].extend({uid(v):v for v in by_arm["joint"]+r["permutations"]}.values())
        audit["readouts"][part]={k:costs(v) for k,v in spend.items()}
    audit["total_new_scientific"]=costs(allrows)
    audit["old_cached_menus"]=audit["readouts"]["old"]["all_unique"]["menus"]-audit["stages"]["old_main"]["menus"]
    assert audit["readouts"]["new"]["all_unique"]["menus"]==sum(audit["stages"][s]["menus"] for s in ("new_base","new_main"))
    audit["label_preflight"]=one(OUT/"preflight/label_mapping_check.json")
    frozen(OUT/"collection_audit.json",(json.dumps(audit,ensure_ascii=False,indent=2)+"\n").encode())
    print(audit["total_new_scientific"],"cached",audit["old_cached_menus"])


if __name__=="__main__":
    main()
