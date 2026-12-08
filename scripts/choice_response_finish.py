"""Fit on train, select on validation and evaluate frozen methods on the held-out data."""
import argparse
import csv
from collections import defaultdict
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys

from choice_response_collect import DEFAULT, merge, probes, read


def run(script, *args):
    env = dict(os.environ, OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", OMP_NUM_THREADS="1")
    cmd = [sys.executable, str(Path(__file__).with_name(script)), *map(str, args)]
    subprocess.run(cmd, check=True, env=env)


def partition_inputs(out):
    """The fitting invocation receives no test labels or test responses."""
    validation = out/"fit"
    validation.mkdir(exist_ok=True)
    with (out/"inputs.jsonl").open(encoding="utf8") as stream:
        split = {(r["dataset"],r["qid"]): r["split"] for r in map(json.loads,stream)}
    for name in ("labels.jsonl","responses.jsonl"):
        with (out/name).open(encoding="utf8") as src, (validation/name).open("w",encoding="utf8") as dest:
            for line in src:
                r = json.loads(line)
                if split[r["dataset"],r["qid"]] in ("train","validation"):
                    dest.write(line)
    return validation


def audit(out):
    inputs = {(r["dataset"],r["qid"]): r for r in read(out/"inputs.jsonl")}
    labels = {(r["dataset"],r["qid"]): r["gold"] for r in read(out/"labels.jsonl")}
    assert inputs.keys() == labels.keys()
    plans = read(out/"probe_manifest.jsonl")
    by_key = {(p["dataset"],p["qid"],p["condition"]):p for p in plans}
    # Rejoin different assessment keys and regenerate only the internal schedule.
    # In the outer test, blind methods receive the already-constructed S.
    shuffled = list(labels.values())[1:]+list(labels.values())[:1]
    def regenerate(joined):
        return [probes(p["pool"]) for p, _ in joined]
    original = regenerate((p,labels[p["dataset"],p["qid"]]) for p in plans)
    alternative = regenerate((p,shuffled[i % len(shuffled)]) for i,p in enumerate(plans))
    assert original == alternative
    for plan,design in zip(plans,original,strict=True):
        assert all(design[k] == plan[k] for k in design)
    n = 0
    totals = defaultdict(lambda: defaultdict(float))
    for path in (out/"parts").glob("*.jsonl"):
        metadata = json.loads(path.with_suffix(".model.json").read_text(encoding="utf8"))
        identity = json.loads(path.with_suffix(".identity.json").read_text(encoding="utf8"))
        model = metadata["name"]
        assert (identity["model"],metadata["dtype"],metadata["temperature"],metadata["label_mode"]) == (model,"bf16",1,"stable")
        assert metadata["source_sha256"] == identity["adapter"]
        assert not metadata["tf32"] and metadata["batch_size"]==1 and metadata["readout_dtype"]=="fp32"
        with path.open(encoding="utf8") as f:
            for bundle in map(json.loads,f):
                assert bundle["model"] == model
                totals[model]["distinct_input_pools"] += 1
                for m in [*bundle["full"],*bundle["deleted"],*([bundle["repeat"]] if bundle["repeat"] else [])]:
                    totals[model]["real_menu_evaluations_including_repeats"] += 1
                    for measure in ("forwards","seconds","tokens","processed_tokens"):
                        totals[model][measure] += m[measure]
    with (out/"responses.jsonl").open(encoding="utf8") as src, (out/"probe_predictions.jsonl").open("w",encoding="utf8") as dst:
        for bundle in map(json.loads,src):
            key = bundle["dataset"],bundle["qid"]
            plan = by_key[*key,bundle["condition"]]
            assert "gold" not in bundle and hashlib.sha256(inputs[key]["evidence"].encode()).hexdigest() == bundle["evidence_sha256"]
            assert set(labels[key]) <= set(plan["pool"])
            outputs = {}
            for kind,menus in (("F",bundle["full"]),("D",bundle["deleted"])):
                for idx,m in enumerate(menus):
                    scores = dict(zip(m["order"],m["logits"],strict=True))
                    assert all(math.isfinite(v) for v in scores.values())
                    record = dict(order=m["order"], winner=min(c for c in scores if scores[c]==max(scores.values())), status="ok")
                    if kind=="D":
                        parent = bundle["full"][m["parent"]]
                        keep = {c:z for c,z in zip(parent["order"],parent["logits"],strict=True) if c in scores}
                        assert list(keep) == m["order"]
                        high = max(keep.values())
                        denom = math.log(sum(math.exp(v-high) for v in keep.values()))
                        record.update(parent=m["parent"],masked_logp=[v-high-denom for v in keep.values()],
                                      masked_winner=min(c for c in keep if keep[c]==high))
                    outputs[f"{kind}{idx}"] = record
                    n += 1
            dst.write(json.dumps(dict(model=bundle["model"],dataset=key[0],qid=key[1],condition=bundle["condition"],
                                      probes=outputs),separators=(",",":"))+"\n")
    return {"internal_manifests_checked":len(plans),"identical_after_label_shuffle":True,
            "probe_views_including_condition_aliases":n,"measured_bulk_totals":totals}


def feature_redundancy(analysis):
    """Question-centered correlations, with equal total weight per training question."""
    import numpy as np
    pairs = [(("M",name),("D",name)) for name in ("p","margin","win")]
    pairs += [(("base","p"),("perm","p")), (("perm","p"),("D","p")), (("resid","mean"),("D","margin"))]
    moments = defaultdict(list)
    with (analysis/"features.jsonl").open(encoding="utf8") as f:
        for r in map(json.loads,f):
            if r["split"]!="train" or r["condition"]!="full":
                continue
            for (a,av),(b,bv) in pairs:
                x,y = [np.asarray(r["features"][g][v],dtype=float) for g,v in ((a,av),(b,bv))]
                valid=np.isfinite(x)&np.isfinite(y)
                if valid.sum()<2:
                    continue
                x=x[valid]-x[valid].mean()
                y=y[valid]-y[valid].mean()
                moments[r["dataset"],r["model"],a+"."+av,b+"."+bv].append([np.mean(x*x),np.mean(y*y),np.mean(x*y)])
    with (analysis/"feature_redundancy.csv").open("w",encoding="utf-8-sig",newline="") as f:
        w=csv.writer(f)
        w.writerow(["dataset","model","feature_1","feature_2","training_questions","within_question_correlation"])
        for key,ms in sorted(moments.items()):
            xx,yy,xy=np.mean(ms,axis=0)
            w.writerow([*key,len(ms),xy/math.sqrt(xx*yy) if xx*yy>0 else None])


def check_scores(analysis):
    totals=defaultdict(dict)
    with (analysis/"predictions.jsonl").open(encoding="utf8") as f:
        for r in map(json.loads,f):
            p=r["prediction"]
            assert p in r["pool"] and len(r["pool"])==len(r["scores"])
            assert r["scores"][r["pool"].index(p)]==max(r["scores"])
            assert r["split"]=="test"
            if r["condition"]=="full":
                totals[r["dataset"],r["model"],r["method"]][r["qid"]]=p in r["gold"]
    count=0
    with (analysis/"main.csv").open(encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            key=row["dataset"],row["model"]
            before,after=totals[*key,"single"],totals[*key,row["method"]]
            assert before.keys()==after.keys()
            assert len(after)==int(row["n"]) and sum(after.values())==int(row["correct_after"])
            rescue=sum(after[q] and not before[q] for q in after)
            harm=sum(before[q] and not after[q] for q in after)
            assert (rescue,harm)==(int(row["rescue"]),int(row["harm"]))
            assert math.isclose((rescue-harm)/len(after),float(row["net_gain"]),abs_tol=1.e-12)
            count+=1
    return count


def main(out):
    merge(out)
    checks = audit(out)
    analysis = out/"analysis"
    validation = partition_inputs(out)
    run("choice_response_analysis.py", "--responses", validation/"responses.jsonl", "--labels", validation/"labels.jsonl", "--out", validation)
    run("choice_response_analysis.py", "--responses", out/"responses.jsonl", "--labels", out/"labels.jsonl",
        "--apply-frozen", validation/"frozen.json", "--out", analysis)
    run("choice_response_precision.py","diagnose","--responses",out/"responses.jsonl","--out",out/"precision")
    run("choice_response_transfer.py","--responses",out/"responses.jsonl","--labels",out/"labels.jsonl",
        "--frozen",validation/"frozen.json","--out",analysis)
    run("choice_response_external.py","--predictions",analysis/"predictions.jsonl","--out",analysis)
    feature_redundancy(analysis)
    checks["main_result_rows_recomputed_from_test_predictions"] = check_scores(analysis)
    # Local immutable identifiers let downstream readers distinguish training
    # and evaluation inputs without copying the model checkpoints.
    manifest = {"audit": checks}
    for path in [*Path(__file__).parent.glob("choice_response_*.py"), out/"protocol.json", out/"data_manifest.json",
                 validation/"frozen.json", analysis/"evaluation.json", out/"responses.jsonl", analysis/"predictions.jsonl"]:
        with path.open("rb") as f:
            manifest[str(path.relative_to(Path(__file__).resolve().parents[1]))] = hashlib.file_digest(f, "sha256").hexdigest()
    (out/"run_digests.json").write_text(json.dumps(manifest, indent=2)+"\n",encoding="utf8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=DEFAULT)
    main(parser.parse_args().out.resolve())
