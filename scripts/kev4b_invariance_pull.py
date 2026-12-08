"""Collect sealed native stage files and validate candidate, prompt, tokenizer and model identities."""
import argparse
import io
import json
import re
import subprocess
import tarfile
from pathlib import Path

from kev4b_invariance_design import OUT, bundle
from kev4b_signal_design import frozen, read
from kev4b_three_design import sha


REMOTE = "~/failure-attribution-p2-20261104/results/kev4b_invariance_20261202"
STAGES = ("old","exact","new")


def fetch_files(stage, study=OUT, remote_root=REMOTE, host="lab158"):
    target = study/stage
    files = ("complete.json responses.jsonl expected_encodings.jsonl identity.json model.json "
             "dispatch_*.json *_gpu[0-9]*.json worker_gpu*.log encoding.log")
    remote = f"cd {remote_root}/{stage} && tar -czf - {files}"
    payload = subprocess.run(["ssh","-o","BatchMode=yes",host,remote],capture_output=True,check=True).stdout
    with tarfile.open(fileobj=io.BytesIO(payload),mode="r:gz") as tar:
        for member in tar.getmembers():
            if not member.isfile() or not re.fullmatch(r"[A-Za-z0-9_.+-]+",member.name):
                raise ValueError(f"Unexpected stage artifact: {member.name}")
            frozen(target/member.name,tar.extractfile(member).read())
    previous = OUT.parent/"kev4b_probability_20261202/new/model.json"
    assert json.loads(previous.read_bytes()) == json.loads((target/"model.json").read_bytes())
    run = json.loads((target/"identity.json").read_bytes())
    assert sha(target/"inputs.jsonl") == run["inputs_sha256"] and sha(target/"probe_manifest.jsonl") == run["manifest_sha256"]


def pull(stage):
    fetch_files(stage)
    bundle(OUT,stage)


def verify():
    raw = subprocess.run(["ssh","-o","BatchMode=yes","lab158",f"cat {REMOTE}/gpu_release.json"],
                         capture_output=True,check=True).stdout
    frozen(OUT/"gpu_release.json",raw)
    release = json.loads(raw)
    assert release["all_staged_model_workers_finished"]
    stages = {}
    for stage in STAGES:
        folder = OUT/stage
        v = json.loads((folder/"bundle_audit.json").read_bytes())
        assert v["reference_originals"] == v["identical_reference_logits"]
        if stage == "old":
            assert v["reference_originals"] == v["questions"]
        meta = json.loads((folder/"model.json").read_bytes())
        logs = sorted(folder.glob("dispatch_*.json"))
        v["preflights_good"] = all(g["memory_used_mib"] <= 700 and g["utilization_percent"] <= 5 for path in logs
                                   for g in json.loads(path.read_bytes())["preflight"].values())
        v["gpu_indices"] = sorted({i for f in logs for i in json.loads(f.read_bytes())["preflight"]})
        assert logs and v["preflights_good"]
        bundled = "exact_extra_bundles.jsonl" if stage=="exact" else stage+"_bundles.jsonl"
        token_lengths, unique_counts = [], []
        previous_identity = json.loads((OUT.parent/"kev4b_probability_20261202/new/identity.json").read_bytes())
        measured_identity = json.loads((folder/"identity.json").read_bytes())
        for name in ("collector_sha256","shared_collector_sha256","adapter_sha256"):
            assert previous_identity[name] == measured_identity[name]
        for q in read(OUT/bundled):
            views = q["extra_views"] if stage=="exact" else q["views"]
            hashes = {a["input_ids_sha256"] for a in views.values()}
            unique_counts.append(len(hashes))
            token_lengths.extend(a["tokens"] for a in views.values())
        assert min(unique_counts)==max(unique_counts)==v["views_per_question"]
        v["distinct_tokenizations_per_item"] = min(unique_counts)
        v["admitted_tokens_min_max"] = [min(token_lengths),max(token_lengths)]
        stages[stage] = v
    total = {k:sum(v[k] for v in stages.values()) for k in
             ("menus","forwards","processed_tokens","synchronized_model_seconds","reference_originals","identical_reference_logits")}
    result = {"stages":stages,"total":total,"model":meta,"probe_plan_sha256":sha(OUT/"probe_plan.json"),
              "inference_software":"Unmodified KEV-4B native singleton evaluator, original adapter and prior tokenizer verifier, strict admission.",
              "worker_finish_utc": release["timestamp_utc"]}
    frozen(OUT/"collection_audit.json",(json.dumps(result,indent=2)+"\n").encode())
    print(total)


def all_stages():
    core = json.loads((OUT/"collection_audit.json").read_bytes())
    stages = dict(core["stages"])
    for stage in ("equation","echo_old","echo_new"):
        target=OUT/stage
        audit=json.loads((target/"bundle_audit.json").read_bytes())
        dispatch=[json.loads(p.read_bytes()) for p in target.glob("dispatch_*.json")]
        assert dispatch and all(g["memory_used_mib"]<=700 and g["utilization_percent"]<=5
                                for a in dispatch for g in a["preflight"].values())
        assert json.loads((target/"model.json").read_bytes())==core["model"]
        stages[stage] = dict(audit,gpu_indices=sorted({g for a in dispatch for g in a["preflight"]}),
                             preflights_good=True)
    release = {n:json.loads((OUT/(n+"gpu_release.json")).read_bytes()) for n in ("","equation_","echo_")}
    assert all(r["all_staged_model_workers_finished"] for r in release.values())
    per_question = {}
    def take(path, views):
        for q in read(OUT/path):
            key = (q["dataset"],q["qid"])
            hashes = [v["input_ids_sha256"] for v in q[views].values()]
            old=per_question.setdefault(key,set())
            assert len(hashes)==len(set(hashes)) and old.isdisjoint(hashes)
            old.update(hashes)
    for part in ("old","new"):
        take(part+"_bundles.jsonl","views")
        take(part+"_echo_bundles.jsonl","extra_views")
    take("exact_extra_bundles.jsonl","extra_views")
    take("natural_equation_bundles.jsonl","extra_views")
    counts = {}
    for v in per_question.values():
        counts[len(v)] = counts.get(len(v),0)+1
    totals = {m:sum(r[m] for r in stages.values()) for m in
              ("menus","forwards","processed_tokens","synchronized_model_seconds")}
    assert sum(k*n for k,n in counts.items())==totals["menus"]
    result = {"stages":stages,"model":core["model"],"total":totals,
              "questions_by_number_of_distinct_tokenized_prompts":counts,
              "release_observations":release,"core_repeat_logits_identical":core["total"]["identical_reference_logits"]}
    frozen(OUT/"all_collection_audit.json",(json.dumps(result,indent=2)+"\n").encode())
    print(totals,counts)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage",choices=(*STAGES,"summary","all"))
    args=p.parse_args()
    if args.stage=="all":
        all_stages()
    elif args.stage=="summary":
        verify()
    else:
        pull(args.stage)
