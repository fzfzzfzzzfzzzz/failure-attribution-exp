"""Prepare and verify paired KEV-4B rescoring for externally selected Who&When candidates."""
import argparse
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path

from kev_pruning_panels_20261210 import ARCHIVE, RANDOM_SEED, ROOT, rows, save, sha

STUDY = ROOT / "results/external_pruning_20261211"
MAS = ROOT / "results/pruning_literature_20261211/masprism/aligned.csv"


def output_folder(method):
    study = ROOT / "results/hybrid_pruning_20261211" if method == "hybrid" else STUDY
    return study / method


def build(args):
    source = ARCHIVE / "questions.jsonl"
    historical = ARCHIVE / "kev4/predictions.jsonl"
    assert sha(source) == json.loads((ARCHIVE / "manifest.json").read_bytes())["questions_sha256"]
    assert sha(historical) == json.loads((historical.parent / "complete.json").read_bytes())["predictions_sha256"]
    qs = {q["qid"]: q for q in rows(source) if q["dataset"] == "Who&When"}
    assert len(qs) == 134
    initial_orders = {i: [c["id"] for c in q["candidates"]] for i,q in qs.items()}
    baseline = {r["qid"]: r for r in rows(historical) if r["dataset"] == "Who&When"
                and r["order"] == initial_orders[r["qid"]]}
    assert set(baseline) == set(qs)
    arm = "masprism_top3" if args.method == "masprism" else args.method
    if args.method == "masprism":
        path = MAS
        with path.open(encoding="utf8") as stream:
            rankings = [{"qid": r["qid"], "order": json.loads(r["eligible_masprism_rank"])[:3]}
                        for r in csv.DictReader(stream)]
    else:
        path = args.shortlists
        if path is None:
            raise ValueError("Provide --shortlists with qid, order and optional reason")
        rankings = list(rows(path))
    indexed = {r["qid"]: r for r in rankings}
    assert set(indexed) == set(qs) and len(indexed) == len(rankings)
    panels, requests, missing = [], [], []
    for qid,q in qs.items():
        original = initial_orders[qid]
        keep = indexed[qid]["order"]
        assert len(set(keep)) == len(keep) and set(keep) <= set(original)
        if args.method == "hybrid":
            assert indexed[qid]["group"] == q["group"] and indexed[qid]["dataset"] == q["dataset"]
            assert keep == [sid for sid in original if sid in keep]
        k = len(keep)
        rank = sorted(original, key=dict(zip(original, baseline[qid]["logits"], strict=True)).get, reverse=True)
        def draw(sid):
            return hashlib.sha256(f"{RANDOM_SEED}|{qid}|{sid}".encode()).digest()
        menus = [(arm, keep), (arm+"_kev_topk", rank[:k]), (arm+"_random", sorted(original,key=draw)[:k])]
        views = [dict(arm="original", index=0, order=original)]
        if not keep:
            missing.append(dict(qid=qid, group=q["group"], reason=indexed[qid].get("reason","empty_external_shortlist")))
        for name,ids in menus:
            ordered = [sid for sid in original if sid in ids]
            panels.append(dict(dataset=q["dataset"],qid=qid,group=q["group"],model="Kev-4B",
                               arm=name,original_order=original,order=ordered))
            if len(ordered)>1 and all(v["order"]!=ordered for v in views):
                views.append(dict(arm=name,index=len(views),order=ordered))
        requests.append(dict(q,views=views))
    out = output_folder(args.method)
    out.mkdir(exist_ok=True,parents=True)
    save(out / "panels.jsonl",panels)
    save(out / "queries.jsonl",requests)
    save(out / "missing.jsonl",missing)
    manifest = dict(seed=RANDOM_SEED, model="Kev-4B", traces=len(qs), arms=[n for n,_ in menus],
                    source_shortlists_sha256=sha(path), archive_questions_sha256=sha(source),
                    questions_sha256=sha(out / "queries.jsonl"), panels_sha256=sha(out / "panels.jsonl"),
                    empty=len(missing), distinct_queries=sum(len(q["views"]) for q in requests),
                    actual_k=Counter(len(r["order"]) for r in panels if r["arm"]==arm))
    (out / "manifest.json").write_text(json.dumps(manifest,indent=2)+"\n",encoding="utf8")
    print(json.dumps(manifest))


def audit(args):
    out = output_folder(args.method)
    model = out / "kev4"
    protocol = json.loads((out / "manifest.json").read_bytes())
    done = json.loads((model / "complete.json").read_bytes())
    assert sha(out/"queries.jsonl")==protocol["questions_sha256"]==done["questions_sha256"]
    assert sha(model/"predictions.jsonl")==done["predictions_sha256"]
    assert sha(model/"timings.jsonl")==done["timings_sha256"]
    expected = {(q["qid"],tuple(v["order"])) for q in rows(out/"queries.jsonl") for v in q["views"]}
    observed = {(r["qid"],tuple(r["order"])):r for r in rows(model/"predictions.jsonl")}
    assert len(observed)==done["rows"]==protocol["distinct_queries"] and set(observed)==expected
    assert all(r["prediction"]==r["order"][r["logits"].index(max(r["logits"]))] and r["physical_batch"]==1
               for r in observed.values())
    timed=list(rows(model/"timings.jsonl"))
    for r in timed:
        paired=observed[r["qid"],tuple(r["order"])]
        assert r["input_ids_sha256"]==paired["input_ids_sha256"] and r["logits"]==paired["logits"]
    ref = json.loads((ARCHIVE / "kev4/setup.json").read_bytes())["shards"][0]
    setup = json.loads((model/"setup.json").read_bytes())
    for shard in setup["shards"]:
        assert shard["runner_sha256"]==ref["runner_sha256"]
        for key in ["model","revision","base_revision","release_files","attention","merged","precision",
                    "temperature","head_dtype","native_sources","torch","peft","transformers"]:
            assert shard["identity"][key]==ref["identity"][key],key
    original = {(q["qid"],tuple(q["views"][0]["order"])) for q in rows(out/"queries.jsonl")}
    shared, different = 0, []
    verified_originals=set()
    for old in rows(ARCHIVE/"kev4/predictions.jsonl"):
        k=(old["qid"],tuple(old["order"]))
        if old["dataset"]!="Who&When" or k not in observed:
            continue
        new=observed[k]
        assert new["input_ids_sha256"]==old["input_ids_sha256"] and new["tokens"]==old["tokens"]
        shared+=1
        if k in original:
            verified_originals.add(k)
        if old["logits"]!=new["logits"]:
            different.append(dict(qid=k[0],order=k[1],original=k in original,
                                  changed_top1=old["prediction"]!=new["prediction"]))
    result=dict(traces=len(original),verified_menus=len(observed),verified_timing_replays=len(timed),
                historical_input_hash_matches=shared,
                historical_logit_differences=len(different),original_top1_changes=sum(r["original"] and r["changed_top1"] for r in different),
                original_score_differences=sum(r["original"] for r in different),
                historical_top1_changes=sum(r["changed_top1"] for r in different),differences=different,
                identity=setup["shards"][0]["identity"], output_sha256=done["predictions_sha256"])
    assert verified_originals==original
    if args.method == "masprism":
        from masprism_archive_audit import PINNED_SHA256, SPLITS, step_id
        raw = MAS.parent / "whowhen_predictions_minimal.csv"
        assert sha(raw) == PINNED_SHA256
        panels = {r["qid"]: r for r in rows(out / "panels.jsonl") if r["arm"] == "masprism_top3"}
        verified = set()
        with raw.open(encoding="utf-8-sig") as stream:
            for entry in csv.DictReader(stream):
                qid = f'ww-{SPLITS[entry["split"]]}-{int(entry["sample_id"])+1:04d}'
                if qid not in panels:
                    continue
                candidate_order = panels[qid]["original_order"]
                rank = [step_id(i) for i in json.loads(entry["ranked_steps_json"])]
                keep = [sid for sid in rank if sid in candidate_order][:3]
                assert [sid for sid in candidate_order if sid in keep] == panels[qid]["order"]
                assert qid not in verified
                verified.add(qid)
        assert verified == set(panels) and len(verified) == 134
        result.update(published_rankings_reconstructed=len(verified), published_archive_sha256=PINNED_SHA256)
    else:
        earlier = STUDY / ("triage" if args.method == "hybrid" else "masprism") / "kev4/predictions.jsonl"
        shared_external=0
        changed_scores=0
        changed_winners=0
        for r in rows(earlier):
            key=(r["qid"],tuple(r["order"]))
            if key not in observed:
                continue
            shared_external+=1
            match=observed[key]
            assert match["input_ids_sha256"] == r["input_ids_sha256"]
            changed_scores+=match["logits"]!=r["logits"]
            changed_winners+=match["prediction"]!=r["prediction"]
        result.update(shared_menus_across_external_runs=shared_external,
                      cross_run_logit_differences=changed_scores,cross_run_top1_differences=changed_winners)
    if args.method == "hybrid":
        selectors = {r["qid"]: r for r in rows(out / "selector_inputs.jsonl")}
        responses = {r["qid"]: r["response"]["choices"][0] for r in rows(out / "responses.jsonl")}
        source_menus = {r["qid"]: r for r in rows(out / "menus.jsonl")}
        panels = [r for r in rows(out / "panels.jsonl") if r["arm"] == "hybrid"]
        assert len(panels) == len(selectors) == len(responses) == len(source_menus) == len(original)
        for panel in panels:
            qid = panel["qid"]
            choice = responses[qid]
            name = (choice["message"]["content"] or "").strip()
            owners = selectors[qid]["owners"]
            assert list(owners) == panel["original_order"]
            accepted = choice["finish_reason"] == "stop" and name in owners.values()
            expected_order = [sid for sid in panel["original_order"] if accepted and owners[sid] == name]
            assert panel["order"] == source_menus[qid]["order"] == expected_order
        result.update(selector_menus_reconstructed=len(panels), cross_run_reference=str(earlier.relative_to(ROOT).as_posix()))
    (out/"audit.json").write_text(json.dumps(result,indent=2)+"\n",encoding="utf8")
    print({k:v for k,v in result.items() if k not in ["differences","identity"]})


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode",choices=["prepare","audit"])
    parser.add_argument("method",choices=["masprism","triage","hybrid"])
    parser.add_argument("--shortlists",type=Path)
    args=parser.parse_args()
    (build if args.mode=="prepare" else audit)(args)
