"""Precommit the possible binary menus before observing any branch, plus matched-K controls."""
from collections import Counter
import json
from pathlib import Path
from abcd_a_selector import ROOT,SEED,digest,halves,rows,sha,write

ARCHIVE=ROOT/"results/kev_scale_stability_20261203"
SCORES=ARCHIVE/"kev4/predictions.jsonl"
ORIGINAL=ROOT/"results/kev_original_8k_deletion/pilot_inputs.jsonl"
HISTORY=[SCORES,ROOT/"results/kev_pruning_20261210/final-out/predictions.jsonl",
         ROOT/"results/hybrid_pruning_20261211/hybrid/kev4/predictions.jsonl",
         *(ROOT/f"results/external_pruning_20261211/{name}/kev4/predictions.jsonl"
           for name in ("masprism","triage"))]


def controls(full,logits,qid,k):
    assert 1<=k<len(full)
    rank=sorted(full,key=dict(zip(full,logits,strict=True)).get,reverse=True)
    rand=sorted(full,key=lambda s:digest(f"{SEED}|{qid}|{s}".encode()))
    return [[s for s in full if s in seq[:k]] for seq in (rank,rand)]


def historical_scores(needed):
    pool={}
    for file in HISTORY:
        assert sha(file)==json.loads(file.with_name("complete.json").read_bytes())["predictions_sha256"]
        for r in rows(file):
            k=(r["qid"],tuple(r["order"]))
            if k not in needed or r["dataset"]!="Who&When":
                continue
            assert r["model"]=="Kev-4B" and r["physical_batch"]==1
            if k in pool:
                assert pool[k]["input_ids_sha256"]==r["input_ids_sha256"]
                assert pool[k]["prediction"]==r["prediction"]
            pool[k]=dict(r,archive=file.relative_to(ROOT).as_posix())
    return pool


def freeze_kev(out,data):
    source=ARCHIVE/"questions.jsonl"
    assert sha(source)=="e556dc455b26d1c1380eef02d923fa4ffc7c651b99c87290089a29bc51f24bfc"
    assert sha(SCORES)=="f77ddb736277ac58c4654db18ace331154c275ffa40193d1bccbd8b83e546a11"
    assert sha(ORIGINAL)=="63856376fca3711d5b36b638dd5e6812af9a98584ace9e36bf4c4847931b767d"
    questions={r["qid"]:r for r in rows(source) if r["dataset"]=="Who&When"}
    orig={r["id"]:r for r in rows(ORIGINAL)}
    assert set(questions)==set(orig)=={q["qid"] for q in data}
    base={r["qid"]:r for r in rows(SCORES) if r["dataset"]=="Who&When"
          and r["order"]==list(orig[r["qid"]]["criteria"])}
    assert set(base)==set(questions)
    queries,panels=[],[]
    for item in data:
        qid=item["qid"]
        q,old=questions[qid],orig[qid]
        full=item["eligible"]
        assert item["group"]==q["group"] and full==list(old["criteria"])==[c["id"] for c in q["candidates"]]
        assert q["evidence"]==old["state"] and q["instruction"]==old["instructions"]
        assert q["question_id"]==old["question_id"] and old["criteria"]=={c["id"]:c["text"] for c in q["candidates"]}
        views=[dict(arm="original",index=0,order=full)]
        for side,kept in zip(("upper","lower"),halves(full),strict=True):
            top,rand=controls(full,base[qid]["logits"],qid,len(kept))
            for name,order in (("binary",kept),("topk",top),("random",rand)):
                assert len(order)==len(kept)>=2
                panels.append(dict(dataset=q["dataset"],qid=qid,group=q["group"],model="Kev-4B",
                                   side=side,arm=name,original_order=full,order=order))
                if not any(v["order"]==order for v in views):
                    views.append(dict(arm=side+"_"+name,index=len(views),order=order))
        queries.append(dict(q,views=views))
    write(out/"possible_panels.jsonl",panels)
    write(out/"queries.jsonl",queries)
    keys={(q["qid"],tuple(v["order"])) for q in queries for v in q["views"]}
    found=historical_scores(keys)
    write(out/"archive_scores.jsonl",[found[k] for k in sorted(found)])
    missing=[dict(q,views=[v for v in q["views"] if (q["qid"],tuple(v["order"])) not in found]) for q in queries]
    write(out/"missing_queries.jsonl",[q for q in missing if q["views"]])
    assert all((r["qid"],tuple(r["order"])) in found for r in base.values())
    return dict(arms=["binary","topk","random"],seed=SEED,source_sha256=sha(source),
                public_history_reference_sha256=sha(ORIGINAL),possible_views=len(keys),historical_matches=len(found),
                remaining_views=len(keys)-len(found),bilateral_panels=len(panels),
                branch_sizes=Counter(len(r["order"]) for r in panels if r["arm"]=="binary"),
                views="Precompute both halves of each trace independent of the selector. For each side freeze "
                      "same-K highest initial logits and one fixed SHA256 draw. Deduplicate equal orders. "
                      "All lists retain original IDs, chronology, texts, task and full public history.",
                inference="Prefer complete KEV rerun with legacy runner, batch size 1. Historical matches "
                          "use original identity and exact qid/order. Use for verification, or supplement missing-only "
                          "inference if compute limited. No missing or extra predictions allowed.",
                bootstrap="10000 paired task-group resamples, seed 20261210, 2.5/97.5 percentiles.",
                files={f:sha(out/f) for f in ["possible_panels.jsonl","queries.jsonl","archive_scores.jsonl",
                                              "missing_queries.jsonl"]},
                history={p.relative_to(ROOT).as_posix():sha(p) for p in HISTORY},
                native_runner_sha256=sha(ROOT/"scripts/kev_scale_stability_run.py"))
