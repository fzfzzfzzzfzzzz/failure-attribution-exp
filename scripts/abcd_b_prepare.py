"""Freeze Who&When initial hits and exhaustive chronological, gold-retaining deletions."""
from collections import Counter
from itertools import combinations
import hashlib
import json
from pathlib import Path

import kev_scale_stability_run as native


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
OUT = RESULTS / "pruning_abcd_20261213" / "B"
SCALE = RESULTS / "kev_scale_stability_20261203"
CACHES = [
    "kev_scale_stability_20261203/kev4",
    "kev_pruning_20261210/route-out",
    "kev_pruning_20261210/final-out",
    "external_pruning_20261211/masprism/kev4",
    "external_pruning_20261211/triage/kev4",
    "hybrid_pruning_20261211/hybrid/kev4",
]
RUNNER_SHA = "6b6ee35276f8f5a9c61a019fd1824d4b72abcc2d482bd7ac750fff1eacd64e24"
PINNED = {
    "questions.jsonl": "e556dc455b26d1c1380eef02d923fa4ffc7c651b99c87290089a29bc51f24bfc",
    "labels.jsonl": "5b513e715f2ef359ef07f73c5e4392809a639b996d4d448c5a466c75a1a7ea79",
    "kev4/predictions.jsonl": "f77ddb736277ac58c4654db18ace331154c275ffa40193d1bccbd8b83e546a11",
}


def check(ok, message):
    if not ok:
        raise ValueError(message)


def ww(path):
    with path.open("rb") as stream:
        return [r for r in map(json.loads, stream) if r["dataset"] == "Who&When"]


def write(path, rows):
    path.write_bytes(b"".join(native.dump(r).encode() + b"\n" for r in rows))


def identity(shard):
    return {k: v for k, v in shard["identity"].items() if k not in {"host", "gpus", "physical_gpus"}}


def order(q):
    ids = tuple(c["id"] for c in q["candidates"])
    return ids


def menus(ids, gold):
    for n in (0, 1, 2):
        for drop in combinations([i for i in ids if i not in gold], n):
            yield drop, tuple(i for i in ids if i not in drop)


def validate(r):
    check(r["model"] == "Kev-4B" and r["dataset"] == "Who&When", "Wrong archive")
    check(r["tokens"] > 512 and r["physical_batch"] == 1, "Not native singleton")
    check(len(r["logits"]) == len(r["order"]) >= 2, "Incomplete logits")
    check(r["prediction"] == r["order"][r["logits"].index(max(r["logits"]))], "Bad argmax")


def prepare():
    check(native.sha(native.__file__) == RUNNER_SHA, "Runner changed")
    for file, digest in PINNED.items():
        check(native.sha(SCALE / file) == digest, "Changed scale file " + file)
    qs = ww(SCALE / "questions.jsonl")
    labels = {r["qid"]: r["gold"] for r in ww(SCALE / "labels.jsonl")}
    check(len(qs) == len(labels) == len({q["qid"] for q in qs}) == 134, "Incomplete panel")
    base = json.loads((SCALE / "kev4/setup.json").read_bytes())
    expected = identity(base["shards"][0])
    cache, provenance, audits = {}, {}, {}
    for name in CACHES:
        path = RESULTS / name
        setup = json.loads((path / "setup.json").read_bytes())
        complete = json.loads((path / "complete.json").read_bytes())
        check(setup["runner_sha256"] == RUNNER_SHA and setup["shards"], "Unexpected cache")
        for sh in setup["shards"]:
            check(sh["runner_sha256"] == RUNNER_SHA and identity(sh) == expected, "Identity drift")
        digest = native.sha(path / "predictions.jsonl")
        check(complete["predictions_sha256"] == digest, "Cache changed")
        rows = ww(path / "predictions.jsonl")
        if name == CACHES[0]:
            panel = []
            originals = {native.rkey(r): r for r in rows}
            for q in qs:
                ids, gold = order(q), labels[q["qid"]]
                check(ids == tuple(q["views"][0]["order"]) == tuple(sorted(ids)), "Original order")
                check(len(gold) == 1 and set(gold) <= set(ids), "Unexpected label")
                r = originals[*native.qkey(q), ids]
                validate(r)
                if r["prediction"] in gold:
                    panel.append(q)
            requests = {(*native.qkey(q), kept): drop for q in panel
                        for drop, kept in menus(order(q), labels[q["qid"]])}
            check(len(panel) == 26 and Counter(map(len, requests.values())) == {0:26, 1:206, 2:830},
                  "Panel differs from initial-hit census")
        overlaps = added = 0
        for r in rows:
            k = native.rkey(r)
            if k not in requests:
                continue
            validate(r)
            if k in cache:
                check(cache[k] == r, "Disagreeing cache entries " + str(k))
                overlaps += 1
            else:
                cache[k], provenance[k] = r, name
                added += 1
        audits[name] = dict(predictions_sha256=digest, reused=added, identical_overlaps=overlaps)
    # Only menu orders reach the model. Gold, prior winners and scores stay on the scoring host.
    plan, traces = [], []
    for q in panel:
        views = []
        for i, (drop, kept) in enumerate(menus(order(q), labels[q["qid"]])):
            k = (*native.qkey(q), kept)
            ref = cache.get(k)
            views.append(dict(order=kept, index=i, arm="cached" if ref else "missing",
                              sha256=ref["input_ids_sha256"] if ref else None))
        plan.append(dict(q, views=views))
        traces.append(dict(qid=q["qid"], group=q["group"], gold=labels[q["qid"]], order=order(q)))
    OUT.mkdir(parents=True, exist_ok=True)
    extra = [dict(q, views=[dict(order=order(q), index=0, arm="original",
                                  sha256=originals[*native.qkey(q), order(q)]["input_ids_sha256"])])
             for q in qs if q["qid"] not in {t["qid"] for t in traces}]
    for fn, items in [("plan.jsonl", plan), ("panel.jsonl", traces), ("extra_originals.jsonl", extra),
                      ("cache.jsonl", [dict(cache[k], source=provenance[k]) for k in sorted(cache)])]:
        write(OUT / fn, items)
    by_length = sorted((cache[k] for k in requests if k in cache), key=lambda r: r["tokens"])
    probes = [by_length[0], by_length[len(by_length)//2], by_length[-1]]
    smoke_hash = hashlib.sha256(b"".join(native.dump(r).encode()+b"\n" for r in probes)).hexdigest()
    meta = dict(pinned=PINNED, identity=expected, runner_sha256=RUNNER_SHA, caches=audits,
                smoke_sha256=smoke_hash,
                panel=len(panel), groups=len({q["group"] for q in panel}),
                requests=len(requests), cached=len(cache), missing=len(requests)-len(cache),
                hashes={f: native.sha(OUT / f) for f in
                        ["plan.jsonl", "panel.jsonl", "cache.jsonl", "extra_originals.jsonl"]})
    native.write_json(OUT / "manifest.json", meta)
    print({k: v for k, v in meta.items() if k not in ("pinned", "identity", "caches", "runner_sha256")})
    print([(k, v["reused"], v["identical_overlaps"]) for k, v in audits.items()])


if __name__ == "__main__":
    prepare()
