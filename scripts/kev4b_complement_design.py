"""Continue each archived five-edge KEV cycle with its unique complementary cycle."""
import argparse
import hashlib
from itertools import combinations
import json
from pathlib import Path

from kev4b_probability_design import OUT as PRIOR, SEED
from kev4b_signal_collect import reject_labels
from kev4b_signal_design import dump, frozen, read, rowkey, signature
from kev4b_three_design import probe, sha


OUT = PRIOR.parent / "kev4b_complement_20261202"
STAGES = ("old", "new")
VIEW_FIELDS = ("order", "display", "logits", "tokens", "processed_tokens", "forwards", "seconds")


def cycles(row, bundle):
    ids = [c["id"] for c in row["candidates"]]
    assert ids == bundle["pool"] == list("ABCDE")
    ordered = sorted(ids, key=lambda c: signature(SEED, *rowkey(row), c))
    def make(step):
        probes = []
        for i in range(5):
            pair = [ordered[i * step % 5], ordered[(i + 1) * step % 5]]
            probes.extend((probe(pair), probe(pair[::-1])))
        return probes
    original, complement = make(1), make(2)
    for p, v in zip(original, bundle["pairs"], strict=True):
        assert p["order"] == v["order"] == v["display"]
    undirected_a = {tuple(sorted(p["order"])) for p in original}
    undirected_b = {tuple(sorted(p["order"])) for p in complement}
    assert len(undirected_a) == len(undirected_b) == 5
    assert undirected_a.isdisjoint(undirected_b)
    assert undirected_a | undirected_b == set(combinations(ids, 2))
    assert len({tuple(p["order"]) for p in original + complement}) == 20
    return complement


def stage(part, action):
    old = PRIOR / part
    stage_dir = OUT / part
    stage_dir.mkdir(exist_ok=True, parents=True)
    inputs = read(old / "inputs.jsonl")
    bundles = read(PRIOR / f"{part}_bundles.jsonl")
    assert len(inputs) == len(bundles) == (424 if part == "old" else 278)
    assert len({rowkey(r) for r in inputs}) == len(inputs)
    expected = []
    for row, original in zip(inputs, bundles, strict=True):
        reject_labels(row)
        assert rowkey(row) == rowkey(original)
        expected.append(dict(dataset=row["dataset"], qid=row["qid"], probes=cycles(row, original)))
    frozen(stage_dir / "inputs.jsonl", (old / "inputs.jsonl").read_bytes())
    frozen(stage_dir / "probe_manifest.jsonl", dump(expected))
    if action == "plan":
        print(part, len(expected), "questions,", len(expected)*10, "new ordered pairs")
        return

    complete = json.loads((stage_dir / "complete.json").read_bytes())
    assert complete["responses_sha256"] == sha(stage_dir / "responses.jsonl")
    assert complete["menus"] == 10 * len(inputs)
    measured = iter(read(stage_dir / "responses.jsonl"))
    result = []
    for row, original, plan in zip(inputs, bundles, expected, strict=True):
        v = []
        evidence = hashlib.sha256(row["evidence"].encode()).hexdigest()
        for p in plan["probes"]:
            m = next(measured)
            assert rowkey(m) == rowkey(row) and m["evidence_sha256"] == evidence
            assert p["order"] == m["order"] == m["display"] == m["returned_keys"]
            assert m["probe_id"] == p["probe_id"] and m["run_id"] == complete["run_id"]
            v.append({k: m[k] for k in VIEW_FIELDS})
        keys = ("dataset", "qid", "group", "split", "source_split", "pool", "original", "permutations")
        result.append({k: original[k] for k in keys} | dict(pairs_a=original["pairs"], pairs_b=v))
    assert next(measured, None) is None
    frozen(OUT / f"{part}_bundles.jsonl", dump(result))
    print(part, len(result), "verified full round-robin bundles")


def repeat_check():
    """Compare unplanned overlaps against identical saved, pre-study two-option menus."""
    from collections import Counter
    from kev4b_three_design import cache, rows
    measured = read(OUT / "old/responses.jsonl")
    archive = {}
    for historical in STAGES:
        prior = cache(historical, rows(historical))
        assert archive.keys().isdisjoint(prior)
        archive.update(prior)
    matches = []
    for row in measured:
        previous = archive.get(rowkey(row), {}).get(row["probe_id"])
        if previous is None:
            continue
        assert row["order"] == previous["order"] == row["display"] == previous["display"]
        assert row["tokens"] == previous["tokens"] and row["processed_tokens"] == previous["processed_tokens"]
        gaps = [abs(x - y) for x, y in zip(row["logits"], previous["logits"], strict=True)]
        a, b = row["logits"]
        c, d = previous["logits"]
        matches.append((rowkey(row), row["worker"], max(gaps), (a > b) == (c > d) and (b > a) == (d > c)))
    assert len(matches) == 145
    out = dict(repeated_menus=len(matches), distinct_questions=len({m[0] for m in matches}),
               by_worker=dict(Counter(m[1] for m in matches)), max_absolute_logit_error=max(m[2] for m in matches),
               exactly_identical_logits=sum(m[2] == 0 for m in matches),
               identical_winners_including_ties=sum(m[3] for m in matches))
    frozen(OUT / "historical_repeat_check.json", (json.dumps(out, indent=2) + "\n").encode())
    print(out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("action", choices=("plan", "bundle", "repeats"))
    ap.add_argument("part", choices=STAGES, nargs="?")
    args = ap.parse_args()
    if args.action == "repeats":
        repeat_check()
    elif args.part is None:
        ap.error("plan and bundle require a stage")
    else:
        stage(args.part, args.action)
