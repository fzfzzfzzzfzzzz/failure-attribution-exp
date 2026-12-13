"""Map released FAMAS action clusters to the frozen original Who&When 8K panel."""
import argparse
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SAMPLE = ROOT / "results/kev_original_8k_deletion/sample.jsonl"
OUT = ROOT / "results/pruning_literature_20261211/famas"
REVISION = "9e4fd182abcb0626e77f7c61f627c6c9430f4c78"
FORMULA = "kulczynski2_0.9_1_1"
SOURCE_HASH = "918a1060e663c7071b116905568170bd4e621c3c105c3121c7c1feffc528968f"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check_archive(archive):
    paths = [p for d in ["data/trajectories", "code/spectrum", "code/common"]
             for p in (archive/d).rglob("*") if p.is_file() and "__pycache__" not in p.parts]
    h = hashlib.sha256()
    for p in sorted(paths, key=lambda path: path.relative_to(archive).as_posix()):
        rel = p.relative_to(archive).as_posix()
        h.update(f"{rel} {sha(p)}\n".encode())
    if h.hexdigest() != SOURCE_HASH:
        raise ValueError(f"Unexpected FAMAS inputs for revision {REVISION}; use the unmodified source archive.")


def records(path):
    with path.open(encoding="utf-8-sig") as f:
        return [json.loads(s) for s in f if s.strip()]


def norm(text):
    return " ".join(text.split())


def triple(row):
    return row["agent"], row["action"], row["state"]


def read_scores(path):
    values = {}
    for line in path.read_text(encoding="utf8").splitlines():
        serialized, score, rank = line.rsplit(" $$$### ", 2)
        key = triple(json.loads(serialized))
        assert key not in values
        values[key] = float(score), int(rank)
    return values


def align(sample, archive, resultdir, raw_histories):
    tid = sample["id"]
    hand = sample["subset"] == "handcrafted"
    source_id = int(tid.rsplit("-", 1)[1])
    subset = "Hand-Crafted" if hand else "Algorithm-Generated"
    who_file = ROOT / "vendor/who_when/Who&When" / subset / f"{source_id}.json"
    who = json.loads(who_file.read_bytes())
    # Use only public task identity and messages before freezing the rankings.
    query_id = str(who["question_ID"]) if hand else str(source_id)
    dirs = [d for d in raw_histories if d.name == query_id and
            (not d.parent.name.startswith("algorithmgenerated")) == hand]
    candidate_ids = sample["candidate_ids"]
    base = dict(trace_id=tid, subset=sample["subset"], candidates=candidate_ids, source_file_sha256=sha(who_file))
    original = [norm(turn["content"]) for turn in who["history"]]
    if not dirs:
        assert all(original != texts for texts in raw_histories.values())
        return dict(base, status="absent", shortlist=None)
    folder, = dirs
    raw = raw_histories[folder]
    cluster_file = folder / "llm_cluster/20.jsonl"
    clusters = records(cluster_file)
    assert len(raw) == len(clusters) and [v["index"] for v in clusters] == list(range(len(raw)))
    if hand:
        indices = []
        for content in raw:
            hits = [i for i, entry in enumerate(original) if entry == content]
            i, = hits
            indices.append(i)
        assert indices == sorted(set(indices))
    else:
        assert raw == original
        indices = list(range(len(raw)))
    benchmark = "hand_crafted" if hand else "algorithm_generated"
    resultfile = resultdir / benchmark / folder.name / FORMULA / "20.result"
    native = read_scores(resultfile)
    scored = []
    all_seen = set()
    for position, (i, cluster) in enumerate(zip(indices, clusters)):
        if not position and folder.parent.name != "algorithmgenerated_plan":
            continue
        if cluster["agent"] == "Computer_terminal":
            continue
        key = triple(cluster)
        all_seen.add(key)
        sid = f"s{i+1:04}"
        if sid in candidate_ids:
            score, rank = native[key]
            scored.append(dict(step_id=sid, original_zero_based_index=i, famas_index=position,
                               agent=key[0], action=key[1], state=key[2], score=score, cluster_rank=rank))
    assert all_seen == set(native) and scored
    # Rows are chronological. Stable sort breaks ties by original step for fixed-K comparison.
    order = sorted(scored, key=lambda r: r["cluster_rank"])
    shortlists = {}
    for k in (1, 2, 3):
        cutoff = order[min(k, len(order))-1]["cluster_rank"]
        with_ties = {r["step_id"] for r in order if r["cluster_rank"] <= cutoff}
        shortlists[str(k)] = dict(tie_inclusive=[s for s in candidate_ids if s in with_ties],
                                  fixed_chronological=[r["step_id"] for r in order[:k]])
    scored_ids = {r["step_id"] for r in scored}
    return dict(base, status="matched", archive_path=folder.relative_to(archive).as_posix(),
                alignment="unique_content_subsequence" if hand else "full_content_in_order",
                raw_sha256=sha(folder/"jsonl/20.jsonl"), cluster_sha256=sha(cluster_file),
                result_sha256=sha(resultfile), scored=scored,
                unscored=[s for s in candidate_ids if s not in scored_ids], shortlist=shortlists)


def evaluate(public, output):
    labels = {r["trace_id"]: set(r["gold_step_ids"]) for r in records(ROOT/"data/private_labels/labels.jsonl")}
    summary = Counter()
    shortlists = {k: Counter() for k in (1, 2, 3)}
    with output.open("w", newline="", encoding="utf8") as f:
        columns = ["trace_id", "status", "candidate_count", "gold", "scored_count", "gold_scored",
                   "top3_including_ties", "gold_in_top3_including_ties", "gold_in_fixed_top3"]
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        for p in public:
            tid = p["trace_id"]
            gold, = labels[tid]
            row = dict(trace_id=tid, status=p["status"], candidate_count=len(p["candidates"]), gold=gold)
            summary["panel_size"] += 1
            if p["status"] == "matched":
                steps = p["scored"]
                covered = gold in {v["step_id"] for v in steps}
                summary["matched"] += 1
                summary["matched_"+p["subset"]] += 1
                summary["matched_original_candidates"] += len(p["candidates"])
                summary["matched_scored_candidates"] += len(steps)
                summary["gold_scored"] += covered
                summary["traces_with_repeated_cluster"] += len(set(triple(v) for v in steps)) < len(steps)
                for k in shortlists:
                    v = p["shortlist"][str(k)]
                    counts = shortlists[k]
                    counts["sum_pool_size"] += len(v["tie_inclusive"])
                    counts["traces_over_k"] += len(v["tie_inclusive"]) > k
                    counts["gold_in_tie_inclusive"] += gold in v["tie_inclusive"]
                    counts["gold_in_fixed_chronological"] += gold in v["fixed_chronological"]
                k3 = p["shortlist"]["3"]
                row.update(scored_count=len(steps), gold_scored=covered, top3_including_ties=" ".join(k3["tie_inclusive"]),
                           gold_in_top3_including_ties=gold in k3["tie_inclusive"],
                           gold_in_fixed_top3=gold in k3["fixed_chronological"])
            writer.writerow(row)
    return dict(summary, top_k=shortlists)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--archive", type=Path, required=True, help="Extracted or checked out FAMAS fixed revision.")
    cli.add_argument("--results", type=Path, required=True, help="Output of the author's spectrum pipeline.")
    cli.add_argument("--out", type=Path, default=OUT)
    args = cli.parse_args()
    check_archive(args.archive)
    args.out.mkdir(parents=True, exist_ok=True)
    snapshots = sorted(args.archive.glob("data/trajectories/*/*/jsonl/20.jsonl"))
    histories = {f.parent.parent: [norm(r["content"]) for r in records(f)] for f in snapshots}
    rows = [align(s, args.archive, args.results, histories) for s in records(SAMPLE)]
    out = args.out/"shortlists.jsonl"
    out.write_bytes(b"".join((json.dumps(v, ensure_ascii=False, separators=(",", ":"))+"\n").encode() for v in rows))
    numbers = evaluate(records(out), args.out/"coverage.csv")
    info = dict(commit=REVISION, archive_input_sha256=SOURCE_HASH, formula=FORMULA,
                archive_originals=len(histories), sample_sha256=sha(SAMPLE),
                shortlist_sha256=sha(out), source_sha256={p: sha(args.archive/p) for p in
                ["code/spectrum/sbfl_martix.py", "code/spectrum/failure_attribution.py",
                 "code/spectrum/config/formula.json", "code/spectrum/formulas.py"]}, **numbers)
    (args.out/"summary.json").write_text(json.dumps(info, indent=2)+"\n", encoding="utf8")
    print(json.dumps(numbers))


if __name__ == "__main__":
    main()
