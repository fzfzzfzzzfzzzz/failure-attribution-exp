"""Deterministic train-only five-fold split. The allocation never uses target values."""
from collections import Counter, defaultdict
import hashlib
from itertools import combinations
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "research/loop_isolation_20261213"
TRAIN = SOURCE / "pro/train"
OUT = ROOT / "results/kev_d_followup_20261213/folds"
sys.path.insert(0, str(SOURCE))
from prepare_pro import normalize

FOLDS = 5
SEED = 20261213
HEADER = "Task:\n"
SEP = "\n\nFailed execution, in chronological order:\n"


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def save(p, obj):
    raw = (json.dumps(obj, sort_keys=True, indent=2, ensure_ascii=False) + "\n").encode()
    if p.exists() and p.read_bytes() == raw:
        return
    with p.open("xb") as f:
        f.write(raw)


def rows():
    # The old metadata file also stores targets. Select only grouping and strata.
    meta = {}
    for line in (TRAIN / "labels.jsonl").read_bytes().splitlines():
        y = json.loads(line)
        q = y["qid"]
        if q in meta:
            raise ValueError(f"Duplicate train metadata {q}")
        meta[q] = (y["group"], y["framework"], y["benchmark"])
    queries = {}
    for line in (TRAIN / "inputs.jsonl").read_bytes().splitlines():
        x = json.loads(line)
        q, state = x["qid"], x["state"]
        if q in queries or not state.startswith(HEADER) or state.count(SEP) != 1:
            raise ValueError(f"Ambiguous train input {q}")
        queries[q] = normalize(state[len(HEADER):state.index(SEP)])
    if meta.keys() != queries.keys() or len(meta) != 1068:
        raise ValueError("Expected exactly the 1068 aligned training rows")
    return meta, queries


def components(meta, queries):
    parent = {g:g for g, _, _ in meta.values()}

    def find(g):
        while g != parent[g]:
            parent[g] = parent[parent[g]]
            g = parent[g]
        return g

    counts = Counter()
    links = []
    for i, j in combinations(sorted(meta), 2):
        a, b = meta[i][0], meta[j][0]
        if a == b:
            counts["same_group"] += 1
            continue
        x, grams, ids = queries[i]
        y, other, ids2 = queries[j]
        same, shared = x == y, bool(ids & ids2)
        if not (same or shared) and min(len(grams),len(other))*5 < max(len(grams),len(other))*4:
            continue
        overlap = len(grams & other)
        jaccard = overlap / (len(grams) + len(other) - overlap)
        if same or shared or jaccard >= .8:
            counts["normalized_equal"] += int(same)
            counts["uuid_match"] += int(shared)
            counts["jaccard_ge_0.8"] += int(jaccard >= .8)
            links.append(dict(left=i, right=j, exact=same, uuid=shared, jaccard=jaccard))
            u, v = sorted((find(a),find(b)))
            parent[v] = u
    groups = defaultdict(list)
    for q in sorted(meta):
        groups[find(meta[q][0])].append(q)
    evidence = dict(candidate_pairs=len(meta)*(len(meta)-1)//2,
                    same_official_group_pairs=counts["same_group"],
                    different_group_pairs_matching=len(links),
                    normalized_equal=counts["normalized_equal"], uuid_match=counts["uuid_match"],
                    jaccard_ge_08=counts["jaccard_ge_0.8"], links=links,
                    unique_normalized_questions=len({v[0] for v in queries.values()}),
                    unique_uuids=len(set().union(*(v[2] for v in queries.values()))))
    return groups, evidence


def assign(meta, groups):
    # Score the final fold histogram using integer squared deviations. Cross
    # terms with population targets are constant because every row is assigned.
    vectors = {}
    weights = {"rows": 25, "framework": 5, "benchmark": 1, "groups": 1}
    for g, members in groups.items():
        v = Counter({("rows",""):len(members), ("groups",""):1})
        for q in members:
            _, fw, bm = meta[q]
            v["framework",fw] += 1
            v["benchmark",bm] += 1
        vectors[g] = v
    best = None
    for attempt in range(32):
        def order(g):
            tie = hashlib.sha256(f"{SEED}/{attempt}/{g}".encode()).digest()
            return -len(groups[g]), tie
        bins = [Counter() for _ in range(FOLDS)]
        positions = {}
        for g in sorted(groups,key=order):
            # Quadratic objective increment. Terms in v^2 do not depend on fold.
            v = vectors[g]
            f = min(range(FOLDS), key=lambda f:sum(weights[k[0]]*bins[f][k]*x for k,x in v.items()))
            positions[g] = f
            bins[f].update(v)
        score = sum(weights[k[0]]*x*x for hist in bins for k,x in hist.items())
        if best is None or score < best[0]:
            best = score, attempt, positions
    score, attempt, positions = best
    assignment = {q:dict(cluster=g,fold=positions[g]) for g in groups for q in groups[g]}
    return assignment, dict(attempt=attempt, weights=weights, score=score)


def main():
    meta, queries = rows()
    groups, evidence = components(meta,queries)
    assignment, fit = assign(meta,groups)
    if assignment.keys() != meta.keys():
        raise ValueError("Incomplete fold coverage")
    details = []
    for f in range(FOLDS):
        valid = {q for q in assignment if assignment[q]["fold"] == f}
        train = meta.keys() - valid
        shared = {meta[q][0] for q in valid} & {meta[q][0] for q in train}
        crossing = {assignment[q]["cluster"] for q in valid} & {assignment[q]["cluster"] for q in train}
        if shared or crossing or not valid or not train:
            raise ValueError("Empty fold or cross-fold group overlap")
        details.append(dict(fold=f, train_n=len(train), valid_n=len(valid),
                            clusters=len({assignment[q]["cluster"] for q in valid}),
                            framework=dict(Counter(meta[q][1] for q in valid)),
                            benchmark=dict(Counter(meta[q][2] for q in valid)),
                            overlap_clusters=0, overlap_official_groups=0))
    if any(assignment[r["left"]]["fold"] != assignment[r["right"]]["fold"]
           for r in evidence["links"]):
        raise ValueError("Matched queries assigned to different folds")
    OUT.mkdir(exist_ok=True, parents=True)
    save(OUT / "assignment.json", assignment)
    sources = (TRAIN / "inputs.jsonl", TRAIN / "labels.jsonl", SOURCE / "prepare_pro.py", Path(__file__).resolve())
    audit = dict(n=len(meta), official_groups=len({v[0] for v in meta.values()}),
                 clusters=len(groups), max_cluster_rows=max(map(len,groups.values())),
                 component_size_histogram=dict(Counter(map(len,groups.values()))),
                 evidence=evidence, folds=details, seed=SEED, allocation=fit,
                 metadata_fields=["qid","group","framework","benchmark"],
                 targets_used=False, source_sha256={p.relative_to(ROOT).as_posix():sha(p) for p in sources},
                 assignment_sha256=sha(OUT/"assignment.json"),
                 matching="Task segment of pro/train public state only. prepare_pro.normalize then "
                          "union by official group, equal normalized words, shared UUID, or word "
                          "5-gram Jaccard >= 0.80. Cluster ID is the minimum official group ID.",
                 stratification="Largest whole components first. 32 deterministic SHA256 tie orders. "
                                "Assign to minimum weighted sum-of-squares increment, ties by fold ID, "
                                "then retain minimum overall imbalance, ties by first attempt. No scores used.")
    save(OUT/"audit.json", audit)
    print(json.dumps(dict(n=len(meta),clusters=len(groups),additional_pairs=len(evidence["links"]),
                          sizes=[d["valid_n"] for d in details],hash=audit["assignment_sha256"])))


if __name__ == "__main__":
    main()
