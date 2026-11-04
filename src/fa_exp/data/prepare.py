import collections
import importlib.util
import json
import re
import unicodedata
from pathlib import Path
from ..io import digest, read_json, read_jsonl, sha256_file, write_json, write_jsonl
from .ingest import from_ww, pro_public, pro_label


def normalize_query(text):
    return " ".join(re.findall(r"\w+", unicodedata.normalize("NFKC", text).casefold()))


def shingle_set(text):
    words = normalize_query(text).split()
    return {" ".join(words[i:i+5]) for i in range(max(1, len(words)-4))}


def grouped_splits(public, locked, seed=42):
    """Exact query grouping + deterministic SimHash blocking and Jaccard merge.

    Fuzzy retrieval is approximate, explicitly recorded as a residual risk.
    Group IDs do not use labels, mode or injection metadata. The upstream release
    contains no dependable original-successful-rollout ID for every framework.
    """
    nodes = public + locked
    parent = list(range(len(nodes)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def union(a, b):
        a, b = find(a), find(b)
        if a != b:
            parent[max(a, b)] = min(a, b)

    seen, buckets = {}, collections.defaultdict(list)
    shingles, signatures, pairs = [], [], []
    for i, t in enumerate(nodes):
        query = normalize_query(t["task_query"])
        if query in seen:
            union(i, seen[query])
        else:
            seen[query] = i
        s = shingle_set(query)
        shingles.append(s)
        vector = [0]*64
        for token in sorted(s):
            h = int(digest(token)[:16], 16)
            for bit in range(64):
                vector[bit] += 1 if h & (1 << bit) else -1
        signature = sum(1 << bit for bit, v in enumerate(vector) if v >= 0)
        signatures.append(signature)
        candidates = set()
        for band in range(4):
            key = (band, (signature >> (16*band)) & 65535)
            candidates.update(buckets[key])
            buckets[key].append(i)
        for j in sorted(candidates):
            if find(i) == find(j):
                continue
            sim = len(s & shingles[j]) / max(1, len(s | shingles[j]))
            if sim >= 0.85:
                union(i, j)
                pairs.append(dict(a=nodes[i]["trace_id"], b=nodes[j]["trace_id"], jaccard=sim))
    groups = collections.defaultdict(list)
    for i, t in enumerate(nodes):
        groups[find(i)].append(t)
    assignment, records = {}, []
    for members in groups.values():
        group_id = digest(sorted(normalize_query(t["task_query"]) for t in members))
        if any(t["dataset"] == "who_when" for t in members):
            split = "quarantine_ww_overlap"
        elif any(t["subset"] == "macnet" for t in members):
            split = "framework_holdout"
        else:
            bucket = int(digest([seed, group_id])[:8], 16) % 100
            split = "train" if bucket < 80 else "dev" if bucket < 90 else "test"
        for t in members:
            if t["dataset"] == "who_when_pro":
                assignment[t["trace_id"]] = split
                records.append(dict(trace_id=t["trace_id"], group_id=group_id, split=split))
    return assignment, records, pairs


def prepare(root):
    root = Path(root)
    scorer_path = root/"vendor/whowhen_pro/whowhen_eval/score.py"
    spec = importlib.util.spec_from_file_location("official_pro_score", scorer_path)
    scorer = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(scorer)
    ww, pro, mappings, labels, raw_manifest = [], [], [], [], []
    for directory, subset in [("Hand-Crafted", "handcrafted"), ("Algorithm-Generated", "algorithm_generated")]:
        for path in sorted((root/"vendor/who_when/Who&When"/directory).glob("*.json"), key=lambda p: int(p.stem)):
            t, m, label = from_ww(read_json(path), subset, str(path.relative_to(root)).replace("\\", "/"))
            ww.append(t); mappings.extend(m); labels.append(label)
            raw_manifest.append(dict(path=str(path.relative_to(root)).replace("\\", "/"), bytes=path.stat().st_size, sha256=sha256_file(path)))
    assert collections.Counter(t["subset"] for t in ww) == {"handcrafted": 58, "algorithm_generated": 126}, "locked dataset count changed"
    raw_pro = root/"data/raw/whowhen_pro/data/text.jsonl"
    for row in read_jsonl(raw_pro):
        t, m = pro_public(row)
        label = pro_label(row, m, scorer.score)
        pro.append(t); mappings.extend(m); labels.append(label)
    assignment, group_records, near_pairs = grouped_splits(pro, ww)
    by_label = {x["trace_id"]: x for x in labels}
    splits = {s: [] for s in ["train", "dev", "test", "framework_holdout", "quarantine_ww_overlap", "auxiliary_single_agent", "invalid_mapping"]}
    for t in pro:
        label = by_label[t["trace_id"]]
        if t.get("skip_reason"):
            splits["auxiliary_single_agent"].append(t["trace_id"])
        elif not label["gold_step_ids"] or not label["gold_agent_ids"]:
            splits["invalid_mapping"].append(t["trace_id"])
        else:
            splits[assignment[t["trace_id"]]].append(t["trace_id"])
    splits["ww_locked"] = [t["trace_id"] for t in ww]
    # A frozen manifest is immutable, including on prepare-data reruns.
    frozen = dict(adapter="canonical-v1", eligibility_policy="official-pro-framework-topology-v2", seed=42, splits={k: sorted(v) for k,v in splits.items()},
                  public_hash=digest(ww+pro), groups_hash=digest(group_records),
                  ww_files=raw_manifest, sources=read_json(root/"data/raw/sources.json"))
    dest = root/"data/splits/frozen_manifest.json"
    if dest.exists() and read_json(dest) != frozen:
        raise RuntimeError("refusing to change frozen data; use a new explicitly versioned dataset directory")
    write_jsonl(root/"data/processed/traces.jsonl", ww+pro)
    write_jsonl(root/"data/processed/step_mapping.jsonl", mappings)
    write_jsonl(root/"data/private_labels/labels.jsonl", labels)
    write_jsonl(root/"data/splits/groups.jsonl", group_records)
    write_jsonl(root/"data/splits/near_duplicates.jsonl", near_pairs)
    write_json(dest, frozen)
    for split, ids in frozen["splits"].items():
        write_json(root/f"data/splits/{split}.json", ids)
    return audit(root)


def distribution(values):
    xs = sorted(values)
    if not xs:
        return None
    return dict(min=xs[0], median=xs[len(xs)//2], p95=xs[min(len(xs)-1, int(len(xs)*.95))], max=xs[-1])


def audit(root):
    root = Path(root)
    traces = list(read_jsonl(root/"data/processed/traces.jsonl"))
    labels = {r["trace_id"]: r for r in read_jsonl(root/"data/private_labels/labels.jsonl")}
    out = {}
    for dataset in ("who_when", "who_when_pro"):
        rows = [t for t in traces if t["dataset"] == dataset]
        unmapped, inconsistent = [], []
        for t in rows:
            label = labels[t["trace_id"]]
            ss = {s["step_id"]: s for s in t["steps"]}
            if not label["gold_step_ids"] or any(s not in ss for s in label["gold_step_ids"]):
                unmapped.append(t["trace_id"])
            elif not any(ss[s]["agent_id"] in label["gold_agent_ids"] for s in label["gold_step_ids"]):
                inconsistent.append(t["trace_id"])
        out[dataset] = dict(total=len(rows), subsets=dict(collections.Counter(t["subset"] for t in rows)),
            public_eligible=sum(not t.get("skip_reason") for t in rows),
            skip_reasons=dict(collections.Counter(t.get("skip_reason") for t in rows if t.get("skip_reason"))),
            unmapped_labels=unmapped, inconsistent_gold_pairs=inconsistent,
            step_counts=distribution([len(t["steps"]) for t in rows]),
            agent_counts=dict(collections.Counter(t["metadata_public"].get("num_agents",len({s["agent_id"] for s in t["steps"] if s["candidate"]})) for t in rows)),
            observed_actor_counts=dict(collections.Counter(len({s["agent_id"] for s in t["steps"] if s["candidate"]}) for t in rows)),
            benchmarks=dict(collections.Counter(t["metadata_public"]["source_benchmark"] for t in rows)),
            query_non_ascii=sum(any(ord(c)>127 for c in t["task_query"]) for t in rows),
            missing_query=sum(not t["task_query"] for t in rows),
            empty_step_content=sum(not s["content"] for t in rows for s in t["steps"]))
    out["splits"] = {k: len(v) for k,v in read_json(root/"data/splits/frozen_manifest.json")["splits"].items()}
    out["licenses"] = dict(who_when="MIT (repository LICENSE)", pro_data="CC-BY-4.0 (HF card)",
                           pro_harness="no LICENSE file at pinned revision; not redistributed", kev="Apache-2.0")
    out["split_policy"] = dict(holdout_framework="macnet", query_normalization="NFKC + casefold + word tokens",
        exact_grouping=True, near_duplicate="64-bit SimHash, four 16-bit bands; 5-word-shingle Jaccard >= 0.85",
        residual_risk="Approximate fuzzy retrieval may miss paraphrases; missing original successful-rollout IDs prevent a proof of source-disjointness.",
        ratio="80/10/10 deterministic group hash after overlap quarantine and framework holdout")
    write_json(root/"reports/data_audit.json", out)
    return out


def validate(root):
    root = Path(root)
    traces = list(read_jsonl(root/"data/processed/traces.jsonl"))
    manifest = read_json(root/"data/splits/frozen_manifest.json")
    assert digest(traces) == manifest["public_hash"]
    assert len({t["trace_id"] for t in traces}) == len(traces)
    for f in manifest["ww_files"]:
        assert sha256_file(root/f["path"]) == f["sha256"], f["path"]
    active = {k:set(v) for k,v in manifest["splits"].items()}
    for i, (k, ids) in enumerate(active.items()):
        for k2 in list(active)[i+1:]:
            assert not ids & active[k2], (k,k2)
    group_split = collections.defaultdict(set)
    for r in read_jsonl(root/"data/splits/groups.jsonl"):
        group_split[r["group_id"]].add(r["split"])
    assert all(len(s)==1 for s in group_split.values())
    assert len(active["ww_locked"]) == 184
    audit_data = audit(root)
    # Inconsistent upstream pairs are retained and disclosed, never repaired.
    assert not audit_data["who_when"]["unmapped_labels"]
    return dict(valid=True, traces=len(traces), ww_locked=184,
                upstream_inconsistent_pairs=audit_data["who_when"]["inconsistent_gold_pairs"])
