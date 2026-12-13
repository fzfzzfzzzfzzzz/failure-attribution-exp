"""Project already frozen P3 prompts into the D schema. Offline only.

Use only pro/<split>/inputs.jsonl for inference. Supervision is written
separately and must stay out of feature extraction and blind prediction.
"""
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import re
import unicodedata

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OUT = HERE / "pro"
DATA = ROOT / "data"
D = ROOT / "results/pruning_abcd_20261213/D"
SPLITS = ("train", "dev", "test", "framework_holdout")
TAIL = '\n\nProvide a concise, precise answer. State your final answer on the last line, prefixed with "FINAL ANSWER: "'
UUID = re.compile(r"[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12}")


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def digest(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True,
                                      separators=(",", ":")).encode()).hexdigest()


def read(p):
    return [json.loads(line) for line in p.read_bytes().splitlines()]


def save(p, contents):
    p.parent.mkdir(exist_ok=True, parents=True)
    if p.exists():
        if p.read_bytes() != contents:
            raise ValueError(f"Refusing to overwrite changed archive {p}")
    else:
        with p.open("xb") as f:
            f.write(contents)
    return sha(p)


def write(p, items):
    return save(p, b"".join((json.dumps(row, ensure_ascii=False, separators=(",", ":"))+"\n").encode()
                             for row in items))


def public(x):
    qid = x["trace_id"]
    p = DATA/"processed/p3_formal_v1"/x["split"]/f"{qid}.json"
    obj = json.loads(p.read_bytes())
    # Existing scripts/p2_common.py body_hash is order-sensitive and uses default spacing.
    assert hashlib.sha256(json.dumps(obj, ensure_ascii=False).encode()).hexdigest() == x["request_sha256"], qid
    assert set(obj) == {"model","state","questions"} and list(obj["questions"]) == ["decisive_step"]
    q = obj["questions"]["decisive_step"]
    assert set(q) == {"type","instructions","criteria"} and q["type"] == "choice"
    assert list(q["criteria"]) == x["candidate_order"] and len(q["criteria"]) == x["candidate_count"]
    assert x["prompt_version"] == "v3" and x["input_tokens"] <= 8192
    return {"qid":qid, "state":obj["state"], "question_id":"decisive_step",
            "instruction":q["instructions"], "menu":q["criteria"]}


def normalize(query):
    query = unicodedata.normalize("NFKC", query.strip().removesuffix(TAIL)).casefold()
    words = re.findall(r"\w+", query)
    assert words
    return (" ".join(words), {" ".join(words[i:i+5]) for i in range(max(1,len(words)-4))},
            set(UUID.findall(query)))


def check_pairs(splits, traces, audit):
    """Match normalized text, UUID or 5-gram Jaccard >= .8. Record all cross-panel matches."""
    terms, uuids, group, exact = (defaultdict(set) for _ in range(4))
    seen = {}
    review = []
    excluded = defaultdict(set)
    for split in (*SPLITS, "D"):
        for qid in splits[split]:
            n, w, ids = normalize(traces[qid]["task_query"])
            g = audit[qid]["group_id"]
            candidates = set(exact[n]) | group[g]
            for x in w:
                candidates.update(terms[x])
            for x in ids:
                candidates.update(uuids[x])
            for other in sorted(candidates):
                prev, old_n, old_w, old_ids, old_g = seen[other]
                if split == prev and g == old_g:
                    continue
                if (n != old_n and not ids.intersection(old_ids) and g != old_g and
                        min(len(w),len(old_w)) < .8*max(len(w),len(old_w))):
                    continue
                j = len(w & old_w)/len(w | old_w)
                if g == old_g or n == old_n or ids & old_ids or j >= .8:
                    review.append(dict(left=other, right=qid, left_split=prev, right_split=split,
                                       same_group=g==old_g, exact=n==old_n,
                                       uuid=bool(ids & old_ids), jaccard=round(j,6)))
                    if prev != split:
                        if prev in ("train","dev"):
                            excluded[prev].add(old_g)
                        else:
                            raise ValueError(f"Unresolved holdout overlap {other}/{qid}")
            for x in w:
                terms[x].add(qid)
            for x in ids:
                uuids[x].add(qid)
            seen[qid] = (split, n, w, ids, g)
            exact[n].add(qid)
            group[g].add(qid)
    return review, excluded


def actor(v):
    v = str(v).strip()
    if re.fullmatch(r"Orchestrator\s+\((?:thought|->\s+[^)]+)\)", v, re.I):
        return "orchestrator"
    return v.casefold()


def offline_labels(ids, traces, audit, reqs, freeze):
    # Keep solely the official step IDs and the step-agent intersection. No rationales.
    labels_file = DATA/"private_labels/labels.jsonl"
    assert sha(labels_file) == sha(DATA/"private_labels/canonical-v1_labels.jsonl")
    training = DATA/"private_labels/p3_formal_v1/train1181.jsonl"
    development = DATA/"private_labels/p3_formal_v1/dev_labels.jsonl"
    assert sha(training) == freeze["train_sha256"] and sha(development) == freeze["dev_labels_sha256"]
    train_pos = {x["_meta"]["id"]:set(x["questions"]["decisive_step"]["target"]) for x in read(training)}
    dev_pos = {x["trace_id"]:set(x["gold_step_ids"]) for x in read(development)}
    labels = {}
    for line in labels_file.read_bytes().splitlines():
        qid = re.search(rb'"trace_id"\s*:\s*"([^"]+)"',line)[1].decode()
        if qid not in ids:
            continue
        s = json.loads(line)
        x, t = audit[qid], traces[qid]
        gold, agents = set(s["gold_step_ids"]), set(map(actor,s["gold_agent_ids"]))
        menu = list(reqs[qid]["menu"])
        assert gold and gold.issubset(menu) and qid not in labels, qid
        actors = {y["step_id"]:actor(y["agent_id"]) for y in t["steps"]}
        strict = [k for k in menu if k in gold and actors[k] in agents]
        assert strict and (qid not in train_pos or set(strict)==train_pos[qid])
        assert qid not in dev_pos or gold == dev_pos[qid]
        labels[qid] = dict(qid=qid, group=x["group_id"], gold=[k for k in menu if k in gold],
                           framework=x["subset"],benchmark=t["metadata_public"]["source_benchmark"],
                           truncated=x["truncated"],strict_gold=strict)
    assert ids == set(labels)
    return labels, sha(labels_file)


def main():
    fpath = DATA/"splits/p3_formal_v1_freeze.json"
    freeze = json.loads(fpath.read_bytes())
    original = DATA/"splits/frozen_manifest.json"
    assert sha(original)==freeze["original_manifest_sha256"]
    source = json.loads(original.read_bytes())
    groups = read(DATA/"splits/groups.jsonl")
    assert digest(groups) == source["groups_hash"]
    gids = {x["trace_id"]:x["group_id"] for x in groups}
    a = read(ROOT/"results/p3_formal_v1/input_audit.jsonl")
    assert digest(a)==freeze["input_audit_hash"]
    audit = {x["trace_id"]:x for x in a}
    assert len(a)==len(audit)==1916
    splits = {s:freeze["splits"][s] for s in SPLITS}
    assert list(map(len,splits.values()))==[1181,140,132,279]
    for s in SPLITS:
        assert [x["trace_id"] for x in a if x["split"]==s] == splits[s]
        assert all(audit[q]["group_id"]==gids[q] for q in splits[s])
    frozen_d = json.loads((D/"freeze.json").read_bytes())
    assert sha(D/"inputs.jsonl")==frozen_d["inputs_sha256"]
    d = read(D/"inputs.jsonl")
    splits["D"] = [r["qid"] for r in d]
    assert len(set(splits["D"]))==len(d)==134
    all_traces = read(DATA/"processed/traces.jsonl")
    assert digest(all_traces)==source["public_hash"]
    traces = {x["trace_id"]:x for x in all_traces if x["trace_id"] in audit}
    with ThreadPoolExecutor(max_workers=8) as pool:
        reqs = {r["qid"]:r for r in pool.map(public,a)}
    for r in d:
        assert reqs[r["qid"]]=={k:v for k,v in r.items() if k!="short"}
        assert list(reqs[r["qid"]]["menu"])==list(r["menu"])
    review, excluded = check_pairs(splits,traces,audit)
    clean = {s:[q for q in splits[s] if audit[q]["group_id"] not in excluded[s]] for s in SPLITS}
    selected = set().union(*clean.values())
    assert len(selected)==sum(map(len,clean.values()))
    labels, label_hash = offline_labels(selected,traces,audit,reqs,freeze)
    summary = dict(source_freeze_sha256=sha(fpath), audit_hash=digest(a), source_public_hash=source["public_hash"],
                   canonical_labels_sha256=label_hash,D_sha256=frozen_d["inputs_sha256"],D_verified=len(d),
                   matching="NFKC casefold and remove fixed concise-answer suffix. Exact word sequence, shared group, UUID, or five-word Jaccard >=0.8. Remove train/dev groups on cross-panel match only.",
                   duplicates=write(OUT/"review.jsonl",review), excluded={}, partitions={})
    print("overlap", Counter((x["left_split"],x["right_split"]) for x in review))
    for s in SPLITS:
        ids = clean[s]
        meta = dict(n=len(ids), groups=len(set(labels[q]["group"] for q in ids)),
                    original=len(splits[s]), removed_groups=len(excluded[s]),
                    compressed=sum(labels[q]["truncated"] for q in ids),
                    candidates=sum(audit[q]["candidate_count"] for q in ids),
                    frameworks=dict(Counter(labels[q]["framework"] for q in ids)))
        if s in ("train","dev"):
            meta["benchmark_vs_strict_differ"] = sum(labels[q]["gold"]!=labels[q]["strict_gold"] for q in ids)
            meta["first_hit"] = sum(audit[q]["candidate_order"][0] in labels[q]["gold"] for q in ids)
            meta["last_hit"] = sum(audit[q]["candidate_order"][-1] in labels[q]["gold"] for q in ids)
        print(s,meta)
        meta["inputs_sha256"] = write(OUT/s/"inputs.jsonl",[reqs[q] for q in ids])
        meta["labels_sha256"] = write(OUT/s/"labels.jsonl",[labels[q] for q in ids])
        summary["excluded"][s] = sorted(set(splits[s])-set(ids))
        summary["partitions"][s] = meta
    save(OUT/"manifest.json",(json.dumps(summary,ensure_ascii=False,indent=2)+"\n").encode())


if __name__=="__main__":
    main()
