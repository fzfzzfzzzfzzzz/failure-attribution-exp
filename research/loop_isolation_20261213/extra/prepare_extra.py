"""Freeze disjoint, previously compressed WW prompts from P3 using public data only.

Only inputs.jsonl is for inference. All optional exports under local/ stay
offline. The two exports are independent and neither computes any score.
"""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import re
import sys

OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(OUT.parent))
from prepare_pro import (D, DATA, HERE, ROOT, SPLITS, digest, normalize, public,
                         read, save, sha, write)


def sources():
    frozen = HERE / "frozen"
    protocol = json.loads((frozen / "protocol.json").read_bytes())
    assert sha(frozen / "inputs.jsonl") == protocol["inputs"]
    assert sha(HERE / "pro/manifest.json") == protocol["pro_manifest"]
    pro = json.loads((HERE / "pro/manifest.json").read_bytes())
    assert sha(D / "inputs.jsonl") == protocol["D"] == pro["D_sha256"]
    path = DATA / "splits/p3_formal_v1_freeze.json"
    assert sha(path) == pro["source_freeze_sha256"]
    freeze = json.loads(path.read_bytes())
    records = read(ROOT / "results/p3_formal_v1/input_audit.jsonl")
    assert digest(records) == freeze["input_audit_hash"] == pro["audit_hash"]
    audit = {r["trace_id"]: r for r in records}
    assert len(audit) == len(records) == 1916
    traces = read(DATA / "processed/traces.jsonl")
    assert digest(traces) == pro["source_public_hash"]
    normalized = {t["trace_id"]: normalize(t["task_query"]) for t in traces if t["trace_id"] in audit}
    assert set(normalized) == set(audit)

    seen = {x["qid"]: x["split"] for x in read(frozen / "inputs.jsonl")}
    assert len(seen) == protocol["n"] and Counter(seen.values()) == protocol["counts"]
    for s in SPLITS:
        path = HERE / "pro" / s / "inputs.jsonl"
        assert sha(path) == pro["partitions"][s]["inputs_sha256"]
        assert {r["qid"] for r in read(path)} == {q for q in seen if seen[q] == s}
    d = {r["qid"] for r in read(D / "inputs.jsonl")}
    assert len(d) == 134 and d == {q for q in seen if seen[q] == "ww"}
    ww = freeze["splits"]["ww_locked"]
    assert ww == [q for q, r in audit.items() if r["split"] == "ww_locked"]
    assert len(ww) == len(set(ww)) == 184 and d < set(ww)
    candidates = [q for q in ww if q not in d]
    assert len(candidates) == 50 and not set(candidates).intersection(seen)
    requests = {q: dict(public(audit[q]), split="extra") for q in candidates}
    for row in requests.values():
        assert list(row["menu"]) == sorted(row["menu"]) and len(row["menu"]) >= 3
    hashes = dict(frozen_inputs=protocol["inputs"], pro_manifest=protocol["pro_manifest"],
                  D_inputs=protocol["D"], p3_freeze=pro["source_freeze_sha256"],
                  audit=pro["audit_hash"], public_traces=pro["source_public_hash"])
    return requests, audit, normalized, seen, hashes


def compare(requests, audit, normalized, seen):
    # Exhaustive comparisons, including the 50 x 49 / 2 internal pairs. No labels.
    matches, prior = [], dict(seen)
    group = {q: r["group_id"] for q, r in audit.items()}
    blocked, links = defaultdict(set), defaultdict(set)
    for q in requests:
        n, w, ids = normalized[q]
        g = group[q]
        for other, split in prior.items():
            m, v, uuids = normalized[other]
            j = len(w & v) / len(w | v)
            h = group[other]
            if g != h and n != m and ids.isdisjoint(uuids) and j < .8:
                continue
            matches.append(dict(qid=q, other=other, other_split=split, same_group=g == h,
                                exact=n == m, uuid=bool(ids & uuids), jaccard=round(j, 6)))
            if split == "extra":
                links[g].add(h)
                links[h].add(g)
            else:
                blocked[g].add(split)
        prior[q] = "extra"
    # Propagate exclusions over whole groups and across any cross-group matches.
    pending = list(blocked)
    while pending:
        g = pending.pop()
        for h in links[g]:
            if blocked[g] - blocked[h]:
                blocked[h].update(blocked[g])
                pending.append(h)
    return matches, {q: sorted(blocked[group[q]]) for q in requests}


def export_native(xs, inputs_sha256):
    """Validate native P3 provenance and reconstruct input IDs, with no model loaded."""
    from native_pro import (F_DIGEST, backend, checked, match, native_rows, p3_inputs,
                            tokenizer_for)
    info = dict(inputs_sha256=inputs_sha256, source_split="ww_locked",
                note="P3 zs_unmerged native choice; rounded probabilities. Token hashes "
                     "reconstructed locally from verified requests, not archived P3 IDs.")
    p3, audit, original = p3_inputs(info)
    rows, kernel = native_rows("ww_locked", p3, original, info)
    ck = json.loads(checked(HERE / "frozen/protocol.json", F_DIGEST))["checkpoint"]
    encode = tokenizer_for(p3, ck, info)
    predictions = []
    for x in xs:
        q = x["qid"]
        backend(rows[q]["response"], p3, ck, kernel, info)
        meta = dict(qid=q, tokens=audit[q]["input_tokens"], hash=digest(encode(x)))
        row = match(dict(x, split="ww_locked"), rows[q], audit[q], meta, encode)
        predictions.append(dict(row, split="extra"))
    info["matched"] = len(predictions)
    info["native_sha256"] = write(OUT / "local/native.jsonl", predictions)
    save(OUT / "local/native_audit.json", (json.dumps(info, indent=2)+"\n").encode())


def export_labels(xs, inputs_sha256, audit):
    """Decode only the selected WW records. As in D, WW uses the single gold step."""
    source = DATA / "private_labels/canonical-v1_labels.jsonl"
    pro = json.loads((HERE / "pro/manifest.json").read_bytes())
    assert sha(source) == pro["canonical_labels_sha256"]
    ids = {x["qid"] for x in xs}
    answers = {}
    for line in source.read_bytes().splitlines():
        q = re.search(rb'"trace_id"\s*:\s*"([^"]+)"', line)[1].decode()
        if q in ids:
            assert q not in answers and q.startswith("ww-")
            answers[q] = json.loads(line)["gold_step_ids"]
    assert set(answers) == ids
    labels = []
    for x in xs:
        q = x["qid"]
        gold = answers[q]
        assert len(gold) == 1 and gold[0] in x["menu"]
        labels.append(dict(qid=q, group=audit[q]["group_id"], gold=gold, strict_gold=gold,
                           framework=audit[q]["subset"], benchmark="Who&When",
                           truncated=audit[q]["truncated"]))
    info = dict(inputs_sha256=inputs_sha256, source_sha256=sha(source),
                labels_sha256=write(OUT / "local/labels.jsonl", labels), n=len(labels),
                note="WW step scoring only. strict_gold repeats gold for D compatibility.")
    save(OUT / "local/labels_audit.json", (json.dumps(info, indent=2)+"\n").encode())


def main():
    if not __debug__:
        raise RuntimeError("Run without -O to keep verification enabled.")
    parser = argparse.ArgumentParser(description=__doc__)
    exports = parser.add_mutually_exclusive_group()
    exports.add_argument("--native", action="store_true", help="Export historical native choices locally")
    exports.add_argument("--labels", action="store_true", help="Export selected WW labels locally")
    args = parser.parse_args()
    requests, audit, normalized, seen, hashes = sources()
    matches, excluded = compare(requests, audit, normalized, seen)
    selected = sorted((q for q in requests if not excluded[q]),
                      key=lambda q: (-len(requests[q]["state"]), q))
    assert selected and all(m["same_group"] for m in matches if m["other_split"] == "extra")
    rows = []
    for q, x in requests.items():
        r = audit[q]
        rows.append(dict(qid=q, group=r["group_id"], framework=r["subset"],
                         state_chars=len(x["state"]), candidates=r["candidate_count"],
                         truncated=r["truncated"], full_input_tokens=r["full_input_tokens"],
                         input_tokens=r["input_tokens"], step_cap_tokens=r["step_cap_tokens"],
                         request_sha256=r["request_sha256"], excluded_by=excluded[q]))

    def stats(ids):
        return dict(n=len(ids), groups=len({audit[q]["group_id"] for q in ids}),
                    compressed=sum(audit[q]["truncated"] for q in ids),
                    frameworks=Counter(audit[q]["subset"] for q in ids),
                    ranges={k: [min(audit[q][k] for q in ids), max(audit[q][k] for q in ids)]
                            for k in ("full_input_tokens", "input_tokens", "candidate_count")})

    raw = b"".join((json.dumps(requests[q], ensure_ascii=False)+"\n").encode() for q in selected)
    summary = dict(inputs_sha256=save(OUT / "inputs.jsonl", raw), source_sha256=hashes,
                   source="P3 ww_locked minus D. Retain existing P3 v3 compression and full menu.",
                   rule="Use prepare_pro.normalize on task_query. Exclude entire groups for same "
                        "group, normalized exact, common UUID, or five-word Jaccard >= 0.8. "
                        "Compare against all frozen inputs (ww = D). Retain internal replicates "
                        "within a group for paired group resampling.",
                   compared=Counter(seen.values()), before=stats(requests), after=stats(selected),
                   excluded_by={s: sum(s in reasons for reasons in excluded.values()) for s in sorted(set(seen.values()))},
                   matches=matches, records=rows)
    save(OUT / "manifest.json", (json.dumps(summary, ensure_ascii=False, indent=2)+"\n").encode())
    print(summary["after"], summary["inputs_sha256"])
    if args.native:
        export_native([requests[q] for q in selected], summary["inputs_sha256"])
    if args.labels:
        export_labels([requests[q] for q in selected], summary["inputs_sha256"], audit)


if __name__ == "__main__":
    main()
