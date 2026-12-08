"""Freeze project-new multiple choice panels, original Who&When, and archived replay anchors."""
import argparse
from collections import Counter
import json
from pathlib import Path
import subprocess

from choice_response_data import INSTRUCTION, ROOT, aqua_rows, as_jsonl, frozen_write, norm, rows, sha
from kev4b_aqua_depth_data import HISTORY_ROOTS, ID as MATH_ID, issue
from kev4b_aqua_depth_schedule import digest as ring_key, menus
from kev4b_csqa_duels_data import ID as CS_ID, LexicalIndex, sources as cs_sources
from kev4b_invariance_replication_data import number_template
from kev4b_probability_data import training_rows
from kev4b_signal_newdata import CACHE, candidates, words


OUT = ROOT/"results/kev_scale_stability_20261203"
HISTORICAL = ROOT/"results/kev4b_aqua_depth_20261202"
WHO_SOURCE = ROOT/"results/kev_original_8k_deletion"
SEED = "kev-scale-menu-stability-fresh-v1-20261203"
AQUA, CS, WHO = "AQuA-RAT", "CommonsenseQA", "Who&When"


def rank(ds, qid, purpose="formal"):
    return sha(json.dumps([SEED, purpose, ds, qid], separators=(",", ":")).encode())


def emit(name, value):
    return frozen_write(OUT/name, (json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n").encode())


def make_views(dataset, qid, ids, anchor=False):
    n = len(ids)
    if dataset == WHO:
        assert 4 <= n <= 20
        ring = sorted(ids, key=lambda c:ring_key(dataset,qid,"deletion",c))
        cycle = ids[::-1]
        schedule = {"original":ids, "reorder":[cycle[i:]+cycle[:i] for i in range(n)]}
        for arm, size in (("single", n-1), ("double", n-2), ("pair", 2)):
            schedule[arm] = []
            for i in range(n):
                selected = set((ring+ring)[i:i+size])
                schedule[arm].append([c for c in ids if c in selected])
    else:
        assert ids == list("ABCDE")
        schedule = menus(dataset, qid)
    result = [dict(arm="original", index=0, order=ids)]
    if not anchor:
        result.append(dict(arm="reverse", index=0, order=ids[::-1]))
    for arm in ("reorder","single","double","pair"):
        orders = schedule[arm]
        size = {"reorder":n, "single":n-1, "double":n-2, "pair":2}[arm]
        assert len({tuple(o) for o in orders}) == n
        assert Counter(c for o in orders for c in o) == dict.fromkeys(ids, size)
        for i, order in enumerate(orders):
            assert len(order) == len(set(order)) == size
            if arm != "reorder":
                assert order == [c for c in ids if c in order]
            result.append(dict(arm=arm, index=i, order=order))
    for i in range(n):
        assert set(schedule["reorder"][j][i] for j in range(n)) == set(ids)
        assert set(schedule["pair"][i]) <= set(schedule["double"][i]) <= set(schedule["single"][i])
    return result


def public(q, wave, anchor=False):
    r = {f:q[f] for f in ("dataset","qid","group","evidence","instruction","question_id","candidates","source_split")}
    return dict(r, wave=wave, views=make_views(r["dataset"],r["qid"],[c["id"] for c in r["candidates"]], anchor))


def anchors():
    src = HISTORICAL/"test_inputs.jsonl"
    audit = json.loads((HISTORICAL/"test/bundle_audit.json").read_bytes())
    assert sha(src.read_bytes()) == audit["input_sha256"]
    selected = sorted(rows(src), key=lambda q:rank(AQUA,q["qid"],"anchor"))[:32]
    qs = [public(q, "anchor", True) for q in selected]
    input_hash = frozen_write(OUT/"anchor_questions.jsonl", as_jsonl(qs))
    path = HISTORICAL/"test_bundles.jsonl"
    assert sha(path.read_bytes()) == audit["bundles_sha256"]
    wanted = {q["qid"] for q in selected}
    bundles = {q["qid"]:q for q in rows(path) if q["qid"] in wanted}
    refs = []
    for q in qs:
        b = bundles[q["qid"]]
        for view in q["views"]:
            arm, j, order = view["arm"], view["index"], view["order"]
            r = b[arm] if arm == "original" else b[arm][j]
            assert r["order"] == order == r["display"]
            refs.append(dict(dataset=AQUA, qid=q["qid"], **view, logits=r["logits"],
                             prediction=order[r["logits"].index(max(r["logits"]))], tokens=r["tokens"],
                             input_ids_sha256=r["input_ids_sha256"]))
    assert len(qs) == 32 and len(refs) == 32*21
    ref_hash = frozen_write(OUT/"anchor_archive.jsonl", as_jsonl(refs))
    return dict(questions=32, physical_menus=len(refs), questions_sha256=input_hash, archive_sha256=ref_hash,
                original_inputs_sha256=audit["input_sha256"], original_bundles_sha256=audit["bundles_sha256"],
                source="kev4b_aqua_depth_20261202/test. First 32 historical qids by independent fixed hash, all 21 "
                       "original-protocol menus. Historical predictions plus encoding hashes stored away from public inputs.")


def history(cs_all):
    snapshot = OUT/"history_snapshot.json"
    if snapshot.is_file():
        return json.loads(snapshot.read_bytes())
    patterns = ["*.json","*.jsonl","*.csv","*.tsv","!results/"+OUT.name+"/**",
                "!data/processed/kev_mcq_deletion/validation_eligible.jsonl"]
    rg = ["rg","--hidden","--no-ignore",*[x for p in patterns for x in ("-g",p)]]
    total = len(subprocess.check_output([*rg,"--files",*HISTORY_ROOTS],cwd=ROOT).splitlines())
    paths = subprocess.check_output([*rg,"-l",r"train:[0-9]+|\b[a-f0-9]{32}(_1)?\b",*HISTORY_ROOTS],
                                    cwd=ROOT).decode().splitlines()
    maths, commons, files = set(), set(), {}
    official = {k.encode() for k in cs_all}
    for rel in sorted(paths):
        p = ROOT/rel
        raw = p.read_bytes()
        a = {"train:"+v.decode() for v in MATH_ID.findall(raw)}
        c = {v.decode() for v in set(CS_ID.findall(raw)) & official}
        if a or c:
            files[p.relative_to(ROOT).as_posix()] = dict(sha256=sha(raw), aqua=len(a), csqa=len(c))
            maths.update(a)
            commons.update(c)
    hist = dict(roots=HISTORY_ROOTS, globs=patterns, files_scanned=total, matching_files=files,
                aqua_ids=sorted(maths), commons_ids=sorted(commons))
    emit(snapshot.name,hist)
    return hist


def fresh(ds, bank, gold, protected, blocked):
    # Inputs to filtering and ordering contain no official keys or previous model decisions.
    assert all(set(q) == {"question","choices"} for q in bank.values())
    stem_index, template_index = LexicalIndex(), LexicalIndex()
    for stem in protected:
        stem_index.add(words(stem))
        if ds == AQUA:
            template_index.add(number_template(stem))
    initial_stems, initial_templates = len(stem_index.stems),len(template_index.stems)
    ids, excluded, qs, keys = set(blocked), Counter(), [], []
    for k in sorted(bank, key=lambda k:rank(ds,k)):
        q = bank[k]
        family = k[:32] if ds == CS else k
        w = words(q["question"])
        reason = "historical ID/family" if family in ids else issue(q) or stem_index.reason(w)
        if ds == AQUA and not reason:
            t = number_template(q["question"])
            problem = template_index.reason(t)
            if problem:
                reason = "number template: " + problem
        if reason:
            excluded[reason] += 1
            continue
        wave = "confirm" if len(qs) < 160 else "reserve"
        x = dict(dataset=ds,qid=k,group=ds+":"+sha(norm(q["question"]).encode()),evidence=q["question"],
                 question_id="answer",instruction=INSTRUCTION,source_split="train",
                 candidates=[dict(id=c["label"],text=c["text"]) for c in q["choices"]])
        qs.append(public(x,wave))
        stem_index.add(w)
        if ds == AQUA:
            template_index.add(t)
        ids.add(family)
        if len(qs) == 320:
            break
    assert len(qs) == 320 and not {q["qid"] for q in qs} & blocked
    for q in qs:
        k = q["qid"]
        assert gold[k] in "ABCDE" and len(gold[k]) == 1
        keys.append(dict(dataset=ds,qid=k,gold=[gold[k]]))
    return qs,keys,dict(source_split="train", size=320, waves={"confirm":160,"reserve":160},
                        excluded_among_screened=dict(excluded), blocked_ids=len(blocked),
                        protected_unique_stems=initial_stems, protected_unique_number_templates=initial_templates)


def who():
    src = WHO_SOURCE/"pilot_inputs.jsonl"
    lab = WHO_SOURCE/"pilot_labels.jsonl"
    manifest = json.loads((WHO_SOURCE/"completed.json").read_bytes())
    assert manifest["inputs_sha256"] == sha(src.read_bytes()) and manifest["labels_sha256"] == sha(lab.read_bytes())
    labels = {r["id"]:r for r in rows(lab)}
    qs, ks = [], []
    for r in rows(src):
        y = labels[r["id"]]
        x = dict(dataset=WHO,qid=r["id"],group=y["group_id"],evidence=r["state"],instruction=r["instructions"],
                 question_id=r["question_id"],source_split="archived_original_8k",
                 candidates=[dict(id=k,text=v) for k,v in r["criteria"].items()])
        assert r["dataset"] == y["dataset"] == WHO and set(y["gold_ids"]) <= r["criteria"].keys()
        qs.append(dict(public(x,"historical"),subset=y["subset"]))
        ks.append(dict(dataset=WHO,qid=r["id"],gold=y["gold_ids"]))
    assert len(qs) == 134
    return qs,ks,dict(size=len(qs), source_inputs_sha256=manifest["inputs_sha256"],
                      source_keys_sha256=manifest["labels_sha256"], groups=len({q["group"] for q in qs}),
                      candidate_counts=dict(Counter(len(q["candidates"]) for q in qs)))


def main(anchors_only=False):
    OUT.mkdir(parents=True,exist_ok=True)
    anchor = anchors()
    print("Frozen anchors", anchor["questions_sha256"],flush=True)
    if anchors_only:
        return
    cs, cs_keys, cs_info = cs_sources()
    cs_all = {**cs["train"], **cs["dev"]}
    hist = history(cs_all)
    hist_math, hist_cs = set(hist["aqua_ids"]), set(hist["commons_ids"])
    aquas, aqua_info = training_rows()
    math_bank = {q["id"]:{"question":q["question"],"choices":q["choices"]} for q in aquas}
    math_keys = {q["id"]:q["answerKey"] for q in aquas}
    del aquas
    assert hist_math <= math_bank.keys() and hist_cs <= cs_all.keys()
    devpath = CACHE/"aqua_dev_26b64ed.jsonl"
    assert sha(devpath.read_bytes()) == "4a52301d8a49ae0b286f8e697f9c5da1b109b247b825b47b4c6de34312dceec5"
    test, test_meta = candidates(AQUA)
    protected = [math_bank[k]["question"] for k in sorted(hist_math)]
    protected.extend(q["question"] for q in [*aqua_rows(devpath),*test])
    q1,l1,a1 = fresh(AQUA,math_bank,math_keys,protected,hist_math)
    cs_bank = {k:{"question":q["stem"],"choices":q["choices"]} for k,q in cs["train"].items()}
    blocked = set(hist_cs) | set(cs["dev"])
    q2,l2,a2 = fresh(CS,cs_bank,cs_keys["train"],[cs_all[k]["stem"] for k in sorted(blocked)],{k[:32] for k in blocked})
    q3,l3,a3 = who()
    qs, labels = q1+q2+q3, l1+l2+l3
    assert len({(q["dataset"],q["qid"]) for q in qs}) == len(qs) == len(labels) == 774
    question_sha = frozen_write(OUT/"questions.jsonl",as_jsonl(qs))
    key_sha = frozen_write(OUT/"labels.jsonl",as_jsonl(labels))
    for ds,meta,group in ((AQUA,a1,q1),(CS,a2,q2),(WHO,a3,q3)):
        meta["logical_views"] = sum(len(q["views"]) for q in group)
        meta["distinct_menus"] = sum(len({tuple(v["order"]) for v in q["views"]}) for q in group)
    emit("manifest.json",dict(seed=SEED,questions_sha256=question_sha, labels_sha256=key_sha,
        history_snapshot_sha256=sha((OUT/"history_snapshot.json").read_bytes()),
        samples={AQUA:a1,CS:a2,WHO:a3},anchor=anchor,source_aqua_train=aqua_info,source_aqua_test=test_meta,
        source_csqa=cs_info,selection="Hash sort within official train; take first 320 after checking historical IDs, "
        "normalized lexical duplicates, single-token near duplicates and four-word Jaccard >=0.85. Additional "
        "numeric-template checks on AQuA. All AQuA dev/test and CSQA dev protected. No sampling on outcomes. "
        "Historical Who&When has repeated source-query groups. Source pretraining exposure is unknown.",
        views="Stable content identifiers and literal descriptions. Natural tasks use legacy matched-depth menus; "
        "Who&When uses rotations of reverse and contiguous windows from the deterministic deletion ring, "
        "shown in canonical relative order. Repeated physical menus retain all analysis labels.",
        source_scripts={p.name:sha(p.read_bytes()) for p in [Path(__file__),*[ROOT/"scripts"/n for n in (
            "kev4b_aqua_depth_schedule.py","kev4b_aqua_depth_data.py","kev4b_csqa_duels_data.py",
            "kev4b_invariance_replication_data.py")]]}))
    print("Frozen formal",question_sha, {ds:m["distinct_menus"] for ds,m in ((AQUA,a1),(CS,a2),(WHO,a3))}, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--anchors-only",action="store_true")
    main(parser.parse_args().anchors_only)
