"""Freeze independent follow-up panels, reserve items and isolated scoring keys."""
from collections import Counter, defaultdict
import json
from pathlib import Path
import subprocess

from choice_response_data import INSTRUCTION, ROOT, aqua_rows, as_jsonl, frozen_write, norm, rows, sha
from kev4b_aqua_depth_data import HISTORY_ROOTS, ID as MATH_ID, issue
from kev4b_csqa_duels_data import LexicalIndex
from kev4b_invariance_replication_data import number_template
from kev4b_probability_data import training_rows
from kev4b_signal_newdata import CACHE, candidates, words


OUT = ROOT / "results/kev_menu_followup_20261204"
PRIOR = ROOT / "results/kev_scale_stability_20261203"
RECENT = ROOT / "data/processed/system_one_math_20261203"
SEED = "kev-menu-followup-20261204-v1"
AQUA, WHO = "AQuA-RAT", "Who&When"
PARTS = ("phase1", "phase2", "reserve")
SIZES = {AQUA: (96, 240, 32), WHO: (42, 72, 10)}
DEV_SHA = "4a52301d8a49ae0b286f8e697f9c5da1b109b247b825b47b4c6de34312dceec5"


def rank(*parts):
    return sha(json.dumps([SEED, *parts], ensure_ascii=False, separators=(",", ":")).encode())


def write_json(path, obj):
    return frozen_write(path, (json.dumps(obj, ensure_ascii=False, indent=2, sort_keys=True) + "\n").encode())


def views2(q):
    ids = [c["id"] for c in q["candidates"]]
    k = len(ids)
    assert k >= 4 and len(set(ids)) == k
    b = min(5, k)
    rotations = []
    for slot in range(b):
        shift = slot * k // b
        rotations.append(ids[shift:] + ids[:shift])
    ring = sorted(ids, key=lambda c: rank("deletion-ring", q["dataset"], q["qid"], c))
    mixed = rotations[:-2] + [[c for c in ids if c not in ring[:n]] for n in (1, 2)]
    return [dict(view_id=f"{arm}_{slot}", arm=arm, slot=slot, order=order)
            for arm, orders in (("repeat", [ids] * b), ("reorder", rotations), ("mixed", mixed))
            for slot, order in enumerate(orders)]


def historic_ids():
    snap = OUT / "base_history_snapshot.json"
    if snap.exists():
        return json.loads(snap.read_bytes())
    globs = ["*.json", "*.jsonl", "*.csv", "*.tsv", "!results/" + OUT.name + "/**",
             "!data/processed/kev_mcq_deletion/validation_eligible.jsonl"]
    cmd = ["rg", "--hidden", "--no-ignore", *[v for g in globs for v in ("-g", g)]]
    scanned = subprocess.check_output([*cmd, "--files", *HISTORY_ROOTS], cwd=ROOT).splitlines()
    matched = subprocess.check_output([*cmd, "-l", r"train:[0-9]+\b", *HISTORY_ROOTS], cwd=ROOT).decode().splitlines()
    ids, sources = set(), {}
    for name in sorted(matched):
        path = ROOT / name
        raw = path.read_bytes()
        found = {"train:" + v.decode() for v in MATH_ID.findall(raw)}
        if found:
            sources[path.relative_to(ROOT).as_posix()] = dict(sha256=sha(raw), unique_ids=len(found))
            ids.update(found)
    hist = dict(globs=globs, roots=HISTORY_ROOTS, scanned_files=len(scanned), sources=sources, ids=sorted(ids))
    write_json(snap, hist)
    return hist


def choose_aqua(bank, blocked, protected):
    assert all(set(q) == {"question", "choices"} for q in bank.values())
    stems, templates = LexicalIndex(), LexicalIndex()
    for stem in sorted(protected):
        stems.add(words(stem))
        templates.add(number_template(stem))
    meta = dict(protected_unique_stems=len(stems.stems), protected_unique_number_templates=len(templates.stems))
    public, excluded = [], Counter()
    for k in sorted(bank, key=lambda key: rank(AQUA, "sample", key)):
        q = bank[k]
        stem = q["question"]
        w, t = words(stem), number_template(stem)
        reason = "historical ID" if k in blocked else issue(q) or stems.reason(w)
        if not reason:
            problem = templates.reason(t)
            if problem:
                reason = "number template: " + problem
        if reason:
            excluded[reason] += 1
            continue
        public.append(dict(dataset=AQUA, qid=k, group=AQUA + ":" + sha(norm(stem).encode()),
                           evidence=stem, instruction=INSTRUCTION, question_id="answer", source_split="train",
                           candidates=[dict(id=c["label"], text=c["text"]) for c in q["choices"]]))
        stems.add(w)
        templates.add(t)
        if len(public) == sum(SIZES[AQUA]):
            break
    assert len(public) == sum(SIZES[AQUA]) and not {q["qid"] for q in public} & blocked
    meta["excluded_among_screened"] = dict(excluded)
    return public, meta


def aqua(history):
    official, train_meta = training_rows()
    bank = {r["id"]: {f: r[f] for f in ("question", "choices")} for r in official}
    keys = {r["id"]: [r["answerKey"]] for r in official}
    del official
    blocked = set(history["ids"])
    assert len(bank) == 97467 and blocked <= bank.keys()
    prev = {q["qid"] for q in rows(PRIOR / "questions.jsonl") if q["dataset"] == AQUA}
    assert len(prev) == 320 and prev <= blocked
    dev = CACHE / "aqua_dev_26b64ed.jsonl"
    assert sha(dev.read_bytes()) == DEV_SHA
    dev_stems = [q["question"] for q in aqua_rows(dev)]
    test, test_meta = candidates(AQUA)
    recent_stems, recent_files = set(), {}
    for path in sorted(RECENT.glob("*.jsonl")):
        texts = [q["question"] for q in rows(path)]
        recent_stems.update(texts)
        recent_files[path.relative_to(ROOT).as_posix()] = dict(sha256=sha(path.read_bytes()), rows=len(texts))
    assert recent_files and len(dev_stems) == len(test) == 254
    protected = {bank[k]["question"] for k in blocked} | set(dev_stems) | {q["question"] for q in test} | recent_stems
    selected, meta = choose_aqua(bank, blocked, protected)
    meta.update(train=train_meta, test=test_meta, dev=dict(rows=len(dev_stems), sha256=DEV_SHA),
                recent_files=recent_files, recent_unique_source_strings=len(recent_stems),
                protected_train_ids=len(blocked), protected_prior_panel_ids=len(prev))
    return selected, keys, meta


def who():
    manifest = json.loads((PRIOR / "manifest.json").read_bytes())
    src, keys_path = PRIOR / "questions.jsonl", PRIOR / "labels.jsonl"
    assert sha(src.read_bytes()) == manifest["questions_sha256"]
    groups = defaultdict(list)
    for q in rows(src):
        if q["dataset"] == WHO:
            groups[q["group"]].append(q)
    assert len(groups) == 124 and sum(map(len, groups.values())) == 134
    public = []
    for group in sorted(groups, key=lambda g: rank(WHO, "group", g)):
        src_q = min(groups[group], key=lambda q: rank(WHO, "within-group", group, q["qid"]))
        public.append({f: src_q[f] for f in ("dataset", "qid", "group", "subset", "evidence", "instruction",
                                              "question_id", "source_split", "candidates")})
    assert sha(keys_path.read_bytes()) == manifest["labels_sha256"]
    keys = {r["qid"]: r["gold"] for r in rows(keys_path) if r["dataset"] == WHO}
    return public, keys, dict(source=PRIOR.relative_to(ROOT).as_posix(), source_questions_sha256=manifest["questions_sha256"],
                              source_labels_sha256=manifest["labels_sha256"], archived_items=134, archived_groups=len(groups),
                              source_type="historical replication of original <=8192-token Who&When")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    hist = historic_ids()
    aq, aq_keys, aq_meta = aqua(hist)
    ww, ww_keys, ww_meta = who()
    groups_seen, ids_seen, manifests = set(), set(), {}
    for index, part in enumerate(PARTS):
        public, labels = [], []
        for ds, pool, keys in ((AQUA, aq, aq_keys), (WHO, ww, ww_keys)):
            size = SIZES[ds][index]
            start = sum(SIZES[ds][:index])
            chosen = pool[start:start + size]
            assert len(chosen) == size
            for i, source in enumerate(chosen):
                ids = [c["id"] for c in source["candidates"]]
                assert len(ids) == len(set(ids)) and 4 <= len(ids) <= 20
                wave = "reserve" if part == "reserve" else ("wave1" if i < size // 2 else "wave2")
                q = dict(source, wave=wave)
                if part == "phase1":
                    q["views"] = [dict(view_id="original", arm="original", slot=0, order=ids)]
                elif part == "phase2":
                    q["views"] = views2(q)
                group, item = (ds, q["group"]), (ds, q["qid"])
                assert group not in groups_seen and item not in ids_seen
                ids_seen.add(item)
                groups_seen.add(group)
                gold = keys[q["qid"]]
                assert gold and set(gold) <= set(ids)
                public.append(q)
                labels.append(dict(dataset=ds, qid=q["qid"], gold=gold))
        path = OUT / part
        path.mkdir(exist_ok=True)
        manifests[part] = dict(questions_sha256=frozen_write(path / "base_questions.jsonl", as_jsonl(public)),
                               labels_sha256=frozen_write(path / "base_labels.jsonl", as_jsonl(labels)),
                               cohorts={ds:dict(Counter(q["wave"] for q in public if q["dataset"] == ds))
                                        for ds in (AQUA, WHO)}, questions=len(public),
                               groups=len({(q["dataset"], q["group"]) for q in public}),
                               logical_views=sum(len(q.get("views", ())) for q in public))
    assert len(ids_seen) == len(groups_seen) == len(aq) + len(ww) == 492
    manifest = dict(seed=SEED, phases=manifests, sources={AQUA: aq_meta, WHO: ww_meta},
                    selection="By seed and identity only. Take the first eligible AQuA train rows after lexical and numeric-template screening. "
                              "Who&When uses a separate hash order for group allocation and for selecting one item in each group.",
                    views="Phase 1 starts with the original only. Phase 2 rotates by floor(t*K/B) at B=min(5,K). "
                          "Mixed drops the first one or two members of the seeded hash ring and preserves original relative order.",
                    history_snapshot_sha256=sha((OUT / "base_history_snapshot.json").read_bytes()),
                    script_sha256=sha(Path(__file__).read_bytes()))
    print("base_manifest_sha256", write_json(OUT / "base_manifest.json", manifest), flush=True)
    print(json.dumps(manifests, indent=2), flush=True)


if __name__ == "__main__":
    main()
