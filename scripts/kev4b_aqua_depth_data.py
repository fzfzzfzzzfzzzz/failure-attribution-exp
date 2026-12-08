"""Freeze project-unseen AQuA training-source items for equal-budget deletion depths."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import re
import subprocess

from choice_response_data import INSTRUCTION, MENU_REFERENCE, ROOT, as_jsonl, aqua_rows, frozen_write, norm, sha
from kev4b_cross_benchmark_data import MISSING, MULTI
from kev4b_csqa_duels_data import LexicalIndex
from kev4b_invariance_data import validate_separation
from kev4b_invariance_replication_data import ANSWER_FRAGMENT, number_template
from kev4b_probability_data import TRAIN, option_key, training_rows
from kev4b_signal_newdata import CACHE, candidates, words
from prepare_kev_mcq_deletion import CROSS_REFERENCE, FIGURE_REFERENCE


OUT = ROOT / "results/kev4b_aqua_depth_20261202"
HISTORY_ROOTS = ["results", "data", "research", "reports", "paper", "build"]
SEED = "native-kev-five-choice-depth-paired-aqua-v1"
DS = "AQuA-RAT"
FIT, TEST = 600, 1600
ID = re.compile(rb"(?<![a-zA-Z0-9])train:([0-9]+)\b")
OTHER = re.compile(r"\b(?:all|none|neither|either|both)\s+(?:of\s+)?(?:(?:the|are|is)\s+)*(?:above|below|others?|other\s+(?:choices|options|answers)|(?:given|listed|previous)\s+(?:choices|answers|options)|(?:these|those)\s+(?:choices|answers|options))\b|\b(?:choices?|options?|answers?)\s*[(]?\b[a-e]\b\s*[)]?(?:\s*(?:and|or|[,/&])\s*[a-e]\b)?",re.I)
BARE = re.compile(r"^\s*(?:none|none\s+(?:are|is)\s+correct|not\s+listed|not\s+given|all(?:\s+are\s+(?:correct|true))?|nota|n[./]?a|[a-e]\s+(?:and|or)\s+[a-e])\s*[.!]?\s*$",re.I)
EXTERNAL = re.compile(r"\b(?:the figure|the diagram|the chart|the table|the graph|the picture)\b|(?:<img\b|https?://|\[image\])",re.I)
QUESTION_OPTION = re.compile(r"\b(?:answer\s+choice|choice|option)\s*[(]?\b[a-e]\b\s*[)]?(?:\s*(?:and|or|,)\s*[a-e]\b)?",re.I)


def save(filename, value):
    return frozen_write(OUT/filename, (json.dumps(value,ensure_ascii=False,indent=2)+"\n").encode())


def list_files(args):
    return [ROOT / name.decode() for name in subprocess.check_output(args, cwd=ROOT).splitlines()]


def previous_train_ids():
    # All historic AQuA train line identifiers use the qualified train:<line> form.
    # An unlabeled source catalog and the study being constructed are outside run history.
    globs = ["*.json", "*.jsonl", "*.tsv", "*.csv", "!results/"+OUT.name+"/**",
             "!data/processed/kev_mcq_deletion/validation_eligible.jsonl"]
    rg = ["rg","--hidden","--no-ignore",*[word for glob in globs for word in ("-g",glob)]]
    all_files = list_files([*rg,"--files",*HISTORY_ROOTS])
    matches = list_files([*rg,"-l",r"train:[0-9]+\b",*HISTORY_ROOTS])
    ids, sources = set(), {}
    for path in sorted(matches):
        raw = path.read_bytes()
        found = {"train:"+x.decode() for x in ID.findall(raw)}
        ids.update(found)
        sources[path.relative_to(ROOT).as_posix()] = {"unique_ids":len(found),"sha256":sha(raw)}
    return ids, {"searched_files":len(all_files),"matched_files":sources,"roots":HISTORY_ROOTS,
                 "distinct_prior_train_ids":len(ids),
                 "id_convention":"AQuA train identity is train:<one-based original line>. Unqualified older AQuA IDs were from dev; full dev and official test protected by text below."}


def issue(row):
    stem = row["question"]
    choices = row["choices"]
    if not words(stem) or [v["label"] for v in choices] != list("ABCDE"):
        return "invalid stem or noncanonical menu"
    opts = [v["text"] for v in choices]
    if any(not t.strip() for t in opts) or len({option_key(t) for t in opts}) != 5:
        return "empty, duplicate or normalized numeric-equivalent choice"
    if any(p.search(norm(t)) for t in opts for p in (MENU_REFERENCE,CROSS_REFERENCE,OTHER,BARE)):
        return "cross-option or context-dependent choice"
    if QUESTION_OPTION.search(stem) or MULTI.search(stem):
        return "letter-referencing or multiple-response question"
    if FIGURE_REFERENCE.search(stem) or MISSING.search(stem) or EXTERNAL.search(stem):
        return "external figure, table or missing typography"
    if ANSWER_FRAGMENT.search(stem):
        return "explicit answer or solution fragment"


def rank(q):
    return hashlib.sha256(f"{SEED}|{DS}|{q['id']}".encode()).digest()


def verify_and_export(part,chosen,keys):
    public,labels = [],[]
    for i,q in enumerate(chosen):
        k = q["id"]
        wave = "fit" if part=="train" else ("confirm" if i<TEST//2 else "reserve")
        public.append(dict(dataset=DS,qid=k,group=DS+":"+sha(norm(q["question"]).encode()),split=wave,
                           source_split="train",instruction=INSTRUCTION,question_id="answer",evidence=q["question"],
                           candidates=[{"id":o["label"],"text":o["text"]} for o in q["choices"]]))
        labels.append(dict(dataset=DS,qid=k,gold=[keys[k]]))
    validate_separation(public,labels)
    hashes = {name:frozen_write(OUT/f"{part}_{name}.jsonl",as_jsonl(r))
              for name,r in (("inputs",public),("labels",labels))}
    return {"n":len(public),"waves":dict(Counter(q["split"] for q in public)),"files_sha256":hashes}


def main():
    OUT.mkdir(exist_ok=True,parents=True)
    prior, archive = previous_train_ids()
    source, provenance = training_rows()
    by_id = {q["id"]:q for q in source}
    assert len(by_id)==len(source)==97467 and prior.issubset(by_id)
    # Separate answer keys before deterministic public-only ranking and selection.
    keys = {q["id"]:q.pop("answerKey") for q in source}
    test, test_meta = candidates(DS)
    dev_path = CACHE/"aqua_dev_26b64ed.jsonl"
    dev = list(aqua_rows(dev_path))
    assert sha(dev_path.read_bytes())=="4a52301d8a49ae0b286f8e697f9c5da1b109b247b825b47b4c6de34312dceec5"
    history = [by_id[k]["question"] for k in sorted(prior)] + [q["question"] for q in dev+test]
    stems,templates = LexicalIndex(),LexicalIndex()
    for s in history:
        stems.add(words(s))
        templates.add(number_template(s))
    archive.update(protected_dev_rows=len(dev),protected_test_rows=len(test),
                   unique_protected_stems=len(stems.stems),unique_protected_templates=len(templates.stems))
    ordered=sorted(source,key=rank)
    chosen, excluded = [],Counter()
    for q in ordered:
        stem=q["question"]
        w,t=words(stem),number_template(stem)
        reason = "archived train question ID" if q["id"] in prior else issue(q)
        if not reason:
            reason = stems.reason(w)
        if not reason:
            template_issue=templates.reason(t)
            if template_issue:
                reason = "number-substituted template: "+template_issue
        if reason:
            excluded[reason]+=1
            continue
        chosen.append(q)
        stems.add(w)
        templates.add(t)
        if len(chosen)==FIT+TEST:
            break
    assert len(chosen)==FIT+TEST and len({q["id"] for q in chosen})==len(chosen)
    assert all(keys[q["id"]] in list("ABCDE") for q in chosen)
    archive_sha=save("history_audit.json",archive)
    outputs={part:verify_and_export(part,selected,keys) for part,selected in
             (("train",chosen[:FIT]),("test",chosen[FIT:]))}
    meta=dict(seed=SEED,design="Sort official train IDs by SHA-256 of a frozen string. Of first eligible rows, 600 fit only, next 800 confirm, last 800 reserve. Test batch means a held-out project batch from official train. No selection or grouping uses gold, rationale or model outputs.",
              scope="Archive-level novelty. Prior exposure in base-model training is unknown; individual upstream keys may be noisy.",
              template_policy="Screen both case-normalized word stems and number-substituted stems for exact equality, a single insertion/deletion or shared one-token deletion (at least five tokens retained), or four-word-set Jaccard >=0.85. Indices cover historical train IDs, entire upstream dev/test, and already accepted training/evaluation rows.",
              eligibility="Full independent five-way menu, fixed letter IDs, distinct normalized options, scope-appropriate cross-option, visual, text and answer-fragment filters.",
              source=provenance,protected_test=test_meta,history_sha256=archive_sha,outputs=outputs,
              screened=len(chosen)+sum(excluded.values()),excluded=dict(excluded),code_sha256=sha(Path(__file__).read_bytes()))
    save("data_manifest.json",meta)
    print(json.dumps(dict(outputs=outputs,screened=meta["screened"],excluded=excluded,
                          historic_id_count=len(prior),files_scanned=archive["searched_files"]),indent=2))


if __name__=="__main__":
    main()
