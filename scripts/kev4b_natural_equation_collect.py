"""Gold-blind natural-math supplementary views with unchanged five-option menu."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

from kev4b_invariance_design import OUT, LETTERS, expanded_id
from kev4b_invariance_pull import fetch_files
from kev4b_signal_collect import reject_labels
from kev4b_signal_design import dump, frozen, read, rowkey
from kev4b_three_design import sha


DIR = OUT/"equation"
VIEWS = ("relation","sham")


def requests():
    inputs = {rowkey(q):q for q in read(OUT/"natural_inputs.jsonl")}
    annotations = read(OUT/"natural_equation_annotations.jsonl")
    assert len(annotations) == len({rowkey(q) for q in annotations})
    for a in annotations:
        reject_labels(a)
        q = inputs[rowkey(a)]
        reject_labels(q)
        assert q["dataset"] == "AQuA-RAT" and [c["id"] for c in q["candidates"]] == LETTERS
        for key in ("evidence","candidates","instruction"):
            if key in a:
                assert a[key] == q[key]
        for arm in VIEWS:
            assert isinstance(a[arm], str) and a[arm].strip()
            key = expanded_id(q["qid"], arm)
            yield q, arm, {"dataset":q["dataset"],"qid":key,"evidence":q["evidence"]+"\n\n"+a[arm],
                           "instruction":q["instruction"],"question_id":q["question_id"],"candidates":q["candidates"]}


def prepare():
    ins, manifests = [], []
    for q, arm, req in requests():
        ins.append(req)
        manifests.append({"dataset":q["dataset"],"qid":req["qid"],
                          "probes":[{"probe_id":arm,"order":LETTERS,"display":LETTERS}]})
    assert len(ins) and len(ins) % 2 == 0
    DIR.mkdir(exist_ok=True)
    frozen(DIR/"inputs.jsonl",dump(ins))
    frozen(DIR/"probe_manifest.jsonl",dump(manifests))
    frozen(DIR/"plan.json",dump([{"views":VIEWS,"wrapper":"Original stem + two newlines + verbatim annotation.",
            "options":"Five unchanged texts, order and labels; canonical original instruction.",
            "script_sha256":sha(Path(__file__)),"annotations_sha256":sha(OUT/"natural_equation_annotations.jsonl"),
            "inputs_sha256":sha(DIR/"inputs.jsonl"),"probe_manifest_sha256":sha(DIR/"probe_manifest.jsonl")}]))
    print("Prepared",len(ins),"natural-math requests")


def pull():
    fetch_files("equation")
    complete = json.loads((DIR/"complete.json").read_bytes())
    assert complete["responses_sha256"] == sha(DIR/"responses.jsonl")
    rows = {}
    count, tokens, forwards, elapsed = 0, 0, 0, 0.
    for (q,arm,req),r,e,m in zip(requests(),read(DIR/"inputs.jsonl"),read(DIR/"expected_encodings.jsonl"),
                                 read(DIR/"responses.jsonl"),strict=True):
        assert req == r and rowkey(r) == rowkey(e) == rowkey(m)
        assert arm == e["probe_id"] == m["probe_id"] and m["run_id"] == complete["run_id"]
        assert m["order"] == m["display"] == m["returned_keys"] == LETTERS and m["status"] == "ok"
        assert m["evidence_sha256"] == sha256(r["evidence"].encode()).hexdigest()
        assert m["tokens"] == e["tokens"] and m["input_ids_sha256"] == e["input_ids_sha256"] and m["forwards"] == 2
        if rowkey(q) not in rows:
            rows[rowkey(q)]={k:q[k] for k in ("dataset","qid","group","split","source_split")} | {"pool":LETTERS,"extra_views":{}}
        rows[rowkey(q)]["extra_views"][arm]={k:m[k] for k in
                           ("order","logits","tokens","input_ids_sha256","processed_tokens","forwards","seconds")}
        count+=1
        tokens+=m["processed_tokens"]
        forwards+=m["forwards"]
        elapsed+=m["seconds"]
    assert count==complete["menus"]==2*len(rows)
    assert all(list(q["extra_views"])==list(VIEWS) and len({a["input_ids_sha256"] for a in q["extra_views"].values()})==2 for q in rows.values())
    dest=OUT/"natural_equation_bundles.jsonl"
    frozen(dest,dump(rows.values()))
    audit={"n":len(rows),"menus":count,"forwards":forwards,"processed_tokens":tokens,"synchronized_model_seconds":elapsed,
           "input_sha256":sha(DIR/"inputs.jsonl"),"encoding_sha256":sha(DIR/"expected_encodings.jsonl"),
           "responses_sha256":sha(DIR/"responses.jsonl"),"bundles_sha256":sha(dest)}
    frozen(DIR/"bundle_audit.json",dump([audit]))
    print(audit)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=("prepare","pull"))
    {"prepare":prepare,"pull":pull}[p.parse_args().action]()
