"""Test a second, complete option list in the common state, keeping the native menu intact."""
import argparse
import hashlib
import json
from pathlib import Path

from kev4b_invariance_design import OUT, LETTERS, expanded_id
from kev4b_invariance_pull import fetch_files
from kev4b_signal_collect import reject_labels
from kev4b_signal_design import dump, frozen, read, rowkey
from kev4b_three_design import sha


VIEWS = {"keylist":"{id}. {text}", "textlist":"- {text}", "keysham":"{id}. choice"}
PREFIX = "\n\nReference choices:\n"


def cases(part):
    for row in read(OUT/f"{part}_inputs.jsonl"):
        reject_labels(row)
        assert [c["id"] for c in row["candidates"]] == LETTERS
        for arm, template in VIEWS.items():
            state = row["evidence"] + PREFIX + "\n".join(template.format(**c) for c in row["candidates"])
            req = {"dataset":row["dataset"], "qid":expanded_id(row["qid"],arm), "question_id":row["question_id"],
                   "evidence":state, "instruction":row["instruction"], "candidates":row["candidates"]}
            yield row, arm, req


def prepare(part):
    target = OUT/f"echo_{part}"
    target.mkdir(exist_ok=True)
    frozen(target/"plan.json", dump([{"study":"Uniformly echo the complete menu into the common question state.",
           "prefix":PREFIX,"lines_joined_by":"\n","templates":VIEWS,"native_menu":"Unchanged.",
           "script_sha256":sha(Path(__file__)),"source_sha256":sha(OUT/f"{part}_inputs.jsonl")}]))
    ins, plans = [], []
    for _,arm,r in cases(part):
        ins.append(r)
        plans.append({"dataset":r["dataset"],"qid":r["qid"],"probes":[{"probe_id":arm,"order":LETTERS,"display":LETTERS}]})
    frozen(target/"inputs.jsonl",dump(ins))
    frozen(target/"probe_manifest.jsonl",dump(plans))
    print(part,len(ins),"uniform-echo requests",flush=True)


def pull(part):
    target = OUT/f"echo_{part}"
    assert sha(Path(__file__)) == json.loads((target/"plan.json").read_bytes())["script_sha256"]
    fetch_files(f"echo_{part}")
    complete = json.loads((target/"complete.json").read_bytes())
    assert sha(target/"responses.jsonl")==complete["responses_sha256"]
    rows = {}
    tokens, elapsed, forwards = 0, 0., 0
    for (q,arm,req),inp,m,e in zip(cases(part),read(target/"inputs.jsonl"),read(target/"responses.jsonl"),
                                   read(target/"expected_encodings.jsonl"),strict=True):
        assert req==inp and rowkey(req)==rowkey(m)==rowkey(e)
        assert m["probe_id"]==e["probe_id"]==arm and m["run_id"]==complete["run_id"]
        assert m["order"]==m["display"]==m["returned_keys"]==LETTERS and m["status"]=="ok" and m["forwards"]==2
        assert m["input_ids_sha256"]==e["input_ids_sha256"] and m["tokens"]==e["tokens"]
        assert m["evidence_sha256"]==hashlib.sha256(req["evidence"].encode()).hexdigest()
        if rowkey(q) not in rows:
            rows[rowkey(q)]={k:q[k] for k in ("dataset","qid","group","source_split","split")} | {"pool":LETTERS,"extra_views":{}}
        rows[rowkey(q)]["extra_views"][arm]={k:m[k] for k in
                        ("order","logits","tokens","input_ids_sha256","forwards","processed_tokens","seconds")}
        tokens+=m["processed_tokens"]
        elapsed+=m["seconds"]
        forwards+=m["forwards"]
    assert len(rows)*len(VIEWS)==complete["menus"]
    assert all(list(q["extra_views"])==list(VIEWS) and len({v["input_ids_sha256"] for v in q["extra_views"].values()})==3 for q in rows.values())
    dest=OUT/f"{part}_echo_bundles.jsonl"
    frozen(dest,dump(rows.values()))
    audit={"n":len(rows),"menus":complete["menus"],"forwards":forwards,"processed_tokens":tokens,
           "synchronized_model_seconds":elapsed,"source_inputs_sha256":sha(OUT/f"{part}_inputs.jsonl"),
           "encodings_sha256":sha(target/"expected_encodings.jsonl"),"responses_sha256":sha(target/"responses.jsonl"),
           "bundles_sha256":sha(dest)}
    frozen(target/"bundle_audit.json",dump([audit]))
    print(part,audit,flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=("prepare","pull"))
    parser.add_argument("part",choices=("old","new"))
    args=parser.parse_args()
    {"prepare":prepare,"pull":pull}[args.action](args.part)
