"""Freeze exact full-record option-removal contrasts, without access to labels."""
from collections import Counter
from itertools import combinations
import json
import sqlite3

from kev_recursive_full_run import ROOT, complete_state
from kev_recursive_train_run import request_key
from fa_exp.io import read_json, read_jsonl, sha256_file, write_json, write_jsonl
from fa_exp.prompts.build import INSTRUCTIONS
from p2_common import body_hash

SOURCE = ROOT / "results/kev_unfinetuned_dev"
OUT = ROOT / "results/kev_qwen_flip_20261128"
DEV = ROOT / "data/processed/p3_formal_v1/dev"


def index(path):
    records = list(read_jsonl(path))
    result = {r["trace_id"]:r for r in records}
    if len(records) != len(result):
        raise ValueError(f"Unexpected duplicate traces in {path}")
    return result


def compare_ranks(wide, narrow, options):
    p, q = wide["probabilities"], narrow["probabilities"]
    pairs = []
    for i,j in combinations(options, 2):
        before = (p[i] > p[j]) - (p[i] < p[j])
        after = (q[i] > q[j]) - (q[i] < q[j])
        pairs.append(dict(left=i, right=j, before=before, after=after,
                          reversed=(before*after < 0), tied=(before*after == 0)))
    return pairs


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    public_file = SOURCE / "public_inputs.jsonl"
    base_file = SOURCE / "base_predictions.jsonl"
    route_file = SOURCE / "walks/results.jsonl"
    db_file = SOURCE / "walks/decisions.sqlite3"
    source_hashes = {str(k.relative_to(ROOT).as_posix()):sha256_file(k)
                     for k in (public_file, base_file, route_file, db_file)}
    manifest = read_json(SOURCE/"public_manifest.json")
    audit = read_json(SOURCE/"walks/audit.json")
    for path, expected in [(public_file,manifest["public_inputs_sha256"]),(base_file,manifest["base_sha256"]),
                           (route_file,audit["trace_sha256"]),(db_file,audit["database_sha256"])]:
        assert source_hashes[path.relative_to(ROOT).as_posix()] == expected
    public = index(public_file)
    initial = index(base_file)
    routes = index(route_file)
    frozen = read_json(ROOT/"data/splits/p3_formal_v1_freeze.json")
    assert sorted(public)==sorted(initial)==sorted(routes)==sorted(frozen["splits"]["dev"])
    assert len(public)==140 and manifest["model_revision"]==audit["model_revision"]
    cases, references, exclusions = [], [], {}
    with sqlite3.connect(db_file.as_uri()+"?mode=ro&immutable=1", uri=True) as connection:
        for tid in sorted(public):
            case = public[tid]
            req = read_json(DEV / (tid+".json"))
            assert body_hash(req) == initial[tid]["request_sha256"] == case["base_request_sha256"]
            full = routes[tid]["full"]
            branches = full["branches"]["dependency"]
            ends = {b["path"][-1] for b in branches}
            key = full["final_judgments"]["dependency"]
            wide = req["questions"]["decisive_step"]
            assert list(wide["criteria"].items()) == list(case["criteria"].items())
            state = complete_state(case)
            if state != req["state"] or wide["instructions"] != INSTRUCTIONS["v3"]:
                exclusions[tid] = "different_state_or_instruction"
                continue
            if key is None:
                exclusions[tid] = full["final_routes"]["dependency"]
                continue
            order = [s["step_id"] for s in case["steps"] if s["step_id"] in ends]
            reduced = {sid:case["criteria"][sid] for sid in order}
            assert list(reduced) == [sid for sid in wide["criteria"] if sid in ends]
            assert len(ends) >= 2 and set(reduced) <= set(wide["criteria"])
            if ends == set(wide["criteria"]):
                exclusions[tid] = "no_candidate_removed"
                continue
            small_req = dict(model=req["model"],state=state,questions={"decisive_step":
                             dict(type=wide["type"], instructions=wide["instructions"], criteria=reduced)})
            assert request_key(small_req) == key
            small_ans = json.loads(connection.execute("SELECT response FROM decisions WHERE key=?",(key,)).fetchone()[0])
            base_ans = initial[tid]["response"]["answers"]["decisive_step"]
            assert small_ans["key"]==key and small_ans["model_revision"]==manifest["model_revision"]
            assert initial[tid]["response"]["provenance"]["model_revision"]==manifest["model_revision"]
            assert base_ans["choice"]==case["baseline_choice"] and base_ans["probabilities"]==case["baseline_probs"]
            assert small_ans["choice"]==full["predictions"]["dependency"] and set(small_ans["probabilities"])==ends
            cases.append(dict(trace_id=tid,state=state,instructions=wide["instructions"],
                              full_criteria=wide["criteria"],reduced_criteria=reduced))
            references.append(dict(trace_id=tid, full_choice=base_ans["choice"],reduced_choice=small_ans["choice"],
                                   full_probs=base_ans["probabilities"],reduced_probs=small_ans["probabilities"],
                                   full_key=request_key(req), reduced_key=key,
                                   full_winner_retained=base_ans["choice"] in reduced,
                                   pairs=compare_ranks(base_ans,small_ans,order)))
    details = {}
    for slug, subset in (("all",references),("two_remaining",[r for r in references if len(r["reduced_probs"])==2]),
                         ("three_remaining",[r for r in references if len(r["reduced_probs"])==3])):
        retained = [r for r in subset if r["full_winner_retained"]]
        pairs = [pair for r in subset for pair in r["pairs"]]
        details[slug] = dict(n=len(subset), full_winner_retained=len(retained),
                            retained_winner_flips=sum(r["full_choice"]!=r["reduced_choice"] for r in retained),
                            common_pairs=len(pairs), either_tie=sum(p["tied"] for p in pairs),
                            strict_pair_reversals=sum(p["reversed"] for p in pairs),
                            traces_with_strict_pair_reversal=sum(any(p["reversed"] for p in r["pairs"]) for r in subset))
    ref = next(r for r in references if r["trace_id"]=="gaia_magentic-one_0131")
    assert [ref["full_choice"],ref["reduced_choice"]] == ["s0003","s0002"]
    for name,rows in (("public_cases",cases),("kev_reference",references)):
        stage = OUT/(name+".pending")
        write_jsonl(stage, rows)
        stage.replace(OUT/(name+".jsonl"))
    freeze = dict(eligible=len(cases), population=len(public), exclusions_priority=dict(Counter(exclusions.values())),
                  excluded_ids=exclusions, kev=details, source_hashes=source_hashes,
                  original_model=manifest["model_revision"], public_sha256=sha256_file(OUT/"public_cases.jsonl"),
                  reference_sha256=sha256_file(OUT/"kev_reference.jsonl"), script_sha256=sha256_file(__file__),
                  protocol="One per original stock Kev dev trace. Match identical full chronological state and v3 instruction, "
                           "require an actually judged original full dependency endpoint election with >=2 candidates, "
                           "a strict subset of the original options, unchanged option order and descriptions. "
                           "No outcome, gold or model-probability filter. Pair reversals use strict inequalities in the archived probabilities; report ties separately.")
    write_json(OUT/"freeze.json",freeze)
    print(json.dumps(dict(eligible=len(cases),excluded=freeze["exclusions_priority"],counts=details)))


if __name__=="__main__":
    main()
