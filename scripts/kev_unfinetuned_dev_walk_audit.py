"""Replay every dev walk and final call solely from the stock-model response database."""
from collections import Counter
import argparse
import json
import sqlite3

from kev_unfinetuned_dev_walks import OUT, RUN, ROOT, REVISION, add_matched_confidence, public_walks
from kev_recursive_full_run import check
from kev_recursive_train_run import request_key
from fa_exp.io import read_json, read_jsonl, sha256_file, write_json
from fa_exp.prompts.build import Encoder


def search_funnel(row, group, arm, gold, choices):
    branches = row[group]["branches"][arm]
    pred = row["predictions"][arm if group == "investigation" else f"{group}_{arm}_guard"]
    visited = {sid for b in branches for sid in b["path"]}
    ends = {b["path"][-1] for b in branches}
    turns = []
    for branch in branches:
        for i,rd in enumerate(branch["rounds"],1):
            eligible = gold.intersection(rd["candidates"])
            if not eligible:
                continue
            decision = choices[rd["judgment"]]
            probs = decision["probabilities"]
            best = max(probs[s] for s in eligible)
            turns.append(dict(seed=branch["seed"], turn=i, pivot=rd["pivot"], candidates=rd["candidates"],
                              choice=decision["choice"], key=rd["judgment"],
                              best_rank=1+sum(v>best for v in probs.values()), margin=round(max(probs.values())-best,4)))
    if pred in gold:
        category = "final_correct"
    elif not ends.isdisjoint(gold):
        category = "endpoint_but_lost"
    elif not visited.isdisjoint(gold):
        category = "visited_then_left"
    elif any(d["choice"] in gold for d in turns):
        category = "won_but_no_move"
    elif turns:
        category = "offered_never_chosen"
    else:
        category = "never_offered"
    return dict(category=category, offered=bool(turns), ever_chosen=any(t["choice"] in gold for t in turns),
                visited=bool(visited.intersection(gold)), endpoint=bool(ends.intersection(gold)),
                final_correct=pred in gold, prediction=pred, paths=[b["path"] for b in branches], turns=turns)


def diagnostics(rows,choices,output):
    labels = {r["trace_id"]:r for r in read_jsonl(RUN/"evaluation/dev_labels.jsonl")}
    fields = ("gold_steps","benchmark_gold_steps")
    routes = ((g,a) for g in ("local","full","investigation") for a in
              (("investigate","joint") if g=="investigation" else ("dependency","temporal")))
    routes = tuple(routes)
    stats = {field:{f"{g}_{a}":Counter() for g,a in routes} for field in fields}
    witnesses, losses, missed = [], {field:[] for field in fields}, []
    restored = {field:{a:[] for a in ("dependency","temporal")} for field in fields}
    n_disagreed = n_candidates = n_both_specific = 0
    for row in rows:
        tid = row["trace_id"]
        for field in fields:
            gold = set(labels[tid][field])
            if row["baseline"] in gold:
                for arm in ("dependency","temporal"):
                    branches = row["local"]["branches"][arm]
                    ends = {b["path"][-1] for b in branches}
                    pred = row["predictions"][f"local_{arm}_guard"]
                    if any(len(b["path"])>1 for b in branches) and pred not in gold and not ends.isdisjoint(gold):
                        fixed = row["predictions"][f"local_{arm}_restore_full"]
                        restored[field][arm].append(dict(trace_id=tid, endpoints=sorted(ends), baseline=row["baseline"],
                                                        original=pred, restored=fixed, restored_correct=fixed in gold))
            if not gold.isdisjoint(row["top3"]):
                continue
            for g,a in routes:
                d = search_funnel(row,g,a,gold,choices)
                c = stats[field][f"{g}_{a}"]
                c.update(outside=1, **{k:int(d[k]) for k in ("offered","ever_chosen","visited","endpoint","final_correct")})
                c["category_"+d["category"]] += 1
                if g=="full" and a=="dependency" and field=="gold_steps":
                    missed.append(dict(trace_id=tid,gold_steps=sorted(gold),top3=row["top3"],**d))
        evidence = row["evidence"]
        if evidence is None:
            continue
        n_disagreed += 1
        by_candidate = {}
        for w in evidence["witnesses"]:
            by_candidate.setdefault(w["candidate"],{})[w["kind"]] = w["choice"]
        n_candidates += len(by_candidate)
        for sid,w in by_candidate.items():
            if "none" not in w.values():
                n_both_specific += 1
                if w["adoption"] == w["correction"]:
                    witnesses.append(dict(trace_id=tid, candidate=sid, witness=w["adoption"],
                                          initial=row["baseline"], challenger=evidence["challenger"],
                                          evidence_choice=evidence["evidence_choice"]))
        for field in fields:
            gold = labels[tid][field]
            if (row["baseline"] not in gold and evidence["challenger"] in gold and
                    evidence["evidence_choice"] not in gold):
                losses[field].append(dict(trace_id=tid, gold=gold, initial=row["baseline"],
                                         challenger=evidence["challenger"], evidence_choice=evidence["evidence_choice"],
                                         pointers=by_candidate))
    same = {w["trace_id"] for w in witnesses}
    write_json(output,dict(traces=len(rows),funnels=stats, strict_full_dependency_outside_top3=missed,
               evidence_disagreements=n_disagreed, evidence_candidates=n_candidates,
               original_local_context_controls=restored,
               both_witnesses_specific=n_both_specific, same_witness_candidates=len(witnesses),
               same_witness_traces=len(same), same_witness_rows=witnesses, lost_fixes=losses,
               lost_fixes_with_same_specific_witness={k:sum(r["trace_id"] in same for r in l) for k,l in losses.items()}))


def main():
    public = RUN/"public_inputs.jsonl"
    predictions = OUT/"results.jsonl"
    result_map = {r["trace_id"]:r for r in read_jsonl(predictions)}
    freeze = read_json(ROOT/"data/splits/p3_formal_v1_freeze.json")
    enc = Encoder(ROOT/freeze["prompt_config"]["tokenizer_json"])
    if len(result_map) != 140 or set(result_map) != set(freeze["splits"]["dev"]):
        raise ValueError("Unexpected evaluation cohort")
    manifest = read_json(OUT/"manifest.json")
    if manifest["input_sha256"] != sha256_file(public) or manifest["model_revision"] != REVISION:
        raise ValueError("Frozen public data or stock checkpoint changed")
    db_path = OUT/"decisions.sqlite3"
    with sqlite3.connect(db_path.resolve().as_uri()+"?mode=ro", uri=True) as db:
        choices = {k:json.loads(v) for k,v in db.execute("SELECT key,response FROM decisions")}
    used, rows = Counter(), []
    for case in read_jsonl(public):
        state_tokens = {}

        def replay(req):
            key = request_key(req)
            answer = choices[key]
            state = req["state"]
            if state not in state_tokens:
                state_tokens[state] = len(enc.ids(state))
            tokens = state_tokens[state]+enc.count_request(dict(req,state=""))
            check(answer, key, req["questions"]["decisive_step"]["criteria"],tokens,REVISION)
            if answer["dtype"] != "bfloat16":
                raise ValueError("Unexpected recorded precision")
            used[key] += 1
            return answer

        rows.append(public_walks(case, replay, enc))
    add_matched_confidence(rows)
    for row in rows:
        if row != result_map[row["trace_id"]]:
            raise ValueError(f"Offline replay differs on {row['trace_id']}")
    if set(used) != set(choices):
        raise ValueError("Unused decisions in the native archive")
    diagnostics(rows,choices,OUT/"diagnostics.json")
    write_json(OUT/"audit.json", dict(status="passed", traces=len(rows), distinct_requests=len(used),
               logical_calls=sum(used.values()), max_native_input_tokens=max(v["tokens"] for v in choices.values()),
               native_tokens=sum(v["tokens"] for v in choices.values()), model_revision=REVISION,
               endpoint_counts=dict(Counter(v["endpoint"] for v in choices.values())),
               trace_sha256=sha256_file(predictions), database_sha256=sha256_file(db_path),
               manifest_sha256=sha256_file(OUT/"manifest.json"), audit_sha256=sha256_file(__file__)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--partial",action="store_true",help="Produce preliminary case lists from complete traces only.")
    if parser.parse_args().partial:
        db_path = OUT/"decisions.sqlite3"
        with sqlite3.connect(db_path.resolve().as_uri()+"?mode=ro", uri=True) as db:
            rows = [json.loads(r[0]) for r in db.execute("select record from traces order by id")]
            choices = {k:json.loads(v) for k,v in db.execute("select key,response from decisions")}
        diagnostics(rows,choices,OUT/"diagnostics.partial.json")
    else:
        main()
