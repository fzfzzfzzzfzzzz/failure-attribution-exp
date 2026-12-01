"""Score the frozen dev requests on released Kev, then materialize dev walk inputs."""
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from collections import Counter, deque
import json
import sqlite3
import time

from kev_recursive_train_data import (ROOT, FREEZE, TRACES, dependency_edges, load_public_logs, raw_graph,
                                      visible_steps, STATE_BOUNDARY, require)
from fa_exp.io import read_json, read_jsonl, sha256_file, write_json, write_jsonl, digest
from fa_exp.prompts.build import Encoder
from fa_exp.models.kev import KevSystemOne
from p2_common import body_hash
from p3_common import public_actor

OUT = ROOT / "results/kev_unfinetuned_dev"
DEV = ROOT / "data/processed/p3_formal_v1/dev"
REV = "formal-p3@12ecc66d265509fdc24f454f5acdbfb14ff3242f7e6ebf0f9f8ed9425e52395a"


def atomic_rows(path, rows):
    tmp = path.with_suffix(".pending")
    write_jsonl(tmp, rows)
    tmp.replace(path)


def ordered_public(frozen):
    ids = frozen["splits"]["dev"]
    audit = list(read_jsonl(ROOT/"results/p3_formal_v1/input_audit.jsonl"))
    require(digest(audit) == frozen["input_audit_hash"], "Frozen input audit changed")
    meta = {r["trace_id"]:r for r in audit if r["split"] == "dev"}
    require(len(ids) == 140 and len(set(ids)) == len(ids) and set(ids) == set(meta), "Dev set differs")
    traces = {r["trace_id"]:r for r in read_jsonl(TRACES) if r["trace_id"] in meta}
    contexts = []
    requests = {}
    enc = Encoder(ROOT/frozen["prompt_config"]["tokenizer_json"])
    for tid in ids:
        trace = traces[tid]
        req = read_json(DEV/(tid+".json"))
        require(body_hash(req) == meta[tid]["request_sha256"] and
                enc.count_request(req) == meta[tid]["input_tokens"], "Frozen request differs: "+tid)
        requests[tid] = req
        headers = [{k:s[k] for k in ("step_id","agent_id","kind")} for s in trace["steps"]]
        contexts.append(dict(trace_id=tid, subset=trace["subset"], headers=headers))
    load_public_logs(ROOT, contexts, {tid:tr["steps"] for tid,tr in traces.items()})
    cases = []
    for ctx in contexts:
        tid = ctx["trace_id"]
        trace = traces[tid]
        req = requests[tid]
        steps = [{k:s[k] for k in ("step_id","agent_id","kind","content","candidate")} for s in trace["steps"]]
        ids_in_order = [s["step_id"] for s in steps]
        criteria = req["questions"]["decisive_step"]["criteria"]
        require(list(criteria) == [s["step_id"] for s in steps if s["candidate"]], "Eligibility mismatch: "+tid)
        visible = visible_steps(req, ctx["headers"])
        task = req["state"].split(STATE_BOUNDARY, 1)[0].removeprefix("Task:\n")
        _, edges = raw_graph(ctx, visible, dependency_edges(visible), task)
        parents, children = ({s:[] for s in ids_in_order} for _ in range(2))
        for e in edges:
            require(ids_in_order.index(e.source) < ids_in_order.index(e.target), "Non-forward edge")
            parents[e.target].append(e.source)
            children[e.source].append(e.target)
        temporal = {sid:[ids_in_order[j] for j in (i-1,i+1) if 0<=j<len(steps)]
                    for i,sid in enumerate(ids_in_order)}
        cases.append(dict(trace_id=tid, group_id=meta[tid]["group_id"], framework=trace["subset"],
                          benchmark=trace["metadata_public"]["source_benchmark"], task_query=trace["task_query"],
                          steps=steps, criteria=criteria, base_request_sha256=meta[tid]["request_sha256"],
                          temporal_neighbors=temporal, dependency_parents=parents, dependency_children=children,
                          dependency_edges=[dict(source=e.source,target=e.target,weight=e.weight,evidence=list(e.evidence))
                                            for e in edges]))
    return cases, requests, meta


def judgments(cases, requests, meta):
    archive = sqlite3.connect(OUT/"base_calls.sqlite3")
    archive.execute("CREATE TABLE IF NOT EXISTS calls(id TEXT PRIMARY KEY, request_hash TEXT, body TEXT)")
    answers = {}

    def verify(tid, sha, body):
        prov = body["provenance"]
        weights = prov["checkpoint_identity"]
        ans = body["answers"]["decisive_step"]
        require(sha == meta[tid]["request_sha256"] and prov["model_revision"] == REV
                and weights["tag"] == "zs_unmerged" and weights["init_revision"] == "6cfce5c2fa4b4bd64026336ab649c5ca78857d52"
                and prov["kernel_environment"]["dtype"] == "bfloat16"
                and body["usage"]["input_tokens"] == meta[tid]["input_tokens"] and not body.get("truncated")
                and ans["probabilities"][ans["choice"]] == max(ans["probabilities"].values())
                and set(ans["probabilities"]) == set(requests[tid]["questions"]["decisive_step"]["criteria"]),
                "Initial response failed validation: "+tid)

    for tid,sha,raw in archive.execute("SELECT id, request_hash, body FROM calls"):
        body = json.loads(raw)
        verify(tid, sha, body)
        answers[tid] = body
    queue = deque(sorted(requests.keys()-answers.keys(), key=lambda tid:-meta[tid]["input_tokens"]))
    active, cooloff = {}, {}
    urls = OUT/"infrastructure/urls.txt"
    with ThreadPoolExecutor(max_workers=32) as executor:
        while queue or active:
            if queue and urls.exists():
                busy = set(active.values())
                for url in urls.read_text(encoding="utf-8-sig").split():
                    if not queue:
                        break
                    if any(loc == url for _,loc in busy) or time.monotonic() < cooloff.get(url, 0):
                        continue
                    tid = queue.popleft()
                    active[executor.submit(KevSystemOne(url, timeout=300).predict, requests[tid])] = (tid,url)
            if not active:
                time.sleep(2)
                continue
            ready, _ = wait(active, timeout=2, return_when=FIRST_COMPLETED)
            for f in ready:
                tid,url = active.pop(f)
                try:
                    body = f.result()
                except (OSError, RuntimeError) as exc:
                    if "HTTP 422" in str(exc):
                        raise
                    print("retry",tid,url,str(exc)[:120],flush=True)
                    cooloff[url] = time.monotonic()+10
                    queue.append(tid)
                    continue
                sha = meta[tid]["request_sha256"]
                verify(tid,sha,body)
                archive.execute("INSERT INTO calls VALUES(?,?,?)",(tid,sha,json.dumps(body)))
                archive.commit()
                answers[tid] = body
                if len(answers)%35 == 0:
                    print("base calls",len(answers),flush=True)
    archive.close()
    atomic_rows(OUT/"base_predictions.jsonl", [dict(trace_id=c["trace_id"],request_sha256=c["base_request_sha256"],
                                                    response=answers[c["trace_id"]]) for c in cases])
    for c in cases:
        ans = answers[c["trace_id"]]["answers"]["decisive_step"]
        choice, probs = ans["choice"],ans["probabilities"]
        ranked = sorted(c["criteria"], key=lambda k:(-probs[k], k!=choice))
        c.update(baseline_choice=choice,baseline_probs=probs,baseline_ranked=ranked)
    atomic_rows(OUT/"public_inputs.jsonl", cases)


def labels(cases, frozen):
    path = ROOT/"data/private_labels/p3_formal_v1/dev_labels.jsonl"
    require(sha256_file(path)==frozen["dev_labels_sha256"],"Dev supervision changed")
    gt = {r["trace_id"]:r for r in read_jsonl(path)}
    require(set(gt) == {c["trace_id"] for c in cases}, "Dev labels incomplete")
    rows = []
    for case in cases:
        tid = case["trace_id"]
        gold = gt[tid]
        agents = {public_actor(a).casefold() for a in gold["gold_agent_ids"]}
        joint = [s["step_id"] for s in case["steps"] if s["candidate"] and s["step_id"] in gold["gold_step_ids"]
                 and public_actor(s["agent_id"]).casefold() in agents]
        rows.append(dict(trace_id=tid,group_id=case["group_id"],framework=case["framework"],benchmark=case["benchmark"],
                         gold_steps=joint, benchmark_gold_steps=gold["gold_step_ids"],gold_agents=gold["gold_agent_ids"],
                         eligible_steps=list(case["criteria"])))
    atomic_rows(OUT/"evaluation/dev_labels.jsonl", rows)


def main():
    OUT.mkdir(exist_ok=True,parents=True)
    frozen = read_json(FREEZE)
    cases, requests, meta = ordered_public(frozen)
    labels(cases, frozen)
    print("dev graphs ready",len(cases),flush=True)
    judgments(cases,requests,meta)
    write_json(OUT/"public_manifest.json", dict(traces=len(cases),groups=len({c["group_id"] for c in cases}),
               frameworks=dict(Counter(c["framework"] for c in cases)),frozen_dev_sha256=sha256_file(FREEZE),
               public_inputs_sha256=sha256_file(OUT/"public_inputs.jsonl"),base_sha256=sha256_file(OUT/"base_predictions.jsonl"),
               labels_sha256=sha256_file(OUT/"evaluation/dev_labels.jsonl"),model_revision=REV,script_sha256=sha256_file(__file__)))


if __name__ == "__main__":
    main()
