"""Repeat the frozen public span-menu experiment on P3 development tasks."""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import json
from queue import Empty, Queue
import re
import sqlite3
import threading
import time

import dev_read_value_ab as read_ab
import paper_evidence_ceiling_plan as protocol
from paper_evidence_ceiling_score import score_case
from fa_exp.io import read_json, read_jsonl, sha256_file, write_json, write_jsonl
from fa_exp.models.kev import KevSystemOne

ROOT = protocol.ROOT
OUT = ROOT / "results/kev_unfinetuned_dev/evidence"
FREEZE = ROOT / "data/splits/p3_formal_v1_freeze.json"
ARMS = ("natural", "compact")
AB = OUT/"read_value_ab"
REVISION = "formal-p3@12ecc66d265509fdc24f454f5acdbfb14ff3242f7e6ebf0f9f8ed9425e52395a"


def plan():
    freeze = read_json(FREEZE)
    meta = {m["trace_id"]:m for m in read_jsonl(ROOT/"results/p3_formal_v1/input_audit.jsonl")
            if m["split"] == "dev"}
    if set(meta) != set(freeze["splits"]["dev"]):
        raise ValueError("Unexpected public dev membership")
    traces = {r["trace_id"]:r for r in read_jsonl(ROOT/"data/processed/traces.jsonl") if r["trace_id"] in meta}
    enc = protocol.Encoder(ROOT / freeze["prompt_config"]["tokenizer_json"])
    used, menus, calls, mapping = set(), [], [], []
    rejected, selected, eligible, groups = Counter(), Counter(), Counter(), {}
    for arm in ARMS:
        buckets = defaultdict(list)
        for tid, m in meta.items():
            if arm == "natural" and m["truncated"] and len(m["truncation"]) >= 2:
                buckets[m["subset"]].append(tid)
            if arm == "compact" and not m["truncated"] and m["subset"] == "magentic-one" and m["candidate_count"] >= 5:
                buckets[tid.rsplit("_magentic-one_", 1)[0]].append(tid)
        groups[arm] = {k:len(v) for k,v in buckets.items()}
        eligible[arm] = sum(map(len, buckets.values()))
        for ids in buckets.values():
            ids.sort(key=protocol.order, reverse=True)
        while selected[arm] < protocol.GROUPS_PER_STRATUM and any(buckets.values()):
            for bucket in sorted(buckets):
                while buckets[bucket] and selected[arm] < protocol.GROUPS_PER_STRATUM:
                    tid = buckets[bucket].pop()
                    if meta[tid]["group_id"] in used:
                        continue
                    case = protocol.make_case(meta[tid], traces[tid], arm, enc, split="dev")
                    if case is None:
                        rejected[arm] += 1
                        continue
                    menu, requests, ids = case
                    menus.append(menu)
                    calls.extend(requests)
                    mapping.extend(ids)
                    used.add(menu["group_id"])
                    selected[arm] += 1
                    break
    if len(used) != len(menus) or len({c["trace_id"] for c in calls}) != len(calls):
        raise ValueError("Duplicate group or case")
    OUT.mkdir(exist_ok=True, parents=True)
    expected = {"public_plan.jsonl":menus, "requests.jsonl":calls, "case_map.jsonl":mapping}
    lock = OUT/"freeze.json"
    if lock.exists():
        old = read_json(lock)
        for filename, rows in expected.items():
            if rows != list(read_jsonl(OUT/filename)) or sha256_file(OUT/filename) != old["files"][filename]:
                raise ValueError(f"Changed evidence plan {filename}")
        return
    for filename, rows in expected.items():
        write_jsonl(OUT/filename, rows)
    write_json(lock, dict(split="dev", complete_dev=len(meta), request_count=len(calls), groups=len(menus),
                          selected=selected, before_menu_by_stratum=eligible, before_menu_by_family=groups,
                          rejected_menus=rejected, max_per_stratum=protocol.GROUPS_PER_STRATUM,
                          protocol_salt=protocol.SALT, max_actions=protocol.MAX_ACTIONS,
                          max_tokens=protocol.BUDGET, span_tokens=protocol.WINDOW,
                          frozen_split_sha256=sha256_file(FREEZE), menu_builder_sha256=sha256_file(protocol.__file__),
                          files={f:sha256_file(OUT/f) for f in expected}))


def display(stage, start, stop):
    """Restrict the reviewer's view to the specified blind reading stage."""
    menus = list(read_jsonl(OUT/"public_plan.jsonl"))
    first = {}
    if stage == "second":
        first = {r["trace_id"]:r["static_pair"][0] for r in read_jsonl(OUT/"reading_stage1.jsonl")}
        if set(first) != {m["trace_id"] for m in menus}:
            raise ValueError("Seal the first-stage choices for the complete cohort")
    for ix,m in enumerate(menus[start:stop],start):
        tid = m["trace_id"]
        def inline(s):
            return re.sub(r"\s+", " ", s)
        if stage == "first":
            print(ix, tid, inline(m["baseline_state"].split("\n\nFailed execution", 1)[0])[:380])
            bounds = protocol.body_ranges(m["baseline_state"])
            for a in m["actions"]:
                body = m["baseline_state"][slice(*bounds[a["step_id"]])]
                head, sep, tail = body.partition(protocol.MARK)
                print(a["id"], a["step_id"], a["agent_id"], ["early","late"][a["slot"]],
                      inline(head[:100]),"…",inline(head[-78:]) if sep else "", "…",inline(tail[-100:]))
            for k,(lo,hi) in bounds.items():
                print(k,inline(m["baseline_state"][lo:hi])[:45], end=" | ")
            print()
        else:
            a = next(a for a in m["actions"] if a["id"] == first[tid])
            print(ix, tid, a["id"], inline(a["text"]))


def run():
    prior = read_ab.DEST
    public_ab = prior/"public_cases.jsonl"
    ab_pins = read_json(prior/"freeze.json")
    if ab_pins["plan_sha256"] != sha256_file(public_ab) or ab_pins["experiment_code_sha256"] != sha256_file(read_ab.__file__):
        raise ValueError("Changed frozen public A/B plan or rollout")
    f = read_json(OUT/"freeze.json")
    for name, sha in f["files"].items():
        if sha256_file(OUT/name) != sha:
            raise ValueError(f"Changed public inputs: {name}")
    if sha256_file(OUT/"reading_stage1.jsonl") != "f6034f24b998414353772d13653a4240e816f47a03fbdcf97291e153be520b53" or sha256_file(OUT/"reading_sealed.jsonl") != "a95dadaeebe8fef5b5f856092b437c4e9d9e9c25a051c2b3eddbe62f47eb66e8":
        raise ValueError("Unexpected blind reading decisions")
    AB.mkdir(exist_ok=True)
    write_json(AB/"freeze.json", {**ab_pins, "checkpoint":{"tag":"zs_unmerged","model_revision":REVISION},
                                  "source":str(public_ab.relative_to(ROOT))})
    enc = protocol.Encoder(ROOT/read_json(FREEZE)["prompt_config"]["tokenizer_json"])
    db = sqlite3.connect(OUT/"native_calls.sqlite3",check_same_thread=False)
    db.execute("PRAGMA journal_mode=WAL")
    db.execute("CREATE TABLE IF NOT EXISTS calls (key TEXT PRIMARY KEY, payload TEXT NOT NULL)")
    db.execute("CREATE TABLE IF NOT EXISTS done (kind TEXT, id TEXT, result TEXT NOT NULL, PRIMARY KEY(kind,id))")
    db.commit()
    done = set(db.execute("SELECT kind,id FROM done"))
    jobs = Queue()
    for item in read_jsonl(OUT/"requests.jsonl"):
        if ("span",item["trace_id"]) not in done:
            jobs.put(("span", item))
    for item in sorted(read_jsonl(public_ab),key=lambda c:-len(c["base"])):
        if ("ab",item["trace_id"]) not in done:
            jobs.put(("ab", item))
    lock = threading.Lock()
    offline = threading.Event()
    urlfile = OUT.parent/"infrastructure/urls.txt"
    def worker(url):
        client = KevSystemOne(url,timeout=180)
        while not offline.is_set():
            try:
                kind, item = jobs.get_nowait()
            except Empty:
                return
            def ask(tid, purpose, req, expected=None):
                key = protocol.native_hash(req)
                with lock:
                    row = db.execute("SELECT payload FROM calls WHERE key=?", (key,)).fetchone()
                if row:
                    record = json.loads(row[0])
                else:
                    tokens = enc.count_request(req)
                    if expected is not None and expected != tokens or not 0 < tokens <= 8192:
                        raise ValueError("Unexpected input size")
                    start = time.monotonic()
                    body = client.predict(req)
                    prov = body["provenance"]
                    if (prov["checkpoint_identity"]["tag"] != "zs_unmerged" or prov["model_revision"] != REVISION
                            or prov["kernel_environment"]["dtype"] != "bfloat16" or body["usage"]["input_tokens"] != tokens):
                        raise ValueError("Unexpected native result")
                    if protocol.digest(prov["checkpoint_identity"]) != REVISION.split("@")[1]:
                        raise ValueError("Invalid native checkpoint fingerprint")
                    record = dict(key=key, trace_id=tid, kind=purpose,input_tokens=tokens,
                                  roundtrip_ms=(time.monotonic()-start)*1000,response=body,endpoint=url)
                    with lock:
                        db.execute("INSERT INTO calls VALUES (?,?)", (key,json.dumps(record)))
                        db.commit()
                ans = record["response"]["answers"][next(iter(req["questions"]))]
                if ans["probabilities"][ans["choice"]] != max(ans["probabilities"].values()):
                    raise ValueError("Invalid native best choice")
                return key, ans
            try:
                if kind == "span":
                    key, result = ask(item["trace_id"],kind,item["request"],item["input_tokens"])
                    if key != item["request_sha256"]:
                        raise ValueError("Changed span request")
                    result = dict(case_id=item["trace_id"],key=key,choice=result["choice"])
                else:
                    result = read_ab.run_case(item,ask)
                with lock:
                    id = item["trace_id"]
                    db.execute("INSERT INTO done VALUES (?,?,?)",(kind,id,json.dumps(result)))
                    db.commit()
            except (OSError, RuntimeError) as err:
                if "422" in str(err):
                    raise
                print("Retry endpoint",url,type(err).__name__,str(err)[:160],flush=True)
                jobs.put((kind,item))
                return
            except BaseException:
                offline.set()
                raise
    while not jobs.empty():
        urls = urlfile.read_text(encoding="utf-8-sig").strip().splitlines()[-4:] if urlfile.exists() else []
        if urls:
            with ThreadPoolExecutor(max_workers=len(urls)) as pool:
                list(pool.map(worker,urls))
        if not jobs.empty():
            time.sleep(4)
    counts = dict(db.execute("SELECT kind,count(*) FROM done GROUP BY kind"))
    if counts != {"ab":140,"span":f["request_count"]}:
        raise ValueError(f"Wrong completed case counts: {counts}")
    rows = [json.loads(v) for v, in db.execute("SELECT result FROM done WHERE kind='span' ORDER BY id")]
    mapping = {r["case_id"]:r for r in read_jsonl(OUT/"case_map.jsonl")}
    write_jsonl(OUT/"results.jsonl",({**r,**mapping[r["case_id"]]} for r in rows))
    branches = [json.loads(v) for v, in db.execute("SELECT result FROM done WHERE kind='ab' ORDER BY id")]
    write_jsonl(AB/"branches.jsonl",branches)
    write_jsonl(AB/"model_calls.jsonl",(json.loads(v) for v, in db.execute("SELECT payload FROM calls ORDER BY key")
                                       if json.loads(v)["kind"] != "span"))
    db.execute("PRAGMA wal_checkpoint(TRUNCATE)")
    db.close()


def evaluate_spans():
    labels = {r["trace_id"]:r for r in read_jsonl(OUT.parent/"evaluation/dev_labels.jsonl")}
    menus = list(read_jsonl(OUT/"public_plan.jsonl"))
    selected = {r["trace_id"]:r for r in read_jsonl(OUT/"reading_sealed.jsonl")}
    native = defaultdict(list)
    for row in read_jsonl(OUT/"results.jsonl"):
        native[row["trace_id"]].append(row)
    scores = {}
    for label in ("gold_steps","benchmark_gold_steps"):
        cases = []
        for m in menus:
            tid = m["trace_id"]
            gold = set(labels[tid][label])
            sc = score_case(m,native[tid],gold,set(m["criteria"]))
            if not sc["complete"]:
                raise ValueError(f"Incomplete span branches: {tid}")
            for mode in ("static","dynamic"):
                pair = selected[tid][mode+"_pair"]
                branch, = [b for b in sc["branches"] if set(b["subset"]) == set(pair)]
                sc[mode+"_hit"], sc[mode+"_choice"] = branch["hit"], branch["choice"]
            sc.update(stratum=m["stratum"], different_second=selected[tid]["static_pair"]!=selected[tid]["dynamic_pair"])
            cases.append(sc)
        write_jsonl(OUT/(label+"_per_trace.jsonl"),cases)
        def summarize(rows):
            return dict(n=len(rows),at_most=[sum(r["hit_at_most"][i] for r in rows) for i in range(3)],
                        needs_two=sum(r["needs_two"] for r in rows),static=sum(r["static_hit"] for r in rows),
                        dynamic=sum(r["dynamic_hit"] for r in rows),different_second=sum(r["different_second"] for r in rows),
                        static_only=sum(r["static_hit"] and not r["dynamic_hit"] for r in rows),
                        dynamic_only=sum(r["dynamic_hit"] and not r["static_hit"] for r in rows),
                        initial_correct_can_be_harmed=sum(r["baseline_hit"] and any(not b["hit"] for b in r["branches"]) for r in rows))
        scores[label]={k:summarize(group) for k,group in [("all",cases)]+[(arm,[r for r in cases if r["stratum"]==arm]) for arm in ARMS]}
    write_json(OUT/"summary.json",dict(scores=scores,model=REVISION,source=sha256_file(OUT/"results.jsonl"),
                                       blind_selections_sha256=sha256_file(OUT/"reading_sealed.jsonl"),
                                       freeze_sha256=sha256_file(OUT/"freeze.json")))


def evaluate():
    evaluate_spans()
    import score_dev_read_value_ab as ab_score
    ab_score.DEST=AB
    ab_score.PLAN=read_ab.PLAN
    ab_score.main()
    labels = {r["trace_id"]:r for r in read_jsonl(OUT.parent/"evaluation/dev_labels.jsonl")}
    branches = list(read_jsonl(AB/"branches.jsonl"))
    metrics = {}
    for field in ("gold_steps","benchmark_gold_steps"):
        rows = []
        for b in branches:
            gold = set(labels[b["trace_id"]][field])
            pred = dict(base=b["base"], A=b["A"]["pred_step"], B=b["B"]["pred_step"])
            rows.append(dict(trace_id=b["trace_id"], base=pred["base"] in gold, A=pred["A"] in gold,
                             B=pred["B"] in gold, outside=not gold.intersection(b["seeds"]),
                             different_prediction=pred["A"] != pred["B"],
                             opened_gold={k:bool(gold.intersection(b[k]["opened"])) for k in ("A","B")}))
        metrics[field]=dict(n=len(rows),correct={k:sum(r[k] for r in rows) for k in ("base","A","B")},
                            initial_top3_missed=sum(r["outside"] for r in rows),
                            opened_gold_outside={k:sum(r["outside"] and r["opened_gold"][k] for r in rows) for k in ("A","B")},
                            final_gold_outside={k:sum(r["outside"] and r[k] for r in rows) for k in ("A","B")},
                            A_vs_base=ab_score.paired(rows,"A","base"), B_vs_base=ab_score.paired(rows,"B","base"),
                            B_vs_A=ab_score.paired(rows,"B","A"), different_prediction=sum(r["different_prediction"] for r in rows))
    write_json(AB/"dual_label_summary.json",metrics)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("mode", choices=("plan", "first", "second","run","score"))
    cli.add_argument("start", type=int, nargs="?", default=0)
    cli.add_argument("stop", type=int, nargs="?", default=100)
    args = cli.parse_args()
    if args.mode == "plan":
        plan()
        print(read_json(OUT/"freeze.json")["selected"], read_json(OUT/"freeze.json")["request_count"])
    elif args.mode in ("first","second"):
        display(args.mode, args.start, args.stop)
    elif args.mode == "run":
        run()
    else:
        evaluate()
