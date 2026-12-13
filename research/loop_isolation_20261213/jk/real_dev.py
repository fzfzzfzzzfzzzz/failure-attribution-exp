"""Replay two already-computed KEV selectors on the public Pro development IDs.

Read only public requests, archived outputs, manifests and the read-only
decision database. Never consult supervision or run a model. The final choice
among endpoints does not enter either shortlist.
"""
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import sqlite3

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
DEV = HERE.parent / "pro/dev/inputs.jsonl"
OLD = ROOT / "results/kev_unfinetuned_dev"
WALK = OLD / "walks"
TREE = ROOT / "results/kev_liu_tree_who_dev"
ARMS = ("dependency", "temporal")


def read(path):
    return json.loads(path.read_bytes())


def rows(path):
    return [json.loads(line) for line in path.read_bytes().splitlines()]


def sha(path):
    return sha256(path.read_bytes()).hexdigest()


def unique(path, key):
    data = rows(path)
    out = {r[key]: r for r in data}
    assert len(out) == len(data)
    return out


def encode(record):
    return json.dumps(record, ensure_ascii=False, separators=(",", ":")).encode()


def save(path, data):
    if path.exists():
        if path.read_bytes() != data:
            raise ValueError(f"Existing archive differs: {path}")
    else:
        with path.open("xb") as f:
            f.write(data)
    return sha(path)


def full_state(case):
    parts = [f"{s['step_id']} | Agent {s['agent_id'] or 'environment'} | {s['kind']}\n{s['content']}"
             for s in case["steps"]]
    return "Task:\n" + case["task_query"] + "\n\nFailed execution, in chronological order:\n" + "\n\n".join(parts)


def replay(case, row, arm, seed, state, decisions, revision):
    """Reconstruct the path from the original full-context neighborhood decisions."""
    steps = [s["step_id"] for s in case["steps"]]
    path, keys = [seed], []
    while True:
        at = path[-1]
        neighbors = (case["dependency_parents"][at] + case["dependency_children"][at]
                     if arm == "dependency" else case["temporal_neighbors"][at])
        ids = {at, *neighbors}
        options = {s: row["menu"][s] for s in steps if s in ids and s in row["menu"]}
        if len(options) == 1:
            stop = "no_eligible_neighbor"
            break
        req = dict(model="kev-4b", state=state, questions={"decisive_step": dict(
            type="choice", instructions=row["instruction"], criteria=options)})
        key = sha256(encode(req)).hexdigest()
        ans = decisions[key]
        keys.append(key)
        assert ans["key"] == key and ans["dtype"] == "bfloat16" and ans["model_revision"] == revision
        z, win = ans["probabilities"], ans["choice"]
        assert list(z) == list(options) and z[win] == max(z.values())
        if z[win] <= z[at]:
            stop = "no_strict_improvement"
            break
        if win in path:
            stop = "cycle"
            break
        path.append(win)
    return path, keys, stop


def main():
    cohort = read(HERE.parent/"pro/manifest.json")["partitions"]["dev"]
    dev = unique(DEV, "qid")
    assert sha(DEV) == cohort["inputs_sha256"] and len(dev) == cohort["n"] == 134
    public = unique(OLD/"public_inputs.jsonl", "trace_id")
    bases = unique(OLD/"base_predictions.jsonl", "trace_id")
    walks = unique(WALK/"results.jsonl", "trace_id")
    ref = read(OLD/"public_manifest.json")
    manifest = read(WALK/"manifest.json")
    audit = read(WALK/"audit.json")
    tree = read(TREE/"freeze_manifest.json")
    assert manifest["split"] == "dev" and manifest["tag"] == "zs_unmerged"
    assert audit["status"] == "passed" and audit["model_revision"] == manifest["model_revision"] == ref["model_revision"]
    assert len(walks) == 140 and walks.keys() == public.keys() == bases.keys() and dev.keys() <= walks.keys()
    assert sha(OLD/"public_inputs.jsonl") == ref["public_inputs_sha256"] == manifest["input_sha256"] == tree["public_sha256"]
    assert sha(OLD/"base_predictions.jsonl") == ref["base_sha256"]
    assert sha(WALK/"results.jsonl") == audit["trace_sha256"] == tree["archive_sha256"]
    assert sha(WALK/"manifest.json") == audit["manifest_sha256"]
    assert sha(TREE/"policies.jsonl") == tree["policies_sha256"]
    dbpath = WALK/"decisions.sqlite3"
    assert sha(dbpath) == audit["database_sha256"] == tree["response_db_sha256"]
    versions = [ROOT/"scripts"/name for name in ("kev_unfinetuned_dev_walks.py",
                "kev_recursive_train_run.py","kev_recursive_full_run.py")]
    for src in versions:
        assert sha(src) == manifest["implementation"][src.name]
    with sqlite3.connect(dbpath.as_uri()+"?mode=ro&immutable=1", uri=True) as db:
        decisions = {k: json.loads(s) for k,s in db.execute("SELECT key,response FROM decisions")}
    assert len(decisions) == audit["distinct_requests"]
    policies = {(x["trace_id"],x["arm"]): x for x in rows(TREE/"policies.jsonl")}
    outputs, long_rows = [], []
    calls = {a: [] for a in ARMS}
    for qid, row in dev.items():
        assert set(row) == {"qid","state","instruction","question_id","menu"} and row["question_id"]=="decisive_step"
        case, walk = public[qid], walks[qid]
        order = list(row["menu"])
        assert list(row["menu"].items()) == list(case["criteria"].items())
        source = read(ROOT/"data/processed/p3_formal_v1/dev"/(qid+".json"))
        q = source["questions"]["decisive_step"]
        assert source["state"] == row["state"] and q["instructions"] == row["instruction"]
        assert list(q["criteria"].items()) == list(row["menu"].items())
        assert sha256(json.dumps(source,ensure_ascii=False).encode()).hexdigest() == case["base_request_sha256"] == bases[qid]["request_sha256"]
        initial = bases[qid]["response"]["answers"]["decisive_step"]
        seeds = sorted(order, key=lambda k: (-initial["probabilities"][k], k != initial["choice"]))[:3]
        assert seeds == walk["top3"] == case["baseline_ranked"][:3] and len(seeds) == 3
        state = full_state(case)
        same = state == row["state"]
        if not same:
            assert len(state) > len(row["state"])
            long_rows.append(dict(qid=qid, p3_chars=len(row["state"]), selector_chars=len(state)))
        menus = {}
        for arm in ARMS:
            branches = walk["full"]["branches"][arm]
            assert [b["seed"] for b in branches] == seeds
            ends = set()
            for b in branches:
                path, keys, stop = replay(case,row,arm,b["seed"],state,decisions,manifest["model_revision"])
                assert path == b["path"] and stop == b["stop"]
                assert keys == [turn["judgment"] for turn in b["rounds"]]
                ends.add(path[-1])
                calls[arm].extend(keys)
            policy = policies[qid,"full_"+arm+"_guard"]
            assert policy["state_sha256"] == sha256(state.encode()).hexdigest()
            menus[arm] = [s for s in order if s in ends]
            assert menus[arm] == policy["candidates"] and set(menus[arm]) == ends and 1 <= len(ends) <= 3
        outputs.append(dict(qid=qid, menus=menus, same_text=same))
    assert len(long_rows) == cohort["compressed"]
    groups = {public[q]["group_id"] for q in dev}
    assert len(groups) == cohort["groups"] == 65
    def stats(items, arm):
        sizes = [len(x["menus"][arm]) for x in items]
        lengths = [len(dev[x["qid"]]["menu"]) for x in items]
        return dict(n=len(items), groups=len({public[x["qid"]]["group_id"] for x in items}),
                    sizes=dict(sorted(Counter(sizes).items())), singleton=sizes.count(1),
                    no_shrink=sum(a==b for a,b in zip(sizes,lengths)),
                    shorter_multi=sum(1<a<b for a,b in zip(sizes,lengths)),
                    initial_kev_choice_kept=sum(walks[x["qid"]]["baseline"] in x["menus"][arm] for x in items))
    details = {}
    for arm in ARMS:
        distinct = set(calls[arm])
        details[arm] = dict(all=stats(outputs,arm), same_text=stats([x for x in outputs if x["same_text"]],arm),
                            longer_selector=stats([x for x in outputs if not x["same_text"]],arm),
                            archived_neighborhood_calls=len(calls[arm]), unique_neighborhood_calls=len(distinct),
                            max_neighborhood_tokens=max(decisions[k]["tokens"] for k in distinct))
    sources = [DEV, HERE.parent/"pro/manifest.json", OLD/"public_manifest.json", OLD/"public_inputs.jsonl",
               OLD/"base_predictions.jsonl", WALK/"manifest.json", WALK/"audit.json", WALK/"results.jsonl",
               dbpath, TREE/"policies.jsonl", TREE/"freeze_manifest.json", *versions]
    content = b"".join(encode(item)+b"\n" for item in outputs)
    result = dict(split="Pro dev", traces=len(outputs), groups=len(groups), archive_traces=len(walks),
                  same_text=len(outputs)-len(long_rows), longer_selector=len(long_rows),
                  longer_selector_rows=long_rows, arms=details, model_revision=manifest["model_revision"],
                  selector="Archived stock KEV Top-3 seeds on the frozen P3 request, then three full-history walks per arm. Keep unique final steps in original candidate order. No terminal judgment used.",
                  limitation="Both selectors depend on stock KEV and share seeds. same_text compares the full public history used by the selector with the frozen P3 state, which may be compressed. Report both strata.",
                  checks="Base P3 request hashes, candidates, seeds, full text, neighborhood request hashes, complete routes and stops, and archived policy candidates verified. No labels or new model calls.",
                  archived_initial_calls=len(dev), distinct_neighborhood_calls=len(set().union(*calls.values())),
                  sources_sha256={p.relative_to(ROOT).as_posix(): sha(p) for p in sources},
                  script_sha256=sha(Path(__file__)), menus_sha256=save(HERE/"real_dev.jsonl",content))
    save(HERE/"real_dev_audit.json", (json.dumps(result,indent=2,ensure_ascii=False)+"\n").encode())
    print(result["menus_sha256"], details)


if __name__=="__main__":
    main()
