"""Freeze a label-blind 0/1/2-span reading assay on real P3 training tasks."""
import hashlib
import itertools
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from fa_exp.io import digest, read_json, read_jsonl, sha256_file, write_json, write_jsonl
from fa_exp.prompts.build import Encoder

DEST = ROOT / "results/paper_evidence_ceiling_20261127"
MARK = "\n[...omitted...]\n"
HEADER = re.compile(r"(?m)^(s\d{4,}) \| Agent [^\n]*\n")
SALT = "evidence-ceiling-20261127-v1"
GROUPS_PER_STRATUM = 16
MAX_ACTIONS = 4
WINDOW = 128
BUDGET = 8192


def order(value):
    return digest([SALT, value])


def native_hash(request):
    return hashlib.sha256(json.dumps(request, ensure_ascii=False).encode()).hexdigest()


def body_ranges(state):
    headers = list(HEADER.finditer(state, state.index("\nFailed execution, in chronological order:\n")))
    return {h[1]: (h.end(), headers[i + 1].start() - 2 if i + 1 < len(headers) else len(state))
            for i, h in enumerate(headers)}


def replace_bodies(state, bounds, replacements):
    for sid, body in sorted(replacements.items(), key=lambda kv: bounds[kv[0]][0], reverse=True):
        start, end = bounds[sid]
        state = state[:start] + body + state[end:]
    return state


def make_case(meta, trace, stratum, enc, *, split="train"):
    tid = meta["trace_id"]
    path = ROOT / "data/processed/p3_formal_v1" / split / (tid + ".json")
    req = read_json(path)
    if set(req) != {"model", "questions", "state"} or set(req["questions"]["decisive_step"]) != {"type", "criteria", "instructions"}:
        raise ValueError("Unexpected inference request")
    if native_hash(req) != meta["request_sha256"]:
        raise ValueError("Unfrozen input " + tid)
    state = req["state"]
    bounds = body_ranges(state)
    replacements, catalogue = {}, []
    for step in trace["steps"]:
        sid, raw = step["step_id"], step["content"]
        lo, hi = bounds[sid]
        frozen_body = state[lo:hi]
        if stratum == "compact":
            if frozen_body != raw:
                raise ValueError("Compact stratum requires intact original")
            offsets = enc.tokenizer.encode(raw, add_special_tokens=False).offsets
            if len(offsets) < 96:
                continue
            start, end = offsets[47][1], offsets[-16][0]
            replacements[sid] = raw[:start] + MARK + raw[end:]
        else:
            if frozen_body.count(MARK) != 1 or MARK in raw:
                continue
            head, tail = frozen_body.split(MARK)
            tail = tail.split("\n[observed error excerpt] ")[0]
            if not raw.startswith(head.rstrip("\ufffd")) or not raw.endswith(tail.lstrip("\ufffd")):
                continue
            start, end = len(head.rstrip("\ufffd")), len(raw) - len(tail.lstrip("\ufffd"))
        gap = raw[start:end]
        parts = enc.tokenizer.encode(gap, add_special_tokens=False).offsets
        if len(parts) < 48:
            continue
        positions = [0]
        if len(parts) >= 2 * WINDOW + 16:
            positions.append(len(parts) - WINDOW)
        for ix, pos in enumerate(positions):
            left = start + parts[pos][0]
            right = start + parts[min(pos + WINDOW, len(parts)) - 1][1]
            text = raw[left:right]
            catalogue.append(dict(step_id=sid, agent_id=step["agent_id"], text=text,
                                  start=left, end=right, slot=ix, gap_tokens=len(parts)))
    base = replace_bodies(state, bounds, replacements)
    # One span per step before picking a second span from the same step.
    # Longer missing regions take priority. Stable ID breaks ties without gold or scores.
    catalogue.sort(key=lambda a: (a["slot"], -a["gap_tokens"], a["step_id"]))
    actions = []
    for a in catalogue:
        if a["text"] in base or any(a["text"] in b["text"] or b["text"] in a["text"] for b in actions):
            continue
        actions.append({**a, "id": "p" + str(len(actions) + 1)})
        if len(actions) == MAX_ACTIONS:
            break
    if len(actions) < 3 or len({a["step_id"] for a in actions}) < 2:
        return None
    base_bounds = body_ranges(base)
    calls, mapping = [], []
    for n in range(3):
        for chosen in itertools.combinations(actions, n):
            by_step = defaultdict(list)
            for a in chosen:
                by_step[a["step_id"]].append(a)
            patches = {}
            for sid, items in by_step.items():
                lo, hi = base_bounds[sid]
                restored = MARK + MARK.join(a["text"] for a in sorted(items, key=lambda k: k["start"])) + MARK
                patches[sid] = base[lo:hi].replace(MARK, restored, 1)
            body = {**req, "state": replace_bodies(base, base_bounds, patches)}
            size = enc.count_request(body)
            if size > BUDGET:
                return None
            subset = [a["id"] for a in chosen]
            case_id = tid + "__" + ("_".join(subset) if subset else "zero")
            calls.append(dict(trace_id=case_id, request=body, request_sha256=native_hash(body), input_tokens=size))
            mapping.append(dict(case_id=case_id, trace_id=tid, subset=subset))
    menu = dict(trace_id=tid, group_id=meta["group_id"], stratum=stratum, framework=meta["subset"],
                criteria=list(req["questions"]["decisive_step"]["criteria"]),
                criteria_descriptions=req["questions"]["decisive_step"]["criteria"], baseline_state=base,
                baseline_tokens=calls[0]["input_tokens"], original_tokens=meta["input_tokens"], actions=actions)
    return menu, calls, mapping


def main():
    if (DEST / "freeze.json").exists():
        raise FileExistsError("This assay is frozen.")
    f = read_json(ROOT / "data/splits/p3_formal_v1_freeze.json")
    enc = Encoder(ROOT / f["prompt_config"]["tokenizer_json"])
    meta = {r["trace_id"]: r for r in read_jsonl(ROOT / "results/p3_formal_v1/input_audit.jsonl")
            if r["split"] == "train"}
    if set(meta) != set(f["splits"]["train"]):
        raise ValueError("Training membership differs")
    traces = {r["trace_id"]: r for r in read_jsonl(ROOT / "data/processed/traces.jsonl") if r["trace_id"] in meta}
    menus, calls, mapping, used = [], [], [], set()
    stats = Counter()
    for stratum in ("natural", "compact"):
        buckets = defaultdict(list)
        for tid, r in meta.items():
            if stratum == "natural" and r["truncated"] and len(r["truncation"]) >= 2:
                buckets[r["subset"]].append(tid)
            if stratum == "compact" and not r["truncated"] and r["subset"] == "magentic-one" and r["candidate_count"] >= 5:
                buckets[tid.rsplit("_magentic-one_", 1)[0]].append(tid)
        for ids in buckets.values():
            ids.sort(key=order, reverse=True)
        count = 0
        while count < GROUPS_PER_STRATUM and any(buckets.values()):
            for bucket in sorted(buckets):
                while buckets[bucket] and count < GROUPS_PER_STRATUM:
                    tid = buckets[bucket].pop()
                    if meta[tid]["group_id"] in used:
                        continue
                    case = make_case(meta[tid], traces[tid], stratum, enc)
                    if case is None:
                        stats[stratum + "_rejected_menu_or_budget"] += 1
                        continue
                    menu, requests, ids = case
                    menus.append(menu)
                    mapping.extend(ids)
                    calls.extend(requests)
                    used.add(menu["group_id"])
                    count += 1
                    break
        if count != GROUPS_PER_STRATUM:
            raise RuntimeError(f"Only {count} eligible {stratum} tasks")
    old_plan = read_json(ROOT / "results/paper_terminal_contradiction_v1/literal/public_plan.json")
    plan = {k: old_plan[k] for k in ("split", "tag", "checkpoint", "source", "p3_protocol_hash")}
    if plan["p3_protocol_hash"] != digest(f):
        raise ValueError("Checkpoint protocol mismatch")
    plan.update(budget=BUDGET, cases=sorted(calls, key=lambda x: order(x["trace_id"])))
    write_jsonl(DEST / "public_plan.jsonl", menus)
    write_jsonl(DEST / "case_map.jsonl", mapping)
    write_json(DEST / "public_requests.json", plan)
    write_json(DEST / "freeze.json", dict(
        files={p:sha256_file(DEST/p) for p in ("public_plan.jsonl", "public_requests.json", "case_map.jsonl")},
        builder=sha256_file(__file__), observations=len(calls), traces=len(menus), stats=dict(stats),
        seed=SALT, budgets=[0,1,2], request_budget=BUDGET, span_budget=WINDOW, max_actions=MAX_ACTIONS,
        target="Archived training step label; complete per-trace oracle over a finite public span menu.",
        natural="Original P3 public request for zero, restore only verbatim spans from omitted regions.",
        compact="Original-P3-intact tool traces; controlled preview keeps first 48 / last 16 tokens of steps >=96 tokens.",
        selection="Unique official task groups, salted hash order, round-robin frameworks (natural) or task families (compact). At least three spans from at least two steps; all subsets must fit 8192.",
        routing="Pre-outcome static pair and first-conditioned second choice; blind text audit requires a new, uniquely discriminating pointer and a diagnostically relevant target; indistinguishable necessity is reported separately."))
    print(len(menus), len(calls), (DEST / "public_requests.json").stat().st_size, sha256_file(DEST/"public_requests.json"))


if __name__ == "__main__":
    main()
