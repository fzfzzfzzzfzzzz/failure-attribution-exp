"""Project public raw log evidence and choose edges by their effect on the top step."""

from collections import defaultdict
from dataclasses import asdict
import re

from fa_exp.data.ingest import decode
from fa_exp.data.sanitize import observable_text
from fa_exp.io import read_json, read_jsonl, sha256_file
from p5_edge import Link, enriched_edges, semantic_scores
from p5_graph import ARTIFACT, Step, propagation_scores, rank_candidates


ARGS = frozenset({"query", "question", "url", "path", "target_id", "input_field_id", "text_value", "recipient_name"})
ROLES = frozenset({"user", "system", "human", "environment"})
WEIGHTS = {"recorded_call_reply": .98, "recorded_message_reply": .98, "stage_handoff": .88,
           "round_dispatch": .80, "browser_observation_handoff": .62, "observed_artifact_reference": .78,
           "exact_code_reuse": .90, "observed_answer_match": .55}
BOXED = re.compile(r'\\boxed\s*\{\s*([A-Z])\s*\}|(?i:final answer|answer)\s*[:=]\s*\**\(?([A-Z])\b')
CODE = re.compile(r'```[^\n]*\n(.*?)```', re.S)


def scalar(value):
    return value if type(value) in (str, int) else None


def public_log_entry(entry, header, parent=None):
    """Keep only observed action arguments and structure. Never serialize the raw row."""
    metadata = {key: scalar(entry.get(key)) for key in ("round", "position", "stage", "role", "id",
                                                       "tool_call_id", "reply_to", "in_reply_to")}
    if parent is not None:
        metadata["round"] = scalar(parent.get("round"))
    calls = []
    for action in entry.get("tool_actions") or entry.get("tool_calls") or []:
        if not isinstance(action, dict):
            continue
        function = action.get("function") if isinstance(action.get("function"), dict) else {}
        args = action.get("args") or action.get("arguments") or function.get("arguments")
        if isinstance(args, str):
            try:
                args = decode(args)
            except ValueError:
                args = {}
        arguments = {key: str(value)[:300] for key, value in args.items()
                     if key in ARGS and scalar(value) is not None} if isinstance(args, dict) else {}
        name = scalar(action.get("name")) or scalar(function.get("name"))
        if name:
            calls.append(dict(name=str(name), type=scalar(action.get("type")),
                              id=scalar(action.get("id")) or scalar(action.get("call_id")), args=arguments))
    if header["kind"] == "final_answer" or not header["agent_id"]:
        text = entry.get("content") or entry.get("output") or ""
    else:
        text = entry.get("output") or entry.get("content") or ""
    return dict(step_id=header["step_id"], text=str(text), calls=calls, **metadata)


def load_public_logs(root, cases, canonical):
    wanted = {case["trace_id"]: case for case in cases}
    mappings = defaultdict(dict)
    for row in read_jsonl(root / "data/processed/step_mapping.jsonl"):
        if row["trace_id"] in wanted:
            mappings[row["trace_id"]][row["canonical_step_id"]] = row["source_locator"]

    pro_ids = {key for key in wanted if not key.startswith("ww-")}
    pro_logs = {}
    if pro_ids:
        path = root / "data/raw/whowhen_pro/data/text.jsonl"
        sources = read_json(root / "data/raw/sources.json")
        expected = next(row["sha256"] for row in sources if row.get("file") == "data/text.jsonl")
        if sha256_file(path) != expected:
            raise ValueError("the original Pro log archive changed")
        for row in read_jsonl(path):
            if row["id"] in pro_ids:
                pro_logs[row["id"]] = decode(row["trajectory"])
    ww_hashes = {row["path"]: row["sha256"] for row in read_json(root / "data/splits/frozen_manifest.json")["ww_files"]}
    for trace_id, case in wanted.items():
        source = mappings[trace_id]
        headers = case["headers"]
        if set(source) != {header["step_id"] for header in headers}:
            raise ValueError(f"missing raw step mapping for {trace_id}")
        projected = []
        if trace_id in pro_logs:
            trajectory = pro_logs[trace_id]
            for header, canonical_step in zip(headers, canonical[trace_id], strict=True):
                coords = source[header["step_id"]].split("/")
                if len(coords) not in (2, 4) or coords[0] != "trajectory":
                    raise ValueError(f"invalid raw locator {coords}")
                outer = trajectory[int(coords[1])]
                entry = outer["turns"][int(coords[3])] if len(coords) == 4 else outer
                if observable_text(entry) != canonical_step["content"]:
                    raise ValueError(f"raw log does not match canonical public text for {trace_id}")
                item = public_log_entry(entry, header, parent=outer if len(coords) == 4 else None)
                if len(coords) == 4 and item["position"] is None:
                    item["position"] = int(coords[3])
                projected.append(item)
        elif trace_id.startswith("ww-"):
            directory = "Hand-Crafted" if case["subset"] == "handcrafted" else "Algorithm-Generated"
            filename = source[headers[0]["step_id"]].split("#/history/", 1)[0]
            path = root / "vendor/who_when/Who&When" / directory / filename
            if sha256_file(path) != ww_hashes[path.relative_to(root).as_posix()]:
                raise ValueError(f"original Who&When log changed: {trace_id}")
            history = read_json(path)["history"]
            for header, canonical_step in zip(headers, canonical[trace_id], strict=True):
                coordinate = int(source[header["step_id"]].split("#/history/", 1)[1])
                entry = history[coordinate]
                if str(entry.get("content", "")) != canonical_step["content"]:
                    raise ValueError(f"raw log does not match canonical public text for {trace_id}")
                projected.append(public_log_entry(entry, header))
        else:
            raise ValueError(f"raw trajectory not found: {trace_id}")
        case["raw_steps"] = projected


def refs(text):
    return {match.rstrip(".,;:)") for match in ARTIFACT.findall(text)}


def code_blocks(text):
    for block in CODE.findall(text):
        lines = tuple(line.strip() for line in block.splitlines() if line.strip())
        if len(lines) >= 4:
            yield lines


def answer_letter(text):
    results = BOXED.findall(text)
    return (results[-1][0] or results[-1][1]) if results else None


def raw_graph(case, visible, baseline, task):
    observations = case["raw_steps"]
    steps = []
    for step, raw in zip(visible, observations, strict=True):
        if step.id != raw["step_id"]:
            raise ValueError("public raw steps are misaligned")
        text = raw["text"]
        for action in raw["calls"]:
            arguments = ", ".join(f"{key}={value}" for key, value in sorted(action["args"].items()))
            text += f"\nObserved tool call: {action['name']}({arguments})"
        steps.append(Step(step.id, step.actor, step.kind, text))
    # Reuse the old public text rules on uncompressed observations as well.
    links = {(edge.source, edge.target): edge for edge in enriched_edges(steps, baseline)}

    def add(source, target, reason):
        key = source, target
        previous = links.get(key)
        weight = max(WEIGHTS[reason], previous.weight if previous else 0)
        evidence = tuple(sorted({reason, *(previous.evidence if previous else ())}))
        links[key] = Link(source, target, weight, evidence)

    message_ids, call_ids, artifacts, programs = {}, {}, {}, {}
    task_refs = refs(task)
    latest_round = max((item["round"] for item in observations if isinstance(item["round"], int)), default=None)
    latest_control = {}
    previous = None
    for step, raw in zip(steps, observations, strict=True):
        for key in ("reply_to", "in_reply_to"):
            if raw[key] in message_ids:
                add(message_ids[raw[key]], step.id, "recorded_message_reply")
        if raw["tool_call_id"] in call_ids:
            add(call_ids[raw["tool_call_id"]], step.id, "recorded_call_reply")
        if raw["id"] is not None:
            message_ids[raw["id"]] = step.id
        for action in raw["calls"]:
            if action["id"] is not None:
                call_ids[action["id"]] = step.id

        if case["subset"] == "magentic-one" and raw["round"] is not None:
            if step.actor.casefold() == "orchestrator":
                latest_control[raw["round"]] = step.id
                if previous and previous[1]["calls"] and previous[1]["text"]:
                    add(previous[0].id, step.id, "browser_observation_handoff")
            elif raw["round"] in latest_control:
                add(latest_control[raw["round"]], step.id, "round_dispatch")

        if previous and case["subset"] in {"metagpt", "macnet"}:
            stages = {("architect", "engineer"), ("engineer", "reviewer"),
                      ("author", "critic"), ("critic", "rewriter"), ("rewriter", "sink")}
            if (previous[1]["role"], raw["role"]) in stages:
                add(previous[0].id, step.id, "stage_handoff")

        for ref in sorted(refs(raw["text"]) - task_refs):
            if ref in artifacts:
                add(artifacts[ref], step.id, "observed_artifact_reference")
            if raw["calls"] or "file" in raw["text"].casefold() or "saved" in raw["text"].casefold():
                artifacts[ref] = step.id
        for block in set(code_blocks(raw["text"])):
            if block in programs:
                add(programs[block], step.id, "exact_code_reuse")
            programs[block] = step.id
        if (step.kind == "final_answer" and case["subset"] in {"debate", "dylan"}
                and re.fullmatch(r"[A-Z]", raw["text"].strip()) and latest_round is not None):
            for prior in observations:
                if prior["round"] == latest_round and answer_letter(prior["text"]) == raw["text"].strip():
                    add(prior["step_id"], step.id, "observed_answer_match")
        previous = step, raw
    return steps, [links[key] for key in sorted(links)]


def impact_edges(steps, links, anchor, candidates, probabilities, strength):
    """Keep edges for which a plausible accepted judgment changes the top step."""
    base, paths = propagation_scores(steps, links, anchor, weighted=True)
    ranked, _ = rank_candidates(candidates, probabilities, base, strength)
    top = ranked[0]
    impacts = []
    for link in links:
        if paths.get(link.source) != link.target and link.target not in ranked[:3]:
            continue
        alternatives = {}
        for label in ("introduced", "propagated", "corrected"):
            decision = dict(choice=label, accepted=True, probabilities={label: .85})
            scores, _ = semantic_scores(steps, links, anchor, {(link.source, link.target): decision})
            new_rank, _ = rank_candidates(candidates, probabilities, scores, strength)
            if new_rank[0] != top:
                alternatives[label] = new_rank[0]
        if alternatives:
            impacts.append(dict(link=asdict(link), alternatives=alternatives))
    impacts.sort(key=lambda row: (-len(row["alternatives"]), -row["link"]["weight"],
                                  row["link"]["source"], row["link"]["target"]))
    return ranked, impacts
