"""Extract short, observable details from edges that distinguish candidate paths."""

from collections import defaultdict
import re

from p5_graph import WORD
from p5_raw_edges import refs
from p5_union_pilot import BUDGET


APPENDIX_BUDGET = 512
HEADING = "\n\nAdditional observed details on dependency paths:\n"
CALL_EDGES = {"recorded_call_reply", "tool_call_result", "named_tool_result", "browser_observation_handoff",
              "round_dispatch"}
REPLY_EDGES = {"recorded_message_reply", "tool_call_result", "recorded_call_reply", "named_tool_result",
               "browser_observation_handoff", "round_dispatch", "stage_handoff", "routing_reply",
               "addressed_reply", "explicit_step_reply", "exact_code_reuse"}
ARTIFACT_EDGES = {"observed_artifact_reference", "artifact_write_read", "artifact_reuse"}
FRAGMENT = re.compile(r"\S+(?:[ \t]+\S+){0,23}")


def compact(text):
    return " ".join(text.split())


def phrases(text):
    words = WORD.findall(text.casefold())
    return set(zip(words, words[1:], words[2:], words[3:]))


def displayed_steps(state, steps):
    excerpt = state.split("\n\nInferred producer-to-consumer dependencies.", 1)[0]
    headers = {f"{step.id} | Agent {step.actor}": step.id for step in steps}
    shown = defaultdict(list)
    current = None
    for line in excerpt.splitlines():
        if line in headers:
            current = headers[line]
        elif current:
            shown[current].append(line)
    return {key: compact("\n".join(lines)) for key, lines in shown.items()}


def reply_fragments(text, shown, task_phrases, encoder):
    for match in FRAGMENT.finditer(text):
        snippet = match[0]
        shared = phrases(snippet) - task_phrases
        if shared and len(encoder.ids(snippet)) <= 64:
            yield snippet, shared, compact(snippet) not in shown


def matched_reply(source, target, shown, task_phrases, encoder):
    left = list(reply_fragments(source["text"], shown.get(source["step_id"], ""), task_phrases, encoder))
    right = list(reply_fragments(target["text"], shown.get(target["step_id"], ""), task_phrases, encoder))
    index = defaultdict(set)
    for i, (_, keys, _) in enumerate(right):
        for key in keys:
            index[key].add(i)
    best, result = None, None
    for i, (first, keys, new) in enumerate(left):
        matches = {j for key in keys for j in index.get(key, ())}
        for j in sorted(matches):
            second, other_keys, other_new = right[j]
            if not (new or other_new):
                continue
            rank = (len(keys & other_keys), new + other_new, -i, -j)
            if best is None or rank > best:
                best, result = rank, (first, second)
    return result


def path_details(task, raw_steps, steps, pool, paths, excerpt, encoder):
    """Append call and artifact links and exact reply excerpts from distinct paths."""
    by_id = {row["step_id"]: row for row in raw_steps}
    shown = displayed_steps(excerpt["state"], steps)
    by_edge = {}
    for candidate in pool:
        for distance, edge in enumerate(paths.get(candidate, [])):
            record = by_edge.setdefault((edge.source, edge.target), (set(), distance, set(edge.evidence)))
            record[0].add(candidate)
            if distance < record[1]:
                by_edge[edge.source, edge.target] = (record[0], distance, record[2])

    task_refs, task_phrases = refs(task), phrases(task)
    options = []
    for (source_id, target_id), (candidates, distance, evidence) in by_edge.items():
        if len(candidates) == len(pool):
            continue
        source, target = by_id[source_id], by_id[target_id]

        if evidence & ARTIFACT_EDGES:
            shared_refs = (refs(source["text"]) & refs(target["text"])) - task_refs
            for ref in sorted(shared_refs):
                if len(encoder.ids(ref)) <= 64:
                    omitted = ref not in shown.get(source_id, "") or ref not in shown.get(target_id, "")
                    options.append((0 if omitted else 2, distance, source_id, target_id, "artifact_reference",
                                    f"{source_id} and {target_id} both reference {ref}"))

        if evidence & CALL_EDGES:
            # Dispatch precedes the action it schedules. A recorded result follows its caller.
            caller = target if "round_dispatch" in evidence and "recorded_call_reply" not in evidence else source
            for call in caller["calls"]:
                if "recorded_call_reply" in evidence and call["id"] != target["tool_call_id"]:
                    continue
                args = ", ".join(f"{key}={value}" for key, value in sorted(call["args"].items()))
                displayed = shown.get(caller["step_id"], "")
                new_call = call["name"] not in displayed or any(compact(v) not in displayed for v in call["args"].values())
                recorded_reply = "recorded_call_reply" in evidence
                detail = f"{caller['step_id']} called {call['name']}({args})"
                if recorded_reply:
                    detail += f"; {target_id} has the matching tool_call_id"
                if len(encoder.ids(detail)) <= 96:
                    options.append((0 if new_call or recorded_reply else 2, distance,
                                    source_id, target_id, "tool_call", detail))

        if "recorded_message_reply" in evidence:
            options.append((0, distance, source_id, target_id, "recorded_reply",
                            f"{target_id} records a reply to the message at {source_id}"))
        if evidence & REPLY_EDGES:
            pair = matched_reply(source, target, shown, task_phrases, encoder)
            if pair:
                options.append((1, distance, source_id, target_id, "reply_excerpt",
                                f"{source_id} excerpt: {pair[0]}\n{target_id} excerpt: {pair[1]}"))

    before = encoder.count_request(excerpt)
    appendix, used, seen = "", [], set()
    for _, _, source, target, kind, detail in sorted(options):
        if detail in seen:
            continue
        block = f"{source} -> {target} | {kind.replace('_', ' ')}\n{detail}\n"
        proposed = appendix + block
        if len(encoder.ids(HEADING + proposed)) > APPENDIX_BUDGET:
            continue
        request = {**excerpt, "state": excerpt["state"] + HEADING + proposed}
        if encoder.count_request(request) > BUDGET:
            continue
        appendix = proposed
        seen.add(detail)
        used.append(dict(source=source, target=target, kind=kind, detail=detail,
                         candidates=sorted(by_edge[source, target][0])))
    request = {**excerpt, "state": excerpt["state"] + HEADING + appendix} if appendix else excerpt
    return request, dict(before_tokens=before, after_tokens=encoder.count_request(request),
                         available_details=len(options), added=used)
