"""Public dependency evidence and bounded System One choices about propagation."""

from collections import defaultdict
from dataclasses import dataclass
import re

from p5_graph import ARTIFACT, Edge, propagation_scores, rank_candidates


LABELS = {
    "introduced": "The downstream step introduces a new consequential deviation absent from the upstream step.",
    "propagated": "The downstream step carries forward the same consequential deviation from upstream.",
    "corrected": "The downstream step identifies and actually corrects the upstream deviation.",
    "unclear": "There is no demonstrated deviation or the supplied observations do not establish its fate.",
}
MAX_EDGE_QUESTIONS = 2
MIN_PROBABILITY = 0.55
MIN_MARGIN = 0.15
EDGE_TOKEN_BUDGET = 4096
EDGE_WEIGHTS = {"tool_call_result": 0.97, "named_tool_result": 0.85,
                "explicit_step_reply": 0.95, "addressed_reply": 0.90,
                "actor_output_reference": 0.85, "artifact_write_read": 0.95}
CALL_ID = re.compile(r'\b(?:tool_call_id|call_id)["\']?\s*[:=]\s*["\']?([\w-]{4,})', re.I)
TOOL_NAME = re.compile(r'"name"\s*:\s*"([A-Za-z_][\w.-]*)"')
RESULT = re.compile(r'\b(?:tool result|tool response|observation|returned|exitcode|traceback|failed|error)\b', re.I)
CALL = re.compile(r'\b(?:tool_calls?|tool_call_id|function_call|invoking|calling|call_id)\b', re.I)
STEP_REPLY = re.compile(r'\b(?:reply to|in response to|responding to|from)\s+(?:step\s+)?`?(s\d{4,})\b', re.I)
WRITE = re.compile(r'\b(?:writ\w*|sav\w*|export\w*|creat\w*|generat\w*|download\w*|to_csv|to_json)\b', re.I)
READ = re.compile(r'\b(?:read\w*|load\w*|open\w*|pars\w*|inspect\w*|reus\w*|us(?:e|ed|ing)|read_csv|read_json)\b', re.I)


@dataclass(frozen=True)
class Link:
    source: str
    target: str
    weight: float
    evidence: tuple[str, ...]


def enriched_edges(steps, original: list[Edge]):
    """Add observable references. Ambiguous identifiers do not create a link."""
    evidence = defaultdict(set)
    original_weights = {}
    for edge in original:
        key = edge.source, edge.target
        evidence[key].update(edge.evidence)
        original_weights[key] = edge.weight
    step_indices = {step.id: index for index, step in enumerate(steps)}
    previous_actor = {}
    pending_replies = {}
    tool_ids, tool_names, writers = {}, {}, {}
    actors = sorted({step.actor.casefold() for step in steps if step.actor.casefold() not in
                     {"environment", "user", "human", "system"}}, key=lambda actor: (-len(actor), actor))
    for index, step in enumerate(steps):
        actor = step.actor.casefold()
        text = step.text
        if actor in pending_replies:
            source = pending_replies.pop(actor)
            if index - step_indices[source] <= 4:
                evidence[source, step.id].add("addressed_reply")
        for source in STEP_REPLY.findall(text):
            source = source.casefold()
            if source in step_indices and step_indices[source] < index:
                evidence[source, step.id].add("explicit_step_reply")
        opening = re.sub(r'^\[(?:output|content)\]\s*', '', text)[:220]
        for other in actors:
            if other == actor:
                continue
            name = re.escape(other)
            if re.match(rf"(?:to:\s*|@)?{name}\s*[, :]", opening, re.I):
                pending_replies[other] = step.id
                break
            if other in previous_actor and re.search(
                    rf"(?<![\w-]){name}(?:['’]s|\s+provided (?:the|a))\s+(?:answer|code|brief|design|plan|output|solution|result|report|feedback)\b",
                    text, re.I):
                evidence[previous_actor[other], step.id].add("actor_output_reference")
        previous_actor[actor] = step.id

        current_ids = set(CALL_ID.findall(text))
        if RESULT.search(text):
            for identifier in current_ids:
                if identifier in tool_ids:
                    evidence[tool_ids[identifier], step.id].add("tool_call_result")
            for name, source in tool_names.items():
                if index - step_indices[source] <= 3 and re.search(rf"\b{re.escape(name)}\b", text, re.I):
                    evidence[source, step.id].add("named_tool_result")
        elif CALL.search(text) or "[tool_actions]" in text:
            tool_ids.update((identifier, step.id) for identifier in current_ids)
        if "[tool_actions]" in text:
            tool_names.update((name, step.id) for name in TOOL_NAME.findall(text.split("[tool_actions]", 1)[1]))

        current_writes = set()
        for match in ARTIFACT.finditer(text):
            artifact = match[0].casefold().rstrip(".,;:)")
            prefix = text[max(0, match.start() - 65):match.start()].rsplit("\n", 1)[-1]
            if READ.search(prefix) and artifact in writers:
                evidence[writers[artifact], step.id].add("artifact_write_read")
            if WRITE.search(prefix):
                current_writes.add(artifact)
        writers.update((artifact, step.id) for artifact in current_writes)

    return [Link(source, target, max(original_weights.get((source, target), 0.0),
                                     *(EDGE_WEIGHTS.get(reason, 0.0) for reason in reasons)),
                 tuple(sorted(reasons)))
            for (source, target), reasons in sorted(evidence.items())]


def disputed_edges(candidates, probabilities, scores, paths, links):
    base, _ = rank_candidates(candidates, probabilities, {}, 0.0)
    graph, _ = rank_candidates(candidates, probabilities, scores, 1.0)
    if base[0] == graph[0] and (len(base) == 1 or probabilities[base[0]] - probabilities[base[1]] >= 0.30):
        return []
    shortlist = set(base[:3] + graph[:3])
    options = [link for link in links if link.source in shortlist and paths.get(link.source) == link.target]
    options.sort(key=lambda link: (-max(probabilities.get(link.source, 0), probabilities.get(link.target, 0)),
                                  -link.weight, link.source, link.target))
    return options[:MAX_EDGE_QUESTIONS]


def make_edge_request(task, steps, links, encoder):
    if not links:
        return None
    by_id = {step.id: step for step in steps}

    def clip(text, budget):
        ids = encoder.ids(text)
        if len(ids) <= budget:
            return text
        return encoder.text(ids[:budget // 2]) + "\n[excerpt]\n" + encoder.text(ids[-budget // 2:])

    involved = dict.fromkeys(node for link in links for node in (link.source, link.target))
    state = ["Task:\n" + clip(task, 384), "Observed steps (log excerpts):"]
    for node in involved:
        step = by_id[node]
        state.append(f"{node} | {step.actor}\n{clip(step.text, 500)}")
    questions = {}
    for index, link in enumerate(links, 1):
        questions[f"edge_{index}"] = dict(
            type="choice",
            instructions=(f"Compare upstream {link.source} with downstream {link.target} for the task above. "
                          "Classify what happened to the task-relevant deviation across this dependency. "
                          "Use only observable evidence. A reused phrase or shared artifact alone is insufficient."),
            criteria=LABELS.copy(),
        )
    request = dict(model="kev-4b", state="\n\n".join(state), questions=questions)
    if encoder.count_request(request) > EDGE_TOKEN_BUDGET:
        raise ValueError("edge questions exceed the frozen input budget")
    return request


def read_judgments(request, response, links):
    if set(response["answers"]) != set(request["questions"]):
        raise ValueError("missing or extra edge decisions")
    if response["usage"]["input_tokens"] > EDGE_TOKEN_BUDGET or response.get("truncated"):
        raise ValueError("unexpected edge input size or truncation")
    judgments = {}
    for qid, link in zip(request["questions"], links, strict=True):
        answer = response["answers"][qid]
        probabilities = answer["probabilities"]
        ranked = sorted(probabilities, key=probabilities.__getitem__, reverse=True)
        if (answer.get("type") != "choice" or set(probabilities) != set(LABELS)
                or not all(0 <= p <= 1 for p in probabilities.values())
                or abs(sum(probabilities.values()) - 1) > 0.00025
                or probabilities.get(answer["choice"]) != probabilities[ranked[0]]):
            raise ValueError("invalid edge classification")
        top = answer["choice"]
        confidence = probabilities[top]
        accepted = top != "unclear" and confidence >= MIN_PROBABILITY and confidence - probabilities[ranked[1]] >= MIN_MARGIN
        judgments[link.source, link.target] = dict(choice=top, probabilities=probabilities, accepted=accepted)
    return judgments


def semantic_scores(steps, links, anchor, judgments):
    kept = []
    boosts, penalties = defaultdict(float), defaultdict(float)
    for link in links:
        decision = judgments.get((link.source, link.target))
        if not decision or not decision["accepted"]:
            kept.append(link)
            continue
        label = decision["choice"]
        confidence = decision["probabilities"][label]
        if label in {"introduced", "corrected"}:
            if label == "introduced":
                boosts[link.target] = max(boosts[link.target], confidence)
        else:
            kept.append(link)
            penalties[link.target] = max(penalties[link.target], confidence)
    scores, paths = propagation_scores(steps, kept, anchor, weighted=True)
    for step in scores:
        if scores[step] or step == anchor:
            scores[step] += 0.4 * boosts[step] - 0.35 * penalties[step]
    return scores, paths
