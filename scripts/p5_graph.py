"""Build a dependency DAG from the exact visible execution text in a P3 request."""

from collections import Counter, defaultdict
from dataclasses import dataclass
import math
import re


EDGE_WEIGHTS = {
    "routing_reply": 0.95,
    "code_terminal": 0.90,
    "artifact_reuse": 0.70,
    "phrase_reuse": 0.40,
}
HOP_DISCOUNT = 0.85
STATE_BOUNDARY = "\n\nFailed execution, in chronological order:\n"
HEADER = re.compile(r"^s\d{4,} \| Agent [^\n]+ \| [^\n]+\n", re.MULTILINE)
ROUTING = re.compile(r"\(->\s*([^)]+)\)\s*$")
CODE_BLOCK = re.compile(r"^```(?:python|py|bash|sh|shell|javascript|js)\b", re.I | re.M)
TERMINAL_RESULT = re.compile(r"^\s*(?:exitcode\s*:|code output\s*:)", re.I | re.M)
ARTIFACT = re.compile(
    r"https?://[^\s<>\[\]\"'`]+|[\w./-]+\.(?:csv|xlsx|json|jsonl|pdf|pptx|py|tsv|zip)\b", re.I
)
WORD = re.compile(r"[a-z][a-z0-9_]{2,}|\d{2,}", re.I)


@dataclass(frozen=True)
class Step:
    id: str
    actor: str
    kind: str
    text: str


@dataclass(frozen=True)
class Edge:
    source: str
    target: str
    evidence: tuple[str, ...]

    @property
    def weight(self):
        return max(EDGE_WEIGHTS[reason] for reason in self.evidence)


def visible_steps(request, trace_steps):
    """Use canonical metadata to bind step boundaries, without using full step text."""
    _, separator, execution = request["state"].partition(STATE_BOUNDARY)
    headers = list(HEADER.finditer(execution))
    expected = [
        f"{step['step_id']} | Agent {step['agent_id'] or 'environment'} | {step['kind']}\n"
        for step in trace_steps
    ]
    if not separator or not headers or headers[0].start() != 0:
        raise ValueError("missing frozen trajectory boundaries")
    if [match[0] for match in headers] != expected:
        raise ValueError("visible trajectory headers differ from the public step mapping")
    boundaries = [match.start() for match in headers] + [len(execution)]
    return [
        Step(step["step_id"], step["agent_id"] or "environment", step["kind"],
             execution[match.end():boundaries[index + 1]].strip())
        for index, (step, match) in enumerate(zip(trace_steps, headers, strict=True))
    ]


def symptom_anchor(steps):
    for step in reversed(steps):
        if step.kind.casefold() == "final_answer":
            return step.id
    for step in reversed(steps):
        if (step.actor.casefold() not in {"user", "human", "system"} and step.text
                and step.text.strip(".! ").casefold() != "terminate"):
            return step.id
    return steps[-1].id


def reusable_phrases(text):
    tokens = WORD.findall(text.casefold())
    return set(zip(tokens, tokens[1:], tokens[2:], tokens[3:]))


def dependency_edges(steps):
    """Infer sparse, forward-in-time edges with an auditable evidence type."""
    reasons = defaultdict(set)
    artifacts = defaultdict(list)
    phrases = defaultdict(list)
    for index, step in enumerate(steps):
        routed = ROUTING.search(step.actor)
        if routed:
            receiver = routed[1].strip().casefold()
            for target in range(index + 1, min(len(steps), index + 5)):
                if steps[target].actor.casefold() == receiver:
                    reasons[index, target].add("routing_reply")
                    break
        if TERMINAL_RESULT.search(step.text):
            producers = [prior for prior in range(max(0, index - 3), index)
                         if CODE_BLOCK.search(steps[prior].text)]
            if len(producers) == 1:
                reasons[producers[0], index].add("code_terminal")

        step_artifacts = {artifact.casefold().rstrip(".,;:)") for artifact in ARTIFACT.findall(step.text)}
        for artifact in step_artifacts:
            artifacts[artifact].append(index)
        for phrase in reusable_phrases(step.text):
            phrases[phrase].append(index)

    for occurrences in artifacts.values():
        if 2 <= len(occurrences) <= 4:
            for source, target in zip(occurrences, occurrences[1:]):
                reasons[source, target].add("artifact_reuse")

    shared = defaultdict(Counter)
    for occurrences in phrases.values():
        if 2 <= len(occurrences) <= 4:
            for offset, target in enumerate(occurrences[1:], start=1):
                shared[target].update(occurrences[:offset])
    for target, overlap in shared.items():
        closest = sorted(overlap, key=lambda source: (overlap[source], source), reverse=True)[:2]
        for source in closest:
            if overlap[source] >= 2:
                reasons[source, target].add("phrase_reuse")

    return [Edge(steps[source].id, steps[target].id, tuple(sorted(evidence)))
            for (source, target), evidence in sorted(reasons.items())]


def propagation_scores(steps, edges, anchor, *, weighted):
    """Max-product path to the symptom, with one discount per dependency hop."""
    position = {step.id: index for index, step in enumerate(steps)}
    incoming = defaultdict(list)
    for edge in edges:
        if position[edge.source] >= position[edge.target]:
            raise ValueError("dependency must point forward in time")
        incoming[edge.target].append(edge)
    relevance = dict.fromkeys(position, 0.0)
    relevance[anchor] = 1.0
    successor = {}
    for step in reversed(steps):
        for edge in incoming[step.id]:
            weight = edge.weight if weighted else 1.0
            evidence = HOP_DISCOUNT * weight * relevance[edge.target]
            if evidence > relevance[edge.source]:
                relevance[edge.source] = evidence
                successor[edge.source] = edge.target
    # The observation starts the backward pass but receives no self-path bonus.
    relevance[anchor] = 0.0
    return relevance, successor


def rank_candidates(candidates, probabilities, relevance, strength):
    if set(probabilities) != set(candidates):
        raise ValueError("Kev probability vector does not cover the frozen candidates")
    if any(not math.isfinite(value) or not 0.0 <= value <= 1.0 for value in probabilities.values()):
        raise ValueError("invalid Kev probability")
    scores = {
        step: math.log(max(probabilities[step], 1e-12)) + strength * relevance.get(step, 0.0)
        for step in candidates
    }
    return sorted(candidates, key=scores.__getitem__, reverse=True), scores
