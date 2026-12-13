"""Deterministic local evidence retrieval over public trajectory text only.

Excerpts are verbatim half-open spans into row['state']. A foil is a low
relevance prior span, not a human-verified negative. If only one earlier
message is available, its foil must be disjoint from its source.
"""
from collections import Counter
from dataclasses import dataclass
from math import log, sqrt
import re


HEADER = re.compile(r"(?m)^(s\d{4}) \| (.*?) \| [^\n]*\n")
WORD = re.compile(r"\d+(?:[.,]\d+)*|[^\W\d_]+")
STOP = set("""a an and are as at be by for from how if in is it of on or so that the this to with
about after again all also any based been before can carefully check code could did do does each
ensure execution expert final find following given have here into just know last let like may me more
must need next now only our out output plan please proceed problem provide question reply result
results should since solve some specific start step such task than their them then there these they
through use using verify want was we well were what when where which while who will would you your
data information first other manager file path attached group chat suggestion suggests""".split())
OBSERVED = re.compile(r"(?i)exitcode:|code output:|traceback|error:|exception:|no such file|failed|not found|could not|unable to")
SPECIAL = re.compile(r"(?i)\b(?:instead|correction|incorrect|confirm\w*|assum\w*|disagree|agree|wrong|mistake|contradict\w*|however|verified|final answer|revis\w*)\b")
EMPTY = re.compile(r"(?i)^(?:terminate\b|next speaker\b|request satisfied\.?$)")
NO_CODE = "There is no code from the last"


def _terms(text):
    return frozenset(w for w in WORD.findall(text.lower())
                     if (len(w) >= 3 or w[0].isdigit()) and w not in STOP)


@dataclass(frozen=True)
class Span:
    msg: str
    start: int
    text: str
    terms: frozenset

    @property
    def stop(self):
        return self.start + len(self.text)


def _windows(key, start, text, width):
    # Overlapping character windows, with both ends moved to word boundaries.
    last = max(0, len(text) - width)
    for a in sorted(set(range(0, last, width // 2)) | {last}):
        b = min(len(text), a + width)
        limit = max(a - 24, 0)
        while a > limit and not text[a - 1].isspace():
            a -= 1
        while b < len(text) and not text[b].isspace() and b < a + width + 24:
            b += 1
        part = text[a:b]
        offset = start + a + len(part) - len(part.lstrip())
        part = part.strip()
        if part:
            yield Span(key, offset, part, _terms(part))


def _messages(state):
    query, marker, _ = state.partition("\n\nFailed execution, in chronological order:\n")
    assert marker and query.startswith("Task:\n")
    heads = list(HEADER.finditer(state, len(query) + len(marker)))
    msgs = {}
    for n, head in enumerate(heads):
        end = heads[n + 1].start() if n + 1 < len(heads) else len(state)
        text = state[head.end():end]
        # Remove the first message's repeated question and prompt template.
        tag = "# Task and suggestions from manager"
        prefix = text.index(tag) + len(tag) if text.startswith("You are given:") and tag in text else 0
        body = text[prefix:]
        off = head.end() + prefix + len(body) - len(body.lstrip())
        key = head[1]
        assert key not in msgs
        msgs[key] = (off, body.strip())
    return query[6:].strip(), msgs


def select(row, graph):
    """Return a list of public, reviewable local contrasts in chronology order."""
    assert row["qid"] == graph["qid"]
    query, msgs = _messages(row["state"])
    ids = list(row["menu"])
    assert ids == graph["order"] and ids == [k for k in msgs if k in row["menu"]]
    links = {(e["source"], e["target"]): set(e["evidence"]) for e in graph["edges"]}
    terms = {i: _terms(msgs[i][1]) for i in ids}
    counts = Counter(w for words in terms.values() for w in words)
    weights = {w: (1 + log((1 + len(ids)) / (1 + n))) * (1.6 if w[0].isdigit() else 1)
               for w, n in counts.items()}
    snippets = {i: list(_windows(i, *msgs[i], 300)) for i in ids}
    contexts = {i: list(_windows(i, *msgs[i], 425)) for i in ids}

    def affinity(part, target):
        # Sorted reduction avoids hash-seed dependent rounding in tied matches.
        return sum(weights[w] for w in sorted(part.terms & target)) / sqrt(6 + len(part.terms))

    def usable(i):
        return not EMPTY.match(msgs[i][1]) and not msgs[i][1].startswith(NO_CODE)

    result = []
    for pos, step in enumerate(ids):
        if not usable(step) or not terms[step]:
            continue
        prior = [p for k in ids[:pos] for p in snippets[k]
                 if len(p.text) >= 68 and len(p.terms) >= 3 and not EMPTY.match(p.text)
                 and p.text not in msgs[step][1] and msgs[step][1] not in p.text]
        if not prior:
            continue

        def score(p, before=True):
            e = links.get((p.msg, step) if before else (step, p.msg), set())
            structural = 1.25 if e - {"phrase_reuse"} else 0.25 if e else 0.
            distance = abs(int(p.msg[1:]) - int(step[1:]))
            observed = 0.65 if OBSERVED.search(p.text) else 0.
            cue = 0.35 if SPECIAL.search(p.text) else 0.
            return affinity(p, terms[step]) + structural + observed + cue + 0.55 / distance

        def related(p, before=True):
            edge = links.get((p.msg, step) if before else (step, p.msg), set())
            return bool(usable(p.msg) and (edge - {"phrase_reuse"}
                        or len(terms[step] & p.terms) >= 2
                        or (terms[step] & p.terms and OBSERVED.search(p.text))))

        source = max((p for p in prior if related(p)), key=score, default=None)
        if not source:
            continue
        # Prefer an unrelated earlier message. Avoid using a tool failure
        # (potentially crucial counterevidence) as a distractor.
        unrelated = [p for p in prior if (source.stop <= p.start or p.stop <= source.start)
                        and not OBSERVED.search(msgs[p.msg][1])
                        and len(p.terms & source.terms) < .55 * min(len(p.terms), len(source.terms))
                        and affinity(p, terms[step]) < .7 * affinity(source, terms[step]) + .10]
        alternatives = [p for p in unrelated if p.msg != source.msg
                        and not links.get((p.msg, step), set()) - {"phrase_reuse"}]
        if not alternatives:
            alternatives = [p for p in unrelated if p.msg == source.msg and affinity(p, terms[step]) < .5]
        if not alternatives:
            continue
        foil = min(alternatives, key=lambda p: affinity(p, terms[step]) +
                   .45 * affinity(p, source.terms) + .7 * abs(log(len(p.text) / len(source.text)))
                   + .5 * (not usable(p.msg)))
        following = [p for k in ids[pos + 1:] for p in contexts[k] if related(p, False)
                     and p.text not in (source.text, foil.text)]
        later = max(following, key=lambda p: score(p, False), default=None)
        target = source.terms | (_terms(query) & terms[step])
        action = max(contexts[step], key=lambda p: affinity(p, target) +
                     .35 * bool(SPECIAL.search(p.text)) + .3 * bool(OBSERVED.search(p.text)))
        if action.text in source.text or action.text in foil.text:
            continue
        relation = sorted(links.get((source.msg, step), set()))
        result.append(dict(
            step=step, query=query, action=action.text, source=source.text, foil=foil.text,
            later=later.text if later else "", source_id=source.msg, foil_id=foil.msg,
            later_id=later.msg if later else "", reason="+".join(relation) or "lexical",
            spans={name: [p.start, p.stop] for name, p in
                   (("action", action), ("source", source), ("foil", foil), ("later", later)) if p},
        ))
    return result
