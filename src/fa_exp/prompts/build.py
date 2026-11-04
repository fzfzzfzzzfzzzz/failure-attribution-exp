import random
import re
from pathlib import Path
from tokenizers import Tokenizer
from ..data.sanitize import project_public
from ..io import digest

INSTRUCTIONS = {
    "v1": "Which execution step is the earliest decisive error whose correction could recover the failed task? Select exactly one step ID, not merely the final symptom. Use only the observed task and execution evidence.",
    "v2": "Find the earliest decisive mistake in this failed multi-agent execution. Follow how an incorrect action or message propagates into the failed outcome. Choose the single execution step whose correction would most likely recover the task, rather than a downstream symptom.",
    "v3": "Diagnose the failed execution from its public record. For each candidate, consider whether correcting that step and continuing execution would avert the failure. Select the earliest decisive error step, distinguishing its cause from later consequences.",
}
SPECIAL = re.compile(r"<\|([^<>]+)\|>")


class Encoder:
    def __init__(self, tokenizer_json):
        self.tokenizer = Tokenizer.from_file(str(tokenizer_json))

    def ids(self, text):
        # Matches kev.model.user_tokens; text cannot forge pointer delimiters.
        return self.tokenizer.encode(SPECIAL.sub(r"<¦\1¦>", text), add_special_tokens=False).ids

    def text(self, ids):
        return self.tokenizer.decode(ids, skip_special_tokens=False)

    def count_request(self, request):
        # kev.api.to_record on string state and string criteria values, then
        # kev.model.encode: <state>, <q>, [<opt> text </opt>]*K, <decide>.
        state = 1 + len(self.ids(request["state"]))
        total = state
        for q in request["questions"].values():
            total += 2 + len(self.ids(q["instructions"]))
            for name, desc in q["criteria"].items():
                total += 2 + len(self.ids(name if not desc else f"{name}: {desc}"))
        return total


def shorten(text, cap, enc):
    ids = enc.ids(text)
    if len(ids) <= cap:
        return text, None
    # Uniform head/tail, plus observed error lines; no label-dependent window.
    evidence = "\n".join(line for line in text.splitlines() if re.search(r"error|exception|traceback|failed|not found",line,re.I))
    ev_ids = enc.ids(evidence)[:min(64, cap//4)]
    remaining = max(0, cap-len(ev_ids)-12)
    head = (remaining+1)//2
    tail = remaining-head
    result = enc.text(ids[:head]) + "\n[...omitted...]\n" + enc.text(ids[-tail:] if tail else [])
    if ev_ids:
        result += "\n[observed error excerpt] " + enc.text(ev_ids)
    return result, dict(original_tokens=len(ids), retained_tokens=len(enc.ids(result)), policy="uniform-head-tail-errors-v1")


def chronological_blocks(candidates, size=255):
    if not 1 <= size <= 255:
        raise ValueError("choice block size must be 1..255")
    return [candidates[i:i+size] for i in range(0,len(candidates),size)]


def build_request(trace, enc, config, candidate_ids=None, order_seed=None):
    public = project_public(trace)
    candidates = [s for s in public["steps"] if s["candidate"] and s["agent_id"]]
    if candidate_ids is not None:
        allowed = set(candidate_ids)
        candidates = [s for s in candidates if s["step_id"] in allowed]
    if not candidates:
        raise ValueError("no eligible candidates")
    if len(candidates)>255:
        raise ValueError("use hierarchical chronological blocks before building request")
    if order_seed is not None:
        random.Random(order_seed).shuffle(candidates)
    version = config.get("prompt_version", "v1")
    criteria = {}
    for s in candidates:
        snippet = enc.text(enc.ids(s["content"])[:config.get("candidate_snippet_tokens",12)]).replace("\n"," ")
        criteria[s["step_id"]] = f"Agent {s['agent_id']}; {snippet}"

    def render(cap=None):
        cuts, lines = [], []
        task = public["task_query"]
        if cap is not None:
            task, cut = shorten(task, config.get("query_cap_tokens",768), enc)
            if cut: cuts.append(dict(field="task_query",**cut))
        for s in public["steps"]:
            content = s["content"]
            if cap is not None:
                content, cut = shorten(content, cap, enc)
                if cut: cuts.append(dict(field=f"steps/{s['step_id']}/content",**cut))
            lines.append(f"{s['step_id']} | Agent {s['agent_id'] or 'environment'} | {s['kind']}\n{content}")
        state = "Task:\n"+task+"\n\nFailed execution, in chronological order:\n"+"\n\n".join(lines)
        req = dict(model=config.get("api_model", "kev-4b"), state=state,
                   questions={"decisive_step": dict(type="choice", instructions=INSTRUCTIONS[version], criteria=criteria)})
        return req, cuts

    request, cuts = render()
    full_tokens = enc.count_request(request)
    budget = config.get("max_input_tokens",8192)
    cap = config.get("initial_step_cap_tokens",2048)
    while enc.count_request(request)>budget:
        request, cuts = render(cap)
        if cap==16:
            if enc.count_request(request)>budget:
                raise ValueError("all step IDs plus minimum content cannot fit fixed budget")
            break
        cap=max(16,min(cap-1,int(cap*budget/enc.count_request(request)*.90)))
    used = enc.count_request(request)
    return request, dict(full_input_tokens=full_tokens, input_tokens=used, truncated=bool(cuts),
                         truncation=cuts, length_bucket="full_within_8k" if full_tokens<=8192 else "long_over_8k",
                         prompt_version=version, prompt_hash=digest(request), candidate_count=len(candidates),
                         candidate_order=list(criteria), step_cap_tokens=cap if cuts else None)
