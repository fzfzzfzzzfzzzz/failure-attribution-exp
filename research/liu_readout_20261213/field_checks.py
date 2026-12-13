"""Paired, training-only field checks for the local evidence reader.

Only query/action/source/foil/later and step identifiers belong in an input.
The grouping and relation fields are for offline evaluation. The 26 pairs
represent nine distinct tasks. Average layouts within task before pooling.
"""
from hashlib import sha256
import json
from pathlib import Path
import re

RESULTS = Path(__file__).resolve().parents[2] / "results"


def _batch(folder):
    seal = json.loads((folder / "freeze.json").read_bytes())
    plan = (folder / "public_plan.json").read_bytes()
    design = (folder / "design.jsonl").read_bytes()
    assert sha256(plan).hexdigest() == seal["plan"]
    assert sha256(design).hexdigest() == seal["design"]
    plan = json.loads(plan)
    assert plan["split"] == "train"
    states = {x["trace_id"]: x["request"]["state"] for x in plan["cases"]}
    return [json.loads(x) for x in design.splitlines()], states


def _parts(state, src, step):
    # Exclude the dependency appendix of the early marathon pilot.
    raw = state.partition("\nInferred producer-to-consumer dependencies")[0]
    chunks = re.split(r"(?m)^(s[0-9]{4}) \| Agent [^\n]+\n(?:\[output\]\n)?", raw)
    bodies = {k: v.strip() for k, v in zip(chunks[1::2], chunks[2::2], strict=True)}
    assert max(bodies) == step and src < step
    # The browser viewport or terminal numeric block is the only evidence.
    # Omit downstream text copied into a terminal's 'FINAL ANSWER' line.
    evidence = bodies[src].split("The following text is visible in the viewport:")[-1]
    evidence = re.split(r"\n(?:\[tool_actions\]|Observed tool call:|FINAL ANSWER:)", evidence)[0].strip()
    # Same search action or file header in both arms, never the numeric block.
    foil = bodies["s0002"].split("The following text is visible in the viewport:")[0][:400].strip()
    return bodies[step], evidence, foil


def checks() -> list[dict]:
    result, groups = [], set()
    for root, stages in (("paper_context_routing_v1", ("lake", "fresh")),
                         ("paper_field_swap_v1", ("pilot", "fresh"))):
        for stage in stages:
            design, states = _batch(RESULTS / root / stage)
            for c in design:
                # Both archives include the lake task. Keep its four crossed
                # layouts from the first archive. The long variants duplicate
                # the same local fields as the short ones and are omitted.
                if c["group_id"] in groups:
                    continue
                groups.add(c["group_id"])
                if "layouts" in c:
                    task, a, b = c["t"], c["source"], c["answer"]
                    layouts = ["short_" + x for x in c["layouts"]]
                    original = c["original"]
                else:
                    task, a, b = c["trace_id"], c["source_step"], c["claim_step"]
                    layouts = list(c["templates"])
                    assert c["original"] == "contradicts"
                    original = "conflict"
                src, step = f"s{a:04}", f"s{b:04}"
                assert original in ("support", "conflict")
                other = "conflict" if original == "support" else "support"
                for name in layouts:
                    key = task + "__" + name
                    pair = []
                    for suffix, relation in (("recorded", original), ("swapped", other)):
                        identity = key + "_" + suffix
                        action, source, foil = _parts(states[identity], src, step)
                        assert all(value in source for value in c["values"] + c["labels"])
                        assert source and action and foil and "FINAL ANSWER:" in action
                        pair.append(dict(
                            qid="fc-" + sha256(identity.encode()).hexdigest()[:16],
                            step=step, query=c["question"].split("\n\n")[0].strip(),
                            action=action, source=source, foil=foil, later="",
                            source_id=src, foil_id="s0002", later_id="", reason="field_check",
                            group_key=key, task_key=task, relation=relation,
                        ))
                    assert pair[0]["source"] != pair[1]["source"]
                    assert all(pair[0][f] == pair[1][f] for f in ("query", "action", "foil"))
                    result.extend(pair)
    assert len(groups) == 9 and len(result) == len({x["qid"] for x in result}) == 52
    return result
