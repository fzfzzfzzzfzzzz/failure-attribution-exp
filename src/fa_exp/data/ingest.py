"""Versioned adapters. Source coordinates stay in a separate mapping file."""
import json
from pathlib import Path
from .sanitize import observable_text

ADAPTER_VERSION = "canonical-v1"
OFFICIAL_SINGLE_AGENT_TEXT = {"smolagents", "alfagent", "mathchat"}


def decode(v):
    return json.loads(v) if isinstance(v, str) else v


def canonical_step(i, agent, content, kind="message", candidate=True):
    return dict(step_id=f"s{i:04d}", agent_id=agent, kind=kind, content=content, candidate=candidate)


def from_ww(row, subset, source_name):
    trace_id = f"ww-{subset}-{Path(source_name).stem.zfill(4)}"
    steps, mapping = [], []
    agent_key = "role" if subset == "handcrafted" else "name"
    for idx, entry in enumerate(row.get("history", [])):
        agent = entry.get(agent_key)
        eligible = bool(agent) and str(agent).lower() not in {"system", "user", "human"}
        step = canonical_step(idx + 1, agent, str(entry.get("content", "")), entry.get("role", "message"), eligible)
        steps.append(step)
        mapping.append(dict(trace_id=trace_id, canonical_step_id=step["step_id"], agent_id=agent,
                            source_locator=f"{source_name}#/history/{idx}", message_index=idx,
                            benchmark_step=str(idx), candidate=eligible))
    public = dict(trace_id=trace_id, dataset="who_when", subset=subset, task_query=row.get("question", ""), steps=steps,
                  metadata_public=dict(source_benchmark="who_when", adapter_version=ADAPTER_VERSION))
    gold = str(row.get("mistake_step", ""))
    ids = [m["canonical_step_id"] for m in mapping if m["benchmark_step"] == gold]
    label = dict(trace_id=trace_id, gold_agent_ids=[row.get("mistake_agent")], gold_step_ids=ids,
                 raw_label={k: row.get(k) for k in ("mistake_agent", "mistake_step", "mistake_reason", "ground_truth")},
                 evaluation_granularity="message_index_0_based")
    return public, mapping, label


def pro_public(row):
    """No label/extras access. Coordinates derive exclusively from trajectory."""
    task, traj = decode(row["task"]), decode(row["trajectory"])
    framework = row["framework"]
    steps, mapping = [], []
    cursor = None

    def add(entry, locator, agent, coord, candidate=True):
        step = canonical_step(len(steps)+1, agent, observable_text(entry), entry.get("kind", "agent"), candidate)
        steps.append(step)
        mapping.append(dict(trace_id=row["id"], canonical_step_id=step["step_id"], agent_id=agent,
                            source_locator=locator, benchmark_step=str(coord), candidate=candidate,
                            step_number=entry.get("step_number"), round=entry.get("round"),
                            position=entry.get("position"), stage=entry.get("stage")))

    for i, e in enumerate(traj):
        loc = f"trajectory/{i}"
        kind = e.get("kind")
        if kind == "user":
            # task.query is the public task; no duplicated framing turn.
            continue
        if kind == "final_answer":
            add(e, loc, None, f"final-{i}", False)
        elif framework in {"debate", "dylan"} and kind == "round":
            for j, turn in enumerate(e.get("turns", [])):
                p = turn.get("position", j) if framework == "dylan" else j
                enriched = {**turn, "round": e["round"], "position": p}
                add(enriched, f"{loc}/turns/{j}", turn.get("agent_id"), f"{e['round']}.{p}")
        elif framework == "magentic-one" and kind == "agent":
            add(e, loc, e.get("agent"), f"{e['round']}.{e['position']}")
        elif framework == "mathchat" and "round" in e:
            rd, pos = e["round"], e["position"]
            add(e, loc, e.get("agent_id"), 2*rd + pos, not (rd == 0 and pos == 0))
        elif framework == "metagpt" and "stage" in e:
            add(e, loc, e.get("agent_id"), e["stage"])
        elif framework == "macnet" and "role" in e:
            coord = {"author": "0.0", "critic": "1.0", "rewriter": "1.1", "sink": "2.0"}.get(e["role"])
            if coord is None:
                raise ValueError(f"unknown macnet role {e['role']}")
            add(e, loc, e.get("agent_id"), coord)
        elif framework == "alfagent" and kind == "action":
            add(e, loc, "agent", e["step_number"])
        elif framework == "smolagents" and kind not in {"user", "final_answer", None}:
            if cursor is None:
                cursor = 0 if kind == "planning" else 1
            add(e, loc, "agent", cursor)
            cursor += 1
    agents = sorted({s["agent_id"] for s in steps if s["candidate"] and s["agent_id"]})
    official_single = framework in OFFICIAL_SINGLE_AGENT_TEXT
    num_agents = 1 if official_single else len(agents)
    skip = "single_agent_auxiliary" if official_single or len(agents) < 2 else None
    if not steps:
        skip = "no_supported_steps"
    public = dict(trace_id=row["id"], dataset="who_when_pro", subset=framework,
                  task_query=task.get("query", ""), steps=steps, skip_reason=skip,
                  metadata_public=dict(source_benchmark=row["benchmark"], framework=framework,
                                       num_agents=num_agents, observed_actor_ids=len(agents),
                                       official_single_agent_framework=official_single,adapter_version=ADAPTER_VERSION))
    return public, mapping


def pro_label(row, mapping, official_score):
    """Use the pinned official scorer to enumerate its accepted canonical axes.

    Debate/DyLAN label only a round and sometimes several agents. Preserve sets;
    do not invent one gold turn in a round. Model still predicts a single pair.
    """
    gt = decode(row["ground_truth"])
    candidates = [m for m in mapping if m["candidate"]]
    ok_steps, ok_agents = [], set()
    for m in candidates:
        verdict = official_score(dict(agent_name=m["agent_id"], step_coord=m["benchmark_step"]), gt, row["framework"])
        if verdict["agent"]:
            ok_agents.add(m["agent_id"])
        if verdict["step"]:
            ok_steps.append(m["canonical_step_id"])
    return dict(trace_id=row["id"], gold_agent_ids=sorted(ok_agents), gold_step_ids=ok_steps,
                evaluation_granularity="round" if row["framework"] in {"debate", "dylan"} else "native_step",
                raw_label=gt, reference_answer=decode(row["task"]).get("answer"), extras=decode(row["extras"]))
