"""Positive field allowlists, never raw JSON serialization into prompts."""
import json

# Tool action dictionaries have heterogeneous schemas. These are observed action
# fields, not unrestricted recursive dictionaries. Generated phase/ledger metadata
# and upstream extras never pass this boundary.
TOOL_KEYS = frozenset({"type", "name", "function", "arguments", "action", "url", "code", "code_block",
    "command", "shell", "content", "output", "observation", "result", "text", "input", "input_text",
    "selector", "element_id", "id", "x", "y", "button", "key", "keys", "target", "value", "query"})


def safe_tool(value):
    if isinstance(value, dict):
        return {k: safe_tool(v) for k, v in value.items() if k in TOOL_KEYS}
    if isinstance(value, list):
        return [safe_tool(v) for v in value]
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    raise TypeError(type(value))


def observable_text(entry):
    fields = []
    for key in ("content", "output", "reasoning", "plan", "code", "action", "observation"):
        v = entry.get(key)
        if isinstance(v, str) and v:
            fields.append(f"[{key}]\n{v}")
        elif key == "action" and isinstance(v, (dict, list)):
            fields.append(f"[{key}]\n{json.dumps(safe_tool(v), ensure_ascii=False)}")
    if entry.get("tool_actions"):
        fields.append("[tool_actions]\n" + json.dumps(safe_tool(entry["tool_actions"]), ensure_ascii=False))
    return "\n".join(fields)


def project_public(trace):
    """Reconstruct even canonical objects; unknown fields are never propagated."""
    return {
        "task_query": str(trace.get("task_query", "")),
        "steps": [{"step_id": str(s["step_id"]), "agent_id": s.get("agent_id"),
                   "kind": str(s.get("kind", "message")), "content": str(s.get("content", "")),
                   "candidate": bool(s.get("candidate", True))} for s in trace.get("steps", [])],
    }
