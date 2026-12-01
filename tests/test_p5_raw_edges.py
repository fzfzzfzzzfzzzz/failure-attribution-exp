from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from p5_edge import Link
from p5_graph import Step
from p5_raw_edges import impact_edges, public_log_entry, raw_graph


def test_project_call_and_link_its_observed_artifact_to_later_use():
    headers = [dict(step_id=f"s{i:04d}", agent_id=actor, kind="agent")
               for i, actor in enumerate(("orchestrator", "websurfer", "orchestrator"), 1)]
    entries = [dict(role="Orchestrator", round=0, output="Find the public data table."),
               dict(role="WebSurfer", round=0, output="Observed https://example.org/table.csv",
                    tool_actions=[dict(name="web_search", type="browser", args={
                        "query": "public data table", "reasoning": "excluded metadata", "answer": "excluded label"})],
                    is_injected=True),
               dict(role="Orchestrator", round=1, output="Use https://example.org/table.csv.")]
    public = [public_log_entry(entry, header) for entry, header in zip(entries, headers, strict=True)]
    assert public[1]["calls"][0]["args"] == {"query": "public data table"}
    assert "is_injected" not in public[1]
    visible = [Step(h["step_id"], h["agent_id"], h["kind"], "") for h in headers]
    _, links = raw_graph(dict(raw_steps=public, subset="magentic-one"), visible, [], "Find a table.")
    evidence = {(link.source, link.target): link.evidence for link in links}
    assert "round_dispatch" in evidence["s0001", "s0002"]
    assert "observed_artifact_reference" in evidence["s0002", "s0003"]
    assert "browser_observation_handoff" in evidence["s0002", "s0003"]


def test_prioritization_reports_only_simulated_changes_to_the_first_choice():
    steps = [Step(step, "agent", "message", "") for step in ("a", "b", "c", "d")]
    links = [Link("a", "c", .95, ()), Link("b", "c", .40, ()), Link("c", "d", .25, ())]
    ranked, impact = impact_edges(steps, links, "c", ["a", "b"], {"a": .47, "b": .53}, 1.0)
    assert ranked[0] == "a"
    assert len(impact) == 1
    assert impact[0]["link"]["source"] == "a"
    assert impact[0]["alternatives"]["corrected"] == "b"
