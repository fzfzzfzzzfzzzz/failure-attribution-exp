from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from p5_edge import Link, enriched_edges, semantic_scores
from p5_graph import Step


def test_public_evidence_links_match_ids_replies_and_artifacts():
    steps = [
        Step("s0001", "Planner", "message", "Worker, save inventory.csv. Tool call_id: call-1234"),
        Step("s0002", "Worker", "message", "In reply to s0001, I opened inventory.csv."),
        Step("s0003", "Tool", "message", "Tool result, call_id: call-1234, returned a table."),
    ]
    edges = {(edge.source, edge.target): set(edge.evidence) for edge in enriched_edges(steps, [])}
    assert {"explicit_step_reply", "addressed_reply", "artifact_write_read"} <= edges["s0001", "s0002"]
    assert edges["s0001", "s0003"] == {"tool_call_result"}
    assert ("s0002", "s0003") not in edges


def test_correction_blocks_upstream_path_but_abstention_preserves_it():
    steps = [Step(str(i), "agent", "message", "") for i in range(4)]
    links = [Link(str(i), str(i + 1), .9, ()) for i in range(3)]
    decision = dict(choice="corrected", probabilities={"corrected": .9}, accepted=True)
    scores, paths = semantic_scores(steps, links, "3", {("1", "2"): decision})
    assert scores["0"] == scores["1"] == 0 and "1" not in paths
    assert scores["2"] > 0
    scores, paths = semantic_scores(steps, links, "3", {("1", "2"): {**decision, "accepted": False}})
    assert scores["0"] > 0 and paths["1"] == "2"
