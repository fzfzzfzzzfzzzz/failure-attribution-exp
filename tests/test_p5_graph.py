from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from p5_graph import (Edge, Step, dependency_edges, propagation_scores, rank_candidates,
                      symptom_anchor, visible_steps)


def test_weighted_paths_can_prefer_a_stronger_two_hop_dependency():
    steps = [Step(str(i), "agent", "message", "") for i in range(5)]
    edges = [Edge("0", "2", ("routing_reply",)), Edge("2", "3", ("code_terminal",)),
             Edge("1", "3", ("phrase_reuse",))]
    equal, _ = propagation_scores(steps, edges, "3", weighted=False)
    weighted, path = propagation_scores(steps, edges, "3", weighted=True)
    assert equal["0"] < equal["1"]
    assert weighted["0"] > weighted["1"]
    assert weighted["3"] == weighted["4"] == 0
    assert path["0"] == "2" and path["2"] == "3"
    probs = {"0": .48, "1": .52}
    assert rank_candidates(["0", "1"], probs, equal, 1.0)[0] == ["1", "0"]
    assert rank_candidates(["0", "1"], probs, weighted, 1.0)[0] == ["0", "1"]


def test_dependency_extraction_uses_visible_text_and_skips_terminal_marker():
    mapping = [dict(step_id=f"s{i:04d}", agent_id=actor, kind="message", content="private fixture sentinel")
               for i, actor in enumerate(("Orchestrator (-> Coder)", "Coder", "Terminal", "Coder"), 1)]
    text = "Task:\nExample\n\nFailed execution, in chronological order:\n"
    text += ("s0001 | Agent Orchestrator (-> Coder) | message\nUse the given input.\n\n"
             "s0002 | Agent Coder | message\n```python\nprint('example')\n```\n\n"
             "s0003 | Agent Terminal | message\nexitcode: 1\n\n"
             "s0004 | Agent Coder | message\nTERMINATE")
    steps = visible_steps({"state": text}, mapping)
    assert all("sentinel" not in step.text for step in steps)
    assert symptom_anchor(steps) == "s0003"
    assert dependency_edges(steps) == [Edge("s0001", "s0002", ("routing_reply",)),
                                      Edge("s0002", "s0003", ("code_terminal",))]
    with pytest.raises(ValueError, match="headers differ"):
        visible_steps({"state": text.replace("Agent Terminal", "Agent Coder")}, mapping)
