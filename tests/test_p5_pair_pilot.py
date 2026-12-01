from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from p5_edge import Link
from p5_graph import Step
from p5_pair_pilot import candidate_pair, pair_request


def test_pair_control_keeps_exactly_the_same_candidates_and_excerpts():
    class SmallEncoder:
        @staticmethod
        def ids(text):
            return text.split()

        @staticmethod
        def count_request(req):
            return len(req["state"].split())

    steps = [Step(f"s{i:04d}", str(i), "message", text) for i, text in
             enumerate(("Plan", "Execute", "Check", "Observed failure"), 1)]
    links = [Link("s0001", "s0002", .9, ("round_dispatch",)),
             Link("s0002", "s0004", .9, ("observed_artifact_reference",)),
             Link("s0003", "s0004", .8, ("phrase_reuse",))]
    paths = {link.source: link.target for link in links}
    pair = candidate_pair("s0003", ["s0001", "s0003", "s0002"],
                          {"s0001": .34, "s0002": .20, "s0003": .46}, paths)
    plain = pair_request("Task", steps, links, paths, "s0004", pair, SmallEncoder(), False)
    graph = pair_request("Task", steps, links, paths, "s0004", pair, SmallEncoder(), True)
    assert pair == ("s0003", "s0001")
    assert graph["questions"] == plain["questions"]
    assert graph["state"].split("\n\nInferred dependencies", 1)[0] == plain["state"]
    assert "s0001 -> s0002" in graph["state"]
    assert "s0001 -> s0002" not in plain["state"]
