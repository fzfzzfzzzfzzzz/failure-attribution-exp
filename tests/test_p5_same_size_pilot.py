from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from p5_graph import Step
from p5_same_size_pilot import matched_requests


def test_same_size_and_union_use_the_same_public_context_and_different_choices():
    class ShortEncoder:
        @staticmethod
        def ids(text):
            return text.split()

        @staticmethod
        def count_request(req):
            return len(req["state"].split())

    steps = [Step(f"s{i:04d}", "actor", "message", f"Evidence {i}.") for i in range(1, 7)]
    pools = dict(kev_top3=["s0001", "s0002", "s0003"], union=["s0001", "s0002", "s0003", "s0004"],
                 kev_same_size=["s0001", "s0002", "s0003", "s0005"])
    reqs, _ = matched_requests("Task", steps, "s0006", pools, {}, ShortEncoder())
    assert len({req["state"] for req in reqs.values()}) == 1
    assert "Evidence 4." in reqs["same_size_review"]["state"] and "Evidence 5." in reqs["union_review"]["state"]
    assert list(reqs["same_size_review"]["questions"]["decisive_step"]["criteria"]) == pools["kev_same_size"]
    assert list(reqs["union_review"]["questions"]["decisive_step"]["criteria"]) == pools["union"]
